/*
 * // Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

use crate::error::DecodeError;
use std::borrow::Cow;

pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8, // bits consumed in data[byte_pos], 0..=7 (0 = fresh byte)
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    /// Read one bit (0 or 1).
    #[inline]
    pub(crate) fn read_bit(&mut self) -> Result<u32, DecodeError> {
        if self.byte_pos >= self.data.len() {
            return Err(DecodeError::Bitstream("unexpected end of stream".into()));
        }
        let bit = (self.data[self.byte_pos] >> (7 - self.bit_pos)) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.byte_pos += 1;
            self.bit_pos = 0;
        }
        Ok(bit as u32)
    }

    /// Read `n` bits (0..=32) MSB-first.
    #[inline]
    pub(crate) fn read_bits(&mut self, n: u32) -> Result<u32, DecodeError> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    /// Read a flag (1 bit as bool).
    #[inline]
    pub(crate) fn read_flag(&mut self) -> Result<bool, DecodeError> {
        Ok(self.read_bit()? != 0)
    }

    /// Read an unsigned Exp-Golomb coded value ue(v) (HEVC §9.1.1).
    pub(crate) fn read_ue(&mut self) -> Result<u32, DecodeError> {
        let mut leading_zeros = 0u32;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return Err(DecodeError::Bitstream(
                    "ue(v) leading zeros exceed 31".into(),
                ));
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(leading_zeros)?;
        Ok((1 << leading_zeros) - 1 + suffix)
    }

    /// Read a signed Exp-Golomb coded value se(v) (HEVC §9.1.1).
    pub(crate) fn read_se(&mut self) -> Result<i32, DecodeError> {
        let ue = self.read_ue()?;
        let v = if ue & 1 == 1 {
            ((ue + 1) >> 1) as i32
        } else {
            -((ue >> 1) as i32)
        };
        Ok(v)
    }

    /// Byte position (for alignment checks).
    pub(crate) fn bit_pos(&self) -> usize {
        self.byte_pos * 8 + self.bit_pos as usize
    }
}

/// Index of the emulation-prevention byte (the `03`) of the first `00 00 03`
/// pattern that starts at or after `from`.
#[inline]
fn next_emulation_byte(src: &[u8], from: usize) -> Option<usize> {
    const LOW: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let mut i = from;
    loop {
        // Every pattern starts with a zero byte: skip to the next one, eight
        // bytes at a time. The lowest flagged byte is exactly the first zero.
        while let Some(word) = src.get(i..).and_then(|rest| rest.first_chunk::<8>()) {
            let word = u64::from_le_bytes(*word);
            let zeros = word.wrapping_sub(LOW) & !word & HIGH;
            if zeros != 0 {
                i += (zeros.trailing_zeros() / 8) as usize;
                break;
            }
            i += 8;
        }
        match src.get(i..)? {
            [0, 0, 3, ..] => return Some(i + 2),
            [_, _, _, ..] => i += 1,
            _ => return None,
        }
    }
}

/// Remove HEVC emulation-prevention bytes from an RBSP byte sequence.
/// The encoder inserts 0x03 after 0x00 0x00 whenever the next byte would be ≤ 0x03;
/// the decoder must strip these (HEVC §B.2).
pub(crate) fn unescape_rbsp(src: &[u8]) -> Vec<u8> {
    unescape_rbsp_mapped(src).0.into_owned()
}

/// [`unescape_rbsp`] and [`RbspOffsetMap::from_nal`] in one pass over the NAL.
/// A NAL without emulation-prevention bytes is returned borrowed.
pub(crate) fn unescape_rbsp_mapped(src: &[u8]) -> (Cow<'_, [u8]>, RbspOffsetMap) {
    let mut skipped = Vec::new();
    let mut out = Vec::new();
    // `src[..copied]` has been unescaped into `out`.
    let mut copied = 0usize;
    // The `00 00 03` pattern cannot overlap itself, so resuming right after
    // each match finds the same positions as inspecting every window.
    while let Some(at) = next_emulation_byte(src, copied) {
        if skipped.is_empty() {
            out.reserve_exact(src.len() - 1);
        }
        out.extend_from_slice(&src[copied..at]);
        skipped.push((at, at - skipped.len()));
        copied = at + 1;
    }
    let offsets = RbspOffsetMap {
        nal_len: src.len(),
        skipped,
    };
    if copied == 0 {
        (Cow::Borrowed(src), offsets)
    } else {
        out.extend_from_slice(&src[copied..]);
        (Cow::Owned(out), offsets)
    }
}

/// Like [`unescape_rbsp`], but also returns, for each RBSP (output) byte, the
/// index of the NAL (source) byte it came from. This dense map is used by
/// tests as a reference for [`RbspOffsetMap`].
#[cfg(test)]
pub(crate) fn unescape_rbsp_with_map(src: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::with_capacity(src.len());
    let mut src_of = Vec::with_capacity(src.len());
    let mut i = 0usize;
    while i < src.len() {
        if i + 2 < src.len() && src[i] == 0x00 && src[i + 1] == 0x00 && src[i + 2] == 0x03 {
            out.push(0x00);
            src_of.push(i);
            out.push(0x00);
            src_of.push(i + 1);
            i += 3; // skip the 0x03 emulation-prevention byte
        } else {
            out.push(src[i]);
            src_of.push(i);
            i += 1;
        }
    }
    (out, src_of)
}

/// Translates byte offsets between a NAL and its unescaped RBSP.
pub(crate) struct RbspOffsetMap {
    nal_len: usize,
    // NAL and RBSP offsets at each skipped emulation-prevention byte.
    skipped: Vec<(usize, usize)>,
}

impl RbspOffsetMap {
    pub(crate) fn from_nal(nal: &[u8]) -> Self {
        let mut skipped = Vec::new();
        let mut from = 0usize;
        while let Some(at) = next_emulation_byte(nal, from) {
            skipped.push((at, at - skipped.len()));
            from = at + 1;
        }
        Self {
            nal_len: nal.len(),
            skipped,
        }
    }

    /// NAL index of the byte at an RBSP offset, or `None` at or beyond the end.
    pub(crate) fn to_nal(&self, rbsp_offset: usize) -> Option<usize> {
        if rbsp_offset >= self.nal_len - self.skipped.len() {
            return None;
        }
        let skipped = self
            .skipped
            .partition_point(|&(_, rbsp)| rbsp <= rbsp_offset);
        Some(rbsp_offset + skipped)
    }

    /// First RBSP index whose source index is at least `nal_offset`.
    pub(crate) fn to_rbsp(&self, nal_offset: usize) -> usize {
        let nal_offset = nal_offset.min(self.nal_len);
        let skipped = self.skipped.partition_point(|&(nal, _)| nal < nal_offset);
        nal_offset - skipped
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BitReader, RbspOffsetMap, unescape_rbsp, unescape_rbsp_mapped, unescape_rbsp_with_map,
    };

    #[test]
    fn sparse_map_matches_dense_at_all_boundaries() {
        let cases: &[&[u8]] = &[
            &[],
            &[0, 3],
            &[0, 0, 3],
            &[0xAA, 0, 0, 3, 0, 0, 3, 0xBB, 0, 0, 3, 1, 0xCC],
            &[0, 0, 0, 3, 0xFF, 0, 0, 3, 3, 0, 0],
        ];
        for &nal in cases {
            let (_, dense) = unescape_rbsp_with_map(nal);
            let sparse = RbspOffsetMap::from_nal(nal);

            for nal_offset in (0..=nal.len()).chain([usize::MAX]) {
                let expected = dense.partition_point(|&source| source < nal_offset);
                assert_eq!(sparse.to_rbsp(nal_offset), expected, "NAL {nal:?}");
            }
            for rbsp_offset in (0..=dense.len()).chain([usize::MAX]) {
                assert_eq!(
                    sparse.to_nal(rbsp_offset),
                    dense.get(rbsp_offset).copied(),
                    "NAL {nal:?}"
                );
            }
        }
    }

    /// Byte-at-a-time reference for the word-at-a-time scanner.
    fn reference_unescape(src: &[u8]) -> (Vec<u8>, Vec<(usize, usize)>) {
        let (mut out, mut skipped) = (Vec::new(), Vec::new());
        let mut i = 0usize;
        while i < src.len() {
            if src[i..].starts_with(&[0, 0, 3]) {
                out.extend_from_slice(&[0, 0]);
                skipped.push((i + 2, i + 2 - skipped.len()));
                i += 3;
            } else {
                out.push(src[i]);
                i += 1;
            }
        }
        (out, skipped)
    }

    #[test]
    fn fast_unescape_matches_reference() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..4000 {
            // Few distinct byte values, so zero runs and escapes at every
            // alignment and at both ends are common.
            let len = (next() % 70) as usize;
            let alphabet: &[u8] = if round % 2 == 0 {
                &[0, 0, 0, 3, 1, 0x80]
            } else {
                &[0, 3, 0xFF, 0x7F, 0x81, 2, 4, 0xAA, 0x55, 1, 9, 0x10]
            };
            let nal: Vec<u8> = (0..len)
                .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
                .collect();
            let (expected, skipped) = reference_unescape(&nal);

            let (rbsp, offsets) = unescape_rbsp_mapped(&nal);
            assert_eq!(&*rbsp, &expected[..], "NAL {nal:?}");
            assert_eq!(offsets.skipped, skipped, "NAL {nal:?}");
            assert_eq!(offsets.nal_len, nal.len());
            assert_eq!(
                matches!(rbsp, std::borrow::Cow::Borrowed(_)),
                skipped.is_empty()
            );
            assert_eq!(unescape_rbsp(&nal), expected);
            assert_eq!(RbspOffsetMap::from_nal(&nal).skipped, skipped);
        }
    }

    #[test]
    fn round_trip_ue() {
        // Build a hand-crafted bit sequence and read it back.
        // ue(0) = "1", ue(1) = "010", ue(2) = "011", ue(5) = "00110"
        let bits: &[u8] = &[
            0b1_010_011_0, // ue(0), ue(1), ue(2), partial
            0b0110_0000,   // rest of ue(5)
        ];
        let mut r = BitReader::new(bits);
        assert_eq!(r.read_ue().unwrap(), 0);
        assert_eq!(r.read_ue().unwrap(), 1);
        assert_eq!(r.read_ue().unwrap(), 2);
        assert_eq!(r.read_ue().unwrap(), 5);
    }

    #[test]
    fn unescape_removes_emulation_prevention() {
        let input = vec![0x00, 0x00, 0x03, 0x01, 0xFF];
        let out = unescape_rbsp(&input);
        assert_eq!(out, vec![0x00, 0x00, 0x01, 0xFF]);
    }
}
