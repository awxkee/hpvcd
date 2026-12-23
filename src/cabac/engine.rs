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

pub(crate) use crate::cabac::contexts::CtxModel;

use std::borrow::Cow;
use std::hint::select_unpredictable;

#[rustfmt::skip]
static RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128,176,208,240],[128,167,197,227],[128,158,187,216],[123,150,178,205],
    [116,142,169,195],[111,135,160,185],[105,128,152,175],[100,122,144,166],
    [95,116,137,158],[90,110,130,150],[85,104,123,142],[81,99,117,135],
    [77,94,111,128],[73,89,105,122],[69,85,100,116],[66,80,95,110],
    [62,76,90,104],[59,72,86,99],[56,69,81,94],[53,65,77,89],
    [51,62,73,85],[48,59,69,80],[46,56,66,76],[43,53,63,72],
    [41,50,59,69],[39,48,56,65],[37,45,54,62],[35,43,51,59],
    [33,41,48,56],[32,39,46,53],[30,37,43,50],[29,35,41,48],
    [27,33,39,45],[26,31,37,43],[24,30,35,41],[23,28,33,39],
    [22,27,32,37],[21,26,30,35],[20,24,29,33],[19,23,27,31],
    [18,22,26,30],[17,21,25,28],[16,20,23,27],[15,19,22,25],
    [14,18,21,24],[14,17,20,23],[13,16,19,22],[12,15,18,21],
    [12,14,17,20],[11,14,16,19],[11,13,15,18],[10,12,15,17],
    [10,12,14,16],[9,11,13,15],[9,11,12,14],[8,10,12,14],
    [8,9,11,13],[7,9,11,12],[7,9,10,12],[7,8,10,11],
    [6,8,9,11],[6,7,9,10],[6,7,8,9],[2,2,2,2],
];

#[rustfmt::skip]
static TRANS_IDX_MPS: [u8; 64] = [
     1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,
    17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,
    33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,
    49,50,51,52,53,54,55,56,57,58,59,60,61,62,62,63,
];

#[rustfmt::skip]
static TRANS_IDX_LPS: [u8; 64] = [
     0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9,11,11,12,
    13,13,15,15,16,16,18,18,19,19,21,21,22,22,23,24,
    24,25,26,26,27,27,28,29,29,30,30,30,31,32,32,33,
    33,33,34,34,35,35,35,36,36,36,37,37,37,38,38,63,
];

// One load supplies all four rangeLPS values and both next packed context
// states. The table is indexed by the complete packed context byte
// (pStateIdx + valMPS): bits 0..31 hold rangeLPS for the four range classes,
// one byte each, bits 32..39 the next state after the most probable symbol and
// bits 40..47 the next state after the least probable one. Keeping this
// generated from the normative tables avoids hand-maintained constants. The
// unused upper state bit is ignored, so every u8 can index the table.
const fn build_decision_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut packed_state = 0usize;
    while packed_state < table.len() {
        let state = packed_state & 63;
        let mps = ((packed_state >> 6) & 1) as u8;
        let next_mps = TRANS_IDX_MPS[state] | (mps << 6);
        let lps_mps = if state == 0 { mps ^ 1 } else { mps };
        let next_lps = TRANS_IDX_LPS[state] | (lps_mps << 6);

        let mut entry = ((next_mps as u64) << 32) | ((next_lps as u64) << 40);
        let mut range_class = 0usize;
        while range_class < 4 {
            entry |= (RANGE_TAB_LPS[state][range_class] as u64) << (8 * range_class);
            range_class += 1;
        }
        table[packed_state] = entry;
        packed_state += 1;
    }
    table
}

static DECISION_TABLE: [u64; 256] = build_decision_table();

/// Position of `ivlCurrRange` and `ivlOffset` (9 bits each) inside `range` and
/// `value`: at the very top, so the leading zeros of `range` are the
/// renormalization shift. The 55 bits below `ivlOffset` hold input read ahead.
const SHIFT: u32 = 55;

/// Bypass bins decoded together. With the 9 offset bits they fill 31
/// bits. At least 24 read-ahead bits are available between two operations.
const PEEK: u32 = 22;

// For normalized ranges d = 256..=511, rounding 2^40 / d up adds less
// than 2^-9 to the quotient of a 31-bit numerator. This is smaller than
// 1/d, so truncation is exact. The biggest multiplier is 2^32.
const RECIP_SHIFT: u32 = 40;
static BYPASS_RECIP: [u64; 256] = {
    assert!(PEEK <= 22);
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        table[i] = (1u64 << RECIP_SHIFT).div_ceil(i as u64 + 256);
        i += 1;
    }
    table
};

/// CABAC decoder. Feed it EBSP-unescaped slice payload bytes.
///
/// `ivlCurrRange` and `ivlOffset` are kept scaled by `1 << SHIFT` with the
/// upcoming input bits stored directly below the offset. Renormalization is
/// then one shift of both registers, input is fetched 32 bits at a time, and a
/// run of bypass bins uses one reciprocal multiply. Bits past the end of the input
/// read as ones (bitstream stuffing).
pub(crate) struct CabacDecoder<'a> {
    data: Cow<'a, [u8]>,
    /// Index of the next byte of `data` to fetch into `value`.
    next: usize,
    /// `ivlCurrRange << SHIFT`.
    range: u64,
    /// `ivlOffset << SHIFT`, plus the bits read ahead.
    value: u64,
    /// 23 minus the number of bits read ahead; a 32-bit word is fetched as
    /// soon as it reaches zero.
    bits_needed: i32,
    /// Bit cursor for raw (PCM) reads; set by [`CabacDecoder::byte_align`].
    raw_bit_pos: usize,
}

impl CabacDecoder<'static> {
    pub(crate) fn new(data: &[u8]) -> Result<Self, crate::error::DecodeError> {
        Self::from_cow(Cow::Owned(data.to_vec()))
    }
}

impl<'a> CabacDecoder<'a> {
    pub(crate) fn new_borrowed(data: &'a [u8]) -> Result<Self, crate::error::DecodeError> {
        CabacDecoder::from_cow(Cow::Borrowed(data))
    }

    fn from_cow(data: Cow<'a, [u8]>) -> Result<Self, crate::error::DecodeError> {
        if data.len() < 2 {
            return Err(crate::error::DecodeError::Bitstream(
                "CABAC payload too short to initialise".into(),
            ));
        }
        let mut dec = CabacDecoder {
            data,
            next: 0,
            range: 510 << SHIFT,
            value: 0,
            bits_needed: 23,
            raw_bit_pos: 0,
        };
        dec.prime();
        Ok(dec)
    }

    /// Reset the engine onto a new owned byte buffer (e.g. the next slice
    /// segment's CABAC data) and prime it, reusing this decoder instance.
    pub(crate) fn reset_with(&mut self, data: &[u8]) -> Result<(), crate::error::DecodeError> {
        if data.len() < 2 {
            return Err(crate::error::DecodeError::Bitstream(
                "CABAC payload too short to initialise".into(),
            ));
        }
        match &mut self.data {
            // Reuse the previous payload's allocation.
            Cow::Owned(buf) => {
                buf.clear();
                buf.extend_from_slice(data);
            }
            Cow::Borrowed(_) => self.data = Cow::Owned(data.to_vec()),
        }
        self.next = 0;
        self.prime();
        Ok(())
    }

    /// The payload the engine currently holds.
    pub(crate) fn payload(&self) -> &[u8] {
        &self.data
    }

    /// Restart the engine at byte `offset` of the current payload, e.g. at the
    /// entry point of the next tile or CTB row. Equivalent to
    /// `reset_with(&payload[offset..])` without copying the payload.
    pub(crate) fn seek(&mut self, offset: usize) -> Result<(), crate::error::DecodeError> {
        if self.data.len().saturating_sub(offset) < 2 {
            return Err(crate::error::DecodeError::Bitstream(
                "CABAC payload too short to initialise".into(),
            ));
        }
        self.next = offset;
        self.prime();
        Ok(())
    }

    /// The engine on its own, to decode a stretch of bins with its state in
    /// registers. The decoder does not move until [`resume`](Self::resume) is
    /// given the position the detached engine reached.
    #[inline(always)]
    pub(crate) fn detach(&self) -> BinDecoder<'_> {
        BinDecoder {
            data: &self.data,
            next: self.next,
            range: self.range,
            value: self.value,
            bits_needed: self.bits_needed,
        }
    }

    /// Go on from where an engine made by [`detach`](Self::detach) stands.
    #[inline(always)]
    pub(crate) fn resume(&mut self, at: BinPosition) {
        self.next = at.next;
        self.range = at.range;
        self.value = at.value;
        self.bits_needed = at.bits_needed;
    }

    /// Run `decode` on the detached engine and take up its position.
    #[inline(always)]
    fn bins<R>(&mut self, decode: impl FnOnce(&mut BinDecoder<'_>) -> R) -> R {
        let mut bins = self.detach();
        let result = decode(&mut bins);
        let at = bins.position();
        self.resume(at);
        result
    }

    /// Initialize the arithmetic engine at byte `next` (§9.3.2.5): the first 9
    /// bits become `ivlOffset`, the following 55 are read ahead.
    fn prime(&mut self) {
        self.bins(|bins| {
            bins.range = 510 << SHIFT;
            bins.value = bins.fetch_u32() << 32;
            bins.value |= bins.fetch_u32();
            bins.bits_needed = -32;
        });
    }

    /// Number of input bits the arithmetic engine has consumed, as the 9-bit
    /// engine of the specification counts them (the read-ahead is not included).
    #[inline]
    fn bit_position(&self) -> usize {
        (self.next * 8).saturating_sub((23 - self.bits_needed) as usize)
    }

    /// Decode one context-coded bin (HEVC §9.3.4.3.2 DecodeDecision).
    #[inline(always)]
    pub(crate) fn decode_bin(&mut self, ctx: &mut CtxModel) -> u8 {
        self.bins(|bins| bins.decode_bin(ctx))
    }

    /// Decode one bypass bin (HEVC §9.3.4.3.4 DecodeBypass).
    #[inline(always)]
    pub(crate) fn decode_bypass(&mut self) -> u8 {
        self.bins(|bins| bins.decode_bypass())
    }

    /// Decode `count` (≤ 32) consecutive bypass bins and return them MSB-first.
    #[inline(always)]
    pub(crate) fn decode_bypass_bits(&mut self, count: u32) -> u32 {
        self.bins(|bins| bins.decode_bypass_bits(count))
    }

    #[cfg(test)]
    fn decode_bypass_run(&mut self, n: u32) -> u32 {
        self.bins(|bins| bins.decode_bypass_run(n))
    }

    #[cfg(test)]
    fn decode_short_remaining(&mut self, rice: u32) -> Option<u32> {
        self.bins(|bins| bins.decode_short_remaining(rice))
    }

    #[cfg(test)]
    fn align_bypass(&mut self) {
        self.bins(|bins| bins.align_bypass())
    }

    /// Decode terminate bin (end_of_slice / end_of_sub_stream / pcm_flag).
    #[inline]
    pub(crate) fn decode_terminate(&mut self) -> u8 {
        // The floor only matters for corrupt input that keeps terminating
        // without re-initializing; it keeps the range non-zero.
        self.range = self.range.wrapping_sub(2 << SHIFT).max(2 << SHIFT);
        if self.value >= self.range {
            1
        } else {
            self.bins(|bins| {
                let shift = bins.range.leading_zeros();
                bins.range <<= shift & 63;
                bins.value <<= shift & 63;
                bins.bits_needed += shift as i32;
                bins.refill();
            });
            0
        }
    }

    /// Byte-align: drop the read-ahead so the next read starts on the byte
    /// boundary at or after the engine's consumed position (WPP, PCM). After a
    /// terminating bin that position already includes the stop bit.
    pub(crate) fn byte_align(&mut self) {
        let byte = self.bit_position().div_ceil(8).min(self.data.len());
        self.next = byte;
        self.value = 0;
        self.bits_needed = 23;
        self.raw_bit_pos = byte * 8;
    }

    /// Re-prime the engine from the current byte-aligned position (WPP row start).
    pub(crate) fn reinit_engine(&mut self) {
        self.byte_align();
        self.prime();
    }

    /// Re-prime CABAC after byte-aligned PCM samples, starting at the byte
    /// boundary at or after the last raw bit read.
    pub(crate) fn reinit_after_pcm(&mut self) {
        self.next = self.raw_bit_pos.div_ceil(8).min(self.data.len());
        self.prime();
    }

    /// Read `n` (≤ 32) raw bits from the stream, MSB-first. Used for PCM sample
    /// data (§7.3.8.5 / §9.3.1), which is coded as fixed-length uncompressed bits
    /// between [`byte_align`](Self::byte_align) and
    /// [`reinit_after_pcm`](Self::reinit_after_pcm).
    pub(crate) fn read_pcm_bits(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        let mut bytes = [0xffu8; 8];
        if let Some(rest) = self.data.get(self.raw_bit_pos / 8..) {
            let len = rest.len().min(8);
            bytes[..len].copy_from_slice(&rest[..len]);
        }
        let word = u64::from_be_bytes(bytes) << (self.raw_bit_pos % 8);
        self.raw_bit_pos += n as usize;
        (word >> (64 - n)) as u32
    }
}

/// Where a [`BinDecoder`] stands: what [`CabacDecoder::resume`] takes back.
#[derive(Clone, Copy)]
pub(crate) struct BinPosition {
    next: usize,
    range: u64,
    value: u64,
    bits_needed: i32,
}

/// The arithmetic engine of a [`CabacDecoder`], detached from it: the same
/// registers over the borrowed payload, small and `Copy`.
///
/// A function that decodes many bins through `&mut CabacDecoder` loads and
/// stores the registers around every bin, because the decoder lives behind a
/// reference that its out-of-line calls may read. A detached engine is a
/// local of that function and stays in registers, provided nothing outside
/// the function is handed a reference to it: an out-of-line helper takes it
/// by value and returns it.
#[derive(Clone, Copy)]
pub(crate) struct BinDecoder<'a> {
    data: &'a [u8],
    /// Index of the next byte of `data` to fetch into `value`.
    next: usize,
    /// `ivlCurrRange << SHIFT`.
    range: u64,
    /// `ivlOffset << SHIFT`, plus the bits read ahead.
    value: u64,
    /// 23 minus the number of bits read ahead.
    bits_needed: i32,
}

/// The 32 input bits at byte `next` when fewer than four bytes are left:
/// padded with ones past the end of the input.
#[cold]
#[inline(never)]
fn fetch_tail(data: &[u8], next: usize) -> u32 {
    let mut bytes = [0xffu8; 4];
    if let Some(rest) = data.get(next..) {
        let n = rest.len().min(4);
        bytes[..n].copy_from_slice(&rest[..n]);
    }
    u32::from_be_bytes(bytes)
}

/// A context taken out of its set for a run of bins that all use it, with
/// its [`DECISION_TABLE`] entry. See [`BinDecoder::decode_run_bin`].
#[derive(Clone, Copy)]
pub(crate) struct ContextRun {
    state: u8,
    entry: u64,
}

impl ContextRun {
    #[inline(always)]
    pub(crate) fn of(ctx: CtxModel) -> Self {
        debug_assert!(ctx.state < 128);
        ContextRun {
            state: ctx.state,
            entry: DECISION_TABLE[usize::from(ctx.state)],
        }
    }

    /// The context as the run left it, to put back in its set.
    #[inline(always)]
    pub(crate) fn model(self) -> CtxModel {
        CtxModel { state: self.state }
    }
}

impl BinDecoder<'_> {
    #[inline(always)]
    pub(crate) fn position(&self) -> BinPosition {
        BinPosition {
            next: self.next,
            range: self.range,
            value: self.value,
            bits_needed: self.bits_needed,
        }
    }

    /// Next 32 input bits, MSB-first, padded with ones past the end of input.
    #[inline(always)]
    fn fetch_u32(&mut self) -> u64 {
        let word = match self
            .data
            .get(self.next..)
            .and_then(|rest| rest.first_chunk::<4>())
        {
            Some(bytes) => u32::from_be_bytes(*bytes),
            None => fetch_tail(self.data, self.next),
        };
        self.next += 4;
        u64::from(word)
    }

    /// Top up the read-ahead once fewer than 24 bits are left. Every operation
    /// consumes at most 24 bits, so `bits_needed` is below 32 here.
    #[inline(always)]
    fn refill(&mut self) {
        if self.bits_needed >= 0 {
            self.value |= self.fetch_u32() << (self.bits_needed & 31);
            self.bits_needed -= 32;
        }
    }

    /// Decode one context-coded bin (HEVC §9.3.4.3.2 DecodeDecision).
    ///
    /// Branchless: residual bins are often close to random, so a branch between
    /// the most and least probable symbol mispredicts constantly. Both outcomes
    /// are computed and one is selected.
    #[inline(always)]
    pub(crate) fn decode_bin(&mut self, ctx: &mut CtxModel) -> u8 {
        let packed_state = ctx.state;
        debug_assert!(packed_state < 128);
        let entry = DECISION_TABLE[packed_state as usize];
        // Bits 6..7 of ivlCurrRange, times 8, select the rangeLPS byte.
        let lps = u64::from((entry >> ((self.range >> (SHIFT + 3)) & 24)) as u8) << SHIFT;
        let range = self.range.wrapping_sub(lps);
        let (below, is_mps) = self.value.overflowing_sub(range);
        let value = select_unpredictable(is_mps, self.value, below);
        let range = select_unpredictable(is_mps, range, lps);
        ctx.state = (entry >> select_unpredictable(is_mps, 32u32, 40u32)) as u8;
        let bin = ((packed_state >> 6) & 1) ^ u8::from(!is_mps);
        self.renormalize(range, value);
        bin
    }

    /// [`decode_bin`](Self::decode_bin) for a bin of a run that shares one
    /// context, held in `run`.
    ///
    /// Through `decode_bin` the next bin of such a run waits for this one's
    /// context byte to be stored and read back, then for the table load that
    /// byte indexes. Here the context stays in a register, and the table
    /// entries of both states it can move to are loaded before the bin is
    /// known, so only a selection is left between two bins.
    #[inline(always)]
    pub(crate) fn decode_run_bin(&mut self, run: &mut ContextRun) -> u8 {
        let entry = run.entry;
        let next_mps = (entry >> 32) as u8;
        let next_lps = (entry >> 40) as u8;
        let entry_mps = DECISION_TABLE[usize::from(next_mps)];
        let entry_lps = DECISION_TABLE[usize::from(next_lps)];
        let lps = u64::from((entry >> ((self.range >> (SHIFT + 3)) & 24)) as u8) << SHIFT;
        let range = self.range.wrapping_sub(lps);
        let (below, is_mps) = self.value.overflowing_sub(range);
        let value = select_unpredictable(is_mps, self.value, below);
        let range = select_unpredictable(is_mps, range, lps);
        let bin = ((run.state >> 6) & 1) ^ u8::from(!is_mps);
        run.state = select_unpredictable(is_mps, next_mps, next_lps);
        run.entry = select_unpredictable(is_mps, entry_mps, entry_lps);
        self.renormalize(range, value);
        bin
    }

    /// Renormalize after a context-coded bin: no shift or one bit after the
    /// most probable symbol, up to seven after the least probable one.
    #[inline(always)]
    fn renormalize(&mut self, range: u64, value: u64) {
        let shift = range.leading_zeros();
        self.range = range << (shift & 63);
        self.value = value << (shift & 63);
        self.bits_needed += shift as i32;
        self.refill();
    }

    /// Align the arithmetic engine before coefficient bypass syntax when
    /// `cabac_bypass_alignment_enabled_flag` and `escapeDataPresent` are set.
    /// HEVC §9.3.4.3.6 changes only the current range; the input position is
    /// untouched. In a conforming stream the offset is already below 256;
    /// masking keeps `offset < range` for corrupt input too.
    #[inline(always)]
    pub(crate) fn align_bypass(&mut self) {
        self.range = 256 << SHIFT;
        self.value &= self.range - 1;
    }

    /// Decode one bypass bin (HEVC §9.3.4.3.4 DecodeBypass).
    #[inline(always)]
    pub(crate) fn decode_bypass(&mut self) -> u8 {
        // Halve the range instead of doubling the offset, which has no spare
        // bit at the top of its register.
        let half = self.range >> 1;
        let bin = self.value >= half;
        self.value = self.value.wrapping_sub(if bin { half } else { 0 }) << 1;
        self.bits_needed += 1;
        self.refill();
        u8::from(bin)
    }

    /// The next [`PEEK`] bypass bins, MSB-first, without consuming them.
    ///
    /// Each bypass bin doubles the offset and subtracts the range when it fits:
    /// one step of a long division, so the whole run is one quotient.
    #[inline(always)]
    fn peek_bypass(&self) -> u32 {
        let num = self.value >> (SHIFT - PEEK);
        // Drop the leading one of the normalized nine-bit range.
        let index = (self.range >> SHIFT) as u8;
        ((num * BYPASS_RECIP[usize::from(index)]) >> RECIP_SHIFT) as u32
    }

    /// Consume the first `n <= PEEK` of the `bins` from [`peek_bypass`](Self::peek_bypass).
    #[inline(always)]
    fn consume_bypass(&mut self, bins: u32, n: u32) {
        debug_assert!(n <= PEEK);
        // Wrapping: only corrupt input (offset >= range) can overflow here.
        let taken = u64::from(bins >> (PEEK - n)).wrapping_mul(self.range >> n);
        self.value = self.value.wrapping_sub(taken) << n;
        self.bits_needed += n as i32;
        self.refill();
    }

    /// Decode `n <= PEEK` consecutive bypass bins and return them MSB-first.
    #[inline(always)]
    pub(crate) fn decode_bypass_run(&mut self, n: u32) -> u32 {
        let bins = self.peek_bypass();
        self.consume_bypass(bins, n);
        // The mask is a no-op unless corrupt input left offset >= range; it
        // keeps the result within `n` bits for callers that index with it.
        (bins >> (PEEK - n)) & ((1 << n) - 1)
    }

    /// Decode `count` (≤ 32) consecutive bypass bins and return them MSB-first.
    #[inline(always)]
    pub(crate) fn decode_bypass_bits(&mut self, count: u32) -> u32 {
        debug_assert!(count <= 32);
        if count == 0 {
            0
        } else if count <= 16 {
            self.decode_bypass_run(count)
        } else {
            let high = self.decode_bypass_run(count - 16);
            (high << 16) | self.decode_bypass_run(16)
        }
    }

    /// Decode `coeff_abs_level_remaining` (§9.3.3.11) when all of its bins fit
    /// in one [`PEEK`], as nearly all do: a unary prefix, then a Rice suffix or
    /// an EG(k+1) escape. Returns `None`, consuming nothing, for longer codes.
    /// Not valid with `extended_precision_processing_flag` (limited EGk).
    #[inline(always)]
    pub(crate) fn decode_short_remaining(&mut self, rice: u32) -> Option<u32> {
        let bins = self.peek_bypass();
        let prefix = (!(bins << (u32::BITS - PEEK))).leading_zeros();
        // The suffix has `rice` bits, plus one more per prefix bin above 3.
        let escape = prefix.saturating_sub(3);
        let n = prefix + 1 + rice + escape;
        if n > PEEK {
            return None;
        }
        self.consume_bypass(bins, n);
        let suffix = (bins >> (PEEK - n)) & ((1 << (rice + escape)) - 1);
        let base = if prefix <= 3 {
            prefix
        } else {
            (1 << escape) + 2
        };
        Some((base << rice) + suffix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The arithmetic decoder exactly as §9.3.4.3 writes it: 9-bit registers
    /// and one input bit at a time, with ones past the end of the input.
    struct Reference<'a> {
        data: &'a [u8],
        /// Bits consumed, never beyond the end of `data`.
        pos: usize,
        range: u32,
        offset: u32,
    }

    impl<'a> Reference<'a> {
        fn new(data: &'a [u8]) -> Self {
            let mut dec = Reference {
                data,
                pos: 0,
                range: 510,
                offset: 0,
            };
            dec.offset = dec.read_bits(9);
            dec
        }

        fn read_bit(&mut self) -> u32 {
            match self.data.get(self.pos / 8) {
                Some(byte) => {
                    let bit = (byte >> (7 - self.pos % 8)) & 1;
                    self.pos += 1;
                    u32::from(bit)
                }
                None => 1,
            }
        }

        fn read_bits(&mut self, n: u32) -> u32 {
            (0..n).fold(0, |v, _| (v << 1) | self.read_bit())
        }

        fn renorm(&mut self) {
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.read_bit();
            }
        }

        fn decode_bin(&mut self, ctx: &mut CtxModel) -> u8 {
            let state = usize::from(ctx.state & 63);
            let mps = (ctx.state >> 6) & 1;
            let lps = u32::from(RANGE_TAB_LPS[state][(self.range >> 6) as usize & 3]);
            self.range -= lps;
            let bin = if self.offset >= self.range {
                self.offset -= self.range;
                self.range = lps;
                let next_mps = if state == 0 { mps ^ 1 } else { mps };
                ctx.state = TRANS_IDX_LPS[state] | (next_mps << 6);
                mps ^ 1
            } else {
                ctx.state = TRANS_IDX_MPS[state] | (mps << 6);
                mps
            };
            self.renorm();
            bin
        }

        fn decode_bypass(&mut self) -> u8 {
            self.offset = (self.offset << 1) | self.read_bit();
            if self.offset >= self.range {
                self.offset -= self.range;
                1
            } else {
                0
            }
        }

        fn decode_bypass_bits(&mut self, n: u32) -> u32 {
            (0..n).fold(0, |v, _| (v << 1) | u32::from(self.decode_bypass()))
        }

        /// coeff_abs_level_remaining without extended precision (§9.3.3.11).
        fn decode_remaining(&mut self, rice: u32) -> u32 {
            let mut prefix = 0u32;
            while prefix < 32 && self.decode_bypass() != 0 {
                prefix += 1;
            }
            if prefix <= 3 {
                (prefix << rice) + self.decode_bypass_bits(rice)
            } else {
                let escape = prefix - 3;
                (((1 << escape) + 2) << rice) + self.decode_bypass_bits(escape + rice)
            }
        }

        fn decode_terminate(&mut self) -> u8 {
            self.range -= 2;
            if self.offset >= self.range {
                1
            } else {
                self.renorm();
                0
            }
        }

        fn byte_align(&mut self) {
            self.pos = self.pos.div_ceil(8) * 8;
        }

        fn reinit(&mut self) {
            self.range = 510;
            self.offset = self.read_bits(9);
        }
    }

    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 24) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    fn range_of(dec: &CabacDecoder<'_>) -> u32 {
        (dec.range >> SHIFT) as u32
    }

    fn offset_of(dec: &CabacDecoder<'_>) -> u32 {
        (dec.value >> SHIFT) as u32
    }

    /// Both engines agree on the registers and on the consumed position, which
    /// the reference stops counting at the end of the input.
    fn assert_same_state(dec: &CabacDecoder<'_>, reference: &Reference<'_>, what: &str) {
        assert_eq!(range_of(dec), reference.range, "range after {what}");
        assert_eq!(offset_of(dec), reference.offset, "offset after {what}");
        assert_eq!(
            dec.bit_position().min(reference.data.len() * 8),
            reference.pos,
            "position after {what}"
        );
    }

    #[test]
    fn packed_decision_table_matches_normative_tables() {
        for packed_state in 0u8..=u8::MAX {
            let state = usize::from(packed_state & 63);
            let mps = (packed_state >> 6) & 1;
            let expected_mps = TRANS_IDX_MPS[state] | (mps << 6);
            let lps_mps = if state == 0 { mps ^ 1 } else { mps };
            let expected_lps = TRANS_IDX_LPS[state] | (lps_mps << 6);

            let entry = DECISION_TABLE[usize::from(packed_state)];
            for (range_class, &lps) in RANGE_TAB_LPS[state].iter().enumerate() {
                assert_eq!((entry >> (8 * range_class)) as u8, lps);
            }
            assert_eq!((entry >> 32) as u8, expected_mps);
            assert_eq!((entry >> 40) as u8, expected_lps);
        }
    }

    #[test]
    fn bypass_quotient_matches_division_at_boundaries() {
        let dec = CabacDecoder::new_borrowed(&[0; 8]).unwrap();
        let mut bins = dec.detach();
        let max = u64::MAX >> (SHIFT - PEEK);
        for range in 256..=511 {
            bins.range = range << SHIFT;
            // Include offsets above the range, possible with corrupt input.
            let limit = range << PEEK;
            let last = max / range * range;
            for num in [
                0,
                range - 1,
                range,
                range + 1,
                limit - 1,
                limit,
                last - 1,
                last,
                max,
            ] {
                bins.value = num << (SHIFT - PEEK);
                assert_eq!(u64::from(bins.peek_bypass()), num / range, "{num}/{range}");
            }
        }
    }

    /// Random mixes of every operation, on inputs short enough that many runs
    /// decode far past the end, must match the bit-serial reference exactly.
    #[test]
    fn random_operations_match_reference() {
        let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
        for round in 0..4000 {
            let len = 2 + rng.below(if round % 4 == 0 { 8 } else { 96 }) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            // Skewed inputs reach long bypass prefixes and deep context states.
            match round % 5 {
                0 => data.iter_mut().for_each(|b| *b |= rng.next() as u8),
                1 => data.iter_mut().for_each(|b| *b &= rng.next() as u8),
                _ => {}
            }
            // ivlOffset 510 and 511 are not allowed at initialization.
            data[0] &= 0x7f;

            let mut dec = CabacDecoder::new_borrowed(&data).unwrap();
            let mut reference = Reference::new(&data);
            assert_same_state(&dec, &reference, "init");

            let mut contexts: Vec<CtxModel> = (0..8)
                .map(|_| CtxModel::new(rng.below(63) as u8, rng.below(2) as u8))
                .collect();
            let mut ref_contexts = contexts.clone();

            for step in 0..200 {
                let what = match rng.below(16) {
                    0..=6 => {
                        let i = rng.below(8) as usize;
                        assert_eq!(
                            dec.decode_bin(&mut contexts[i]),
                            reference.decode_bin(&mut ref_contexts[i]),
                            "round {round} step {step}"
                        );
                        assert_eq!(contexts[i].state, ref_contexts[i].state);
                        "decode_bin"
                    }
                    7 | 8 => {
                        assert_eq!(dec.decode_bypass(), reference.decode_bypass());
                        "decode_bypass"
                    }
                    9 | 10 => {
                        let n = rng.below(33);
                        assert_eq!(dec.decode_bypass_bits(n), reference.decode_bypass_bits(n));
                        "decode_bypass_bits"
                    }
                    11 => {
                        let n = rng.below(PEEK + 1);
                        assert_eq!(dec.decode_bypass_run(n), reference.decode_bypass_bits(n));
                        "decode_bypass_run"
                    }
                    12 | 13 => {
                        let rice = rng.below(6);
                        match dec.decode_short_remaining(rice) {
                            Some(value) => {
                                assert_eq!(value, reference.decode_remaining(rice));
                            }
                            // Nothing was consumed: the caller falls back to
                            // single bins, which other arms cover.
                            None => assert_same_state(&dec, &reference, "long remaining"),
                        }
                        "decode_short_remaining"
                    }
                    14 => {
                        // Alignment is only defined for offsets below 256.
                        if reference.offset < 256 {
                            dec.align_bypass();
                            reference.range = 256;
                        }
                        "align_bypass"
                    }
                    _ => {
                        let bin = dec.decode_terminate();
                        assert_eq!(bin, reference.decode_terminate());
                        if bin == 1 {
                            dec.byte_align();
                            reference.byte_align();
                            assert_eq!(dec.next, reference.pos / 8);
                            dec.reinit_engine();
                            reference.reinit();
                            if reference.offset >= 510 {
                                break;
                            }
                        }
                        "decode_terminate"
                    }
                };
                assert_same_state(&dec, &reference, what);
            }
        }
    }

    /// Codes too long for one peek must be refused without consuming anything.
    #[test]
    fn detached_bins_and_context_runs_match_reference() {
        let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
        for round in 0..2000 {
            let len = 2 + rng.below(if round % 4 == 0 { 8 } else { 96 }) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            match round % 5 {
                0 => data.iter_mut().for_each(|b| *b |= rng.next() as u8),
                1 => data.iter_mut().for_each(|b| *b &= rng.next() as u8),
                _ => {}
            }
            data[0] &= 0x7f;

            let mut dec = CabacDecoder::new_borrowed(&data).unwrap();
            let mut reference = Reference::new(&data);
            let mut contexts: Vec<CtxModel> = (0..8)
                .map(|_| CtxModel::new(rng.below(63) as u8, rng.below(2) as u8))
                .collect();
            let mut ref_contexts = contexts.clone();

            for stretch in 0..40 {
                // Several operations on the detached engine, then the decoder
                // takes up where it stands.
                let mut bins = dec.detach();
                for _ in 0..1 + rng.below(6) {
                    let i = rng.below(8) as usize;
                    match rng.below(8) {
                        0..=3 => {
                            // A run of one context, held outside its set.
                            let mut run = ContextRun::of(contexts[i]);
                            for _ in 0..1 + rng.below(15) {
                                assert_eq!(
                                    bins.decode_run_bin(&mut run),
                                    reference.decode_bin(&mut ref_contexts[i]),
                                    "round {round} stretch {stretch}"
                                );
                                assert_eq!(run.model().state, ref_contexts[i].state);
                            }
                            contexts[i] = run.model();
                        }
                        4 => {
                            assert_eq!(
                                bins.decode_bin(&mut contexts[i]),
                                reference.decode_bin(&mut ref_contexts[i])
                            );
                            assert_eq!(contexts[i].state, ref_contexts[i].state);
                        }
                        5 => {
                            let n = rng.below(PEEK + 1);
                            assert_eq!(bins.decode_bypass_run(n), reference.decode_bypass_bits(n));
                        }
                        6 => {
                            let rice = rng.below(6);
                            if let Some(value) = bins.decode_short_remaining(rice) {
                                assert_eq!(value, reference.decode_remaining(rice));
                            }
                        }
                        _ => assert_eq!(bins.decode_bypass(), reference.decode_bypass()),
                    }
                }
                let at = bins.position();
                // Until then the decoder has not moved.
                dec.resume(at);
                assert_same_state(&dec, &reference, "resume");
                // And it goes on from there as if it had decoded the bins itself.
                assert_eq!(dec.decode_bypass(), reference.decode_bypass());
                assert_same_state(&dec, &reference, "after resume");
            }
        }
    }

    #[test]
    fn short_remaining_refuses_long_codes() {
        let mut rng = XorShift(0x0bad_cafe_dead_beef);
        let mut refused = 0;
        for _ in 0..2000 {
            // Mostly-ones input produces long unary prefixes.
            let mut data: Vec<u8> = (0..24).map(|_| (rng.next() | rng.next()) as u8).collect();
            data[0] &= 0x7f;
            let mut dec = CabacDecoder::new_borrowed(&data).unwrap();
            let mut reference = Reference::new(&data);
            for _ in 0..rng.below(8) {
                assert_eq!(dec.decode_bypass(), reference.decode_bypass());
            }
            let rice = rng.below(5);
            let before = (dec.value, dec.range, dec.bits_needed, dec.next);
            match dec.decode_short_remaining(rice) {
                Some(value) => assert_eq!(value, reference.decode_remaining(rice)),
                None => {
                    refused += 1;
                    assert_eq!(before, (dec.value, dec.range, dec.bits_needed, dec.next));
                }
            }
            // A Rice parameter above PEEK can never fit.
            let before = (dec.value, dec.range, dec.bits_needed, dec.next);
            assert_eq!(dec.decode_short_remaining(PEEK + rice), None);
            assert_eq!(before, (dec.value, dec.range, dec.bits_needed, dec.next));
            assert_same_state(&dec, &reference, "remaining");
        }
        assert!(refused > 0, "no long code was exercised");
    }

    /// Seeking to an entry point must behave exactly like a fresh engine on
    /// the rest of the payload, including PCM reads and re-initialization.
    #[test]
    fn seek_matches_an_engine_on_the_tail() {
        let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
        for round in 0..1500 {
            let len = 2 + rng.below(80) as usize;
            let data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            let offset = rng.below(len as u32 + 3) as usize;

            let mut seeked = CabacDecoder::new(&data).unwrap();
            // Disturb the engine first: a seek must not depend on its state.
            for _ in 0..rng.below(40) {
                seeked.decode_bypass();
            }
            let Some(tail) = data.get(offset..).filter(|tail| tail.len() >= 2) else {
                assert!(seeked.seek(offset).is_err(), "round {round}");
                continue;
            };
            seeked.seek(offset).unwrap();
            let mut fresh = CabacDecoder::new_borrowed(tail).unwrap();

            let mut contexts = [CtxModel::new(rng.below(63) as u8, rng.below(2) as u8); 4];
            let mut fresh_contexts = contexts;
            for step in 0..120 {
                let what = format!("round {round} step {step}");
                match rng.below(12) {
                    0..=4 => {
                        let i = rng.below(4) as usize;
                        assert_eq!(
                            seeked.decode_bin(&mut contexts[i]),
                            fresh.decode_bin(&mut fresh_contexts[i]),
                            "{what}"
                        );
                    }
                    5 | 6 => {
                        let n = 1 + rng.below(32);
                        assert_eq!(
                            seeked.decode_bypass_bits(n),
                            fresh.decode_bypass_bits(n),
                            "{what}"
                        );
                    }
                    7 => assert_eq!(
                        seeked.decode_terminate(),
                        fresh.decode_terminate(),
                        "{what}"
                    ),
                    8 => {
                        seeked.reinit_engine();
                        fresh.reinit_engine();
                    }
                    9 => {
                        seeked.byte_align();
                        fresh.byte_align();
                        let n = rng.below(33);
                        assert_eq!(seeked.read_pcm_bits(n), fresh.read_pcm_bits(n), "{what}");
                        seeked.reinit_after_pcm();
                        fresh.reinit_after_pcm();
                    }
                    _ => assert_eq!(seeked.decode_bypass(), fresh.decode_bypass(), "{what}"),
                }
                assert_eq!(seeked.range, fresh.range, "{what}");
                assert_eq!(seeked.value, fresh.value, "{what}");
                assert_eq!(
                    seeked.bit_position(),
                    offset * 8 + fresh.bit_position(),
                    "{what}"
                );
            }
        }
    }

    /// A reset reuses the payload buffer and replaces its contents entirely.
    #[test]
    fn reset_replaces_the_payload() {
        let first = [0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11];
        let second = [0x40, 0x41, 0x42];
        let mut dec = CabacDecoder::new(&first).unwrap();
        dec.seek(5).unwrap();
        dec.reset_with(&second).unwrap();
        let fresh = CabacDecoder::new_borrowed(&second).unwrap();
        assert_eq!((dec.range, dec.value), (fresh.range, fresh.value));
        assert_eq!(dec.bit_position(), fresh.bit_position());
        // Offsets are relative to the new payload, which is shorter.
        assert!(dec.seek(2).is_err());
        assert!(dec.seek(1).is_ok());
        assert!(dec.reset_with(&[0x00]).is_err());
    }

    #[test]
    fn pcm_reinit_resumes_after_the_raw_samples() {
        let data = [0x80, 0x00, 0x12, 0x34, 0xab, 0xcd, 0xef, 0x42];
        let mut dec = CabacDecoder::new_borrowed(&data).unwrap();

        // A terminated CABAC segment aligns to byte 2; consume two bytes of raw
        // PCM even though the engine had read far ahead of them.
        dec.byte_align();
        assert_eq!(dec.read_pcm_bits(16), 0x1234);
        dec.reinit_after_pcm();

        // Reinitialization must begin at byte 4, not at the read-ahead.
        assert_eq!(
            offset_of(&dec),
            (u32::from(data[4]) << 1) | u32::from(data[5] >> 7)
        );
        assert_eq!(dec.bit_position(), 4 * 8 + 9);
    }

    #[test]
    fn pcm_bits_cross_bytes_and_pad_with_ones() {
        let data = [0x00, 0x00, 0b1010_0101, 0b1100_0011, 0x0f];
        let mut dec = CabacDecoder::new_borrowed(&data).unwrap();
        dec.byte_align();
        assert_eq!(dec.read_pcm_bits(3), 0b101);
        assert_eq!(dec.read_pcm_bits(7), 0b001_0111);
        assert_eq!(dec.read_pcm_bits(0), 0);
        assert_eq!(dec.read_pcm_bits(6), 0b00_0011);
        // One real byte left, then stuffing.
        assert_eq!(dec.read_pcm_bits(32), 0x0fff_ffff);
        assert_eq!(dec.read_pcm_bits(32), u32::MAX);
        dec.reinit_after_pcm();
        assert_eq!(offset_of(&dec), 0x1ff);
    }

    /// Corrupt input can leave `offset >= range`. Nothing may panic, and bypass
    /// runs must stay within the requested width for callers that index.
    #[test]
    fn corrupt_state_stays_in_bounds() {
        let data = [0xff; 16];
        let mut rng = XorShift(0x1234_5678_9abc_def1);
        for _ in 0..200 {
            // Initial offset 511 is already above the range of 510.
            let mut dec = CabacDecoder::new_borrowed(&data).unwrap();
            let mut ctx = CtxModel::new(rng.below(63) as u8, rng.below(2) as u8);
            for _ in 0..300 {
                match rng.below(6) {
                    0 => {
                        dec.decode_bin(&mut ctx);
                        assert!(ctx.state < 128);
                    }
                    1 => {
                        dec.decode_bypass();
                    }
                    2 => {
                        let n = rng.below(33);
                        let bins = dec.decode_bypass_bits(n);
                        assert!(u64::from(bins) < 1u64 << n);
                    }
                    3 => {
                        dec.decode_short_remaining(rng.below(8));
                    }
                    4 => {
                        dec.decode_terminate();
                    }
                    _ => dec.align_bypass(),
                }
            }
        }
    }
}
