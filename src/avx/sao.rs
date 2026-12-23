/*
 * // Copyright (c) Radzivon Bartoshyk 7/2026. All rights reserved.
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

use core::arch::x86_64::*;

use crate::sao::apply_sao_plane_banded_scalar;

#[inline(always)]
fn sao_max_value(bd: u8) -> Option<i32> {
    1u32.checked_shl(bd as u32)
        .map(|v| v.saturating_sub(1) as i32)
}

#[inline(always)]
fn dst_row_base(y: usize, w: usize, band_y0: usize) -> Option<usize> {
    y.checked_sub(band_y0).and_then(|yy| yy.checked_mul(w))
}

#[inline(always)]
fn src_row_base(y: usize, w: usize) -> Option<usize> {
    y.checked_mul(w)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_u16x16(src: &[u16; 16]) -> __m256i {
    unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_u16x16(dst: &mut [u16; 16], v: __m256i) {
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) };
}

#[inline]
#[target_feature(enable = "avx2")]
fn shr_epi32_avx2(v: __m256i, shift: u8) -> __m256i {
    _mm256_srl_epi32(v, _mm_cvtsi32_si128(shift.min(11) as i32))
}

#[inline]
#[target_feature(enable = "avx2")]
fn u16x16_to_i32x8_pair(v: __m256i) -> (__m256i, __m256i) {
    let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v));
    let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(v));
    (lo, hi)
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_u16x16_from_i32x8_pair(lo: __m256i, hi: __m256i) -> __m256i {
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(lo, hi))
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_mask_u16x16_from_i32x8_pair(lo: __m256i, hi: __m256i) -> __m256i {
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(lo, hi))
}

#[inline]
#[target_feature(enable = "avx2")]
fn clamp_i32x8(v: __m256i, zero: __m256i, max: __m256i) -> __m256i {
    _mm256_min_epi32(_mm256_max_epi32(v, zero), max)
}

#[inline]
#[target_feature(enable = "avx2")]
fn band_offset8_avx2(
    samples: __m256i,
    offsets: &[i32; 4],
    band_pos: __m256i,
    shift: u8,
    zero: __m256i,
    max: __m256i,
) -> (__m256i, __m256i) {
    let band = shr_epi32_avx2(samples, shift);
    let rel = _mm256_sub_epi32(band, band_pos);
    let mut off = zero;

    let m0 = _mm256_cmpeq_epi32(rel, zero);
    off = _mm256_blendv_epi8(off, _mm256_set1_epi32(offsets[0]), m0);
    let m1 = _mm256_cmpeq_epi32(rel, _mm256_set1_epi32(1));
    off = _mm256_blendv_epi8(off, _mm256_set1_epi32(offsets[1]), m1);
    let m2 = _mm256_cmpeq_epi32(rel, _mm256_set1_epi32(2));
    off = _mm256_blendv_epi8(off, _mm256_set1_epi32(offsets[2]), m2);
    let m3 = _mm256_cmpeq_epi32(rel, _mm256_set1_epi32(3));
    off = _mm256_blendv_epi8(off, _mm256_set1_epi32(offsets[3]), m3);

    let active = _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3));
    (
        clamp_i32x8(_mm256_add_epi32(samples, off), zero, max),
        active,
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn band_offset16_avx2(
    dst: &[u16; 16],
    src: &[u16; 16],
    offsets: &[i32; 4],
    band_pos: __m256i,
    shift: u8,
    zero: __m256i,
    max: __m256i,
) -> __m256i {
    let old = load_u16x16(dst);
    let s = load_u16x16(src);
    let (s_lo, s_hi) = u16x16_to_i32x8_pair(s);
    let (lo, mlo) = band_offset8_avx2(s_lo, offsets, band_pos, shift, zero, max);
    let (hi, mhi) = band_offset8_avx2(s_hi, offsets, band_pos, shift, zero, max);
    let out = pack_u16x16_from_i32x8_pair(lo, hi);
    let mask = pack_mask_u16x16_from_i32x8_pair(mlo, mhi);
    _mm256_blendv_epi8(old, out, mask)
}

#[inline]
#[target_feature(enable = "avx2")]
fn band_offset_tail16_avx2(
    dst: &mut [u16],
    src: &[u16],
    offsets: &[i32; 4],
    band_pos: __m256i,
    shift: u8,
    zero: __m256i,
    max: __m256i,
) {
    debug_assert!(dst.len() <= 16 && src.len() >= dst.len());
    if dst.is_empty() {
        return;
    }

    let mut d = [0u16; 16];
    let mut s = [0u16; 16];
    d[..dst.len()].copy_from_slice(&dst[..]);
    s[..dst.len()].copy_from_slice(&src[..dst.len()]);
    let out = band_offset16_avx2(&d, &s, offsets, band_pos, shift, zero, max);
    let mut tmp = [0u16; 16];
    store_u16x16(&mut tmp, out);
    let len = dst.len();
    dst.copy_from_slice(&tmp[..len]);
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn apply_sao_band_offset_avx2_impl(
    dst_plane: &mut [u16],
    src_full: &[u16],
    w: usize,
    band_y0: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    offsets: &[i32; 4],
    band_pos: u8,
    bd: u8,
) {
    if w == 0 || x_end <= x0 || y_end <= y0 || y_end <= band_y0 {
        return;
    }
    let Some(max_val) = sao_max_value(bd) else {
        return;
    };
    let max = _mm256_set1_epi32(max_val);
    let zero = _mm256_setzero_si256();
    let band_pos_v = _mm256_set1_epi32(band_pos as i32);
    let shift = bd.saturating_sub(5);

    for y in y0..y_end {
        let Some(src_base) = src_row_base(y, w) else {
            continue;
        };
        let Some(dst_base) = dst_row_base(y, w, band_y0) else {
            continue;
        };
        let src_range = src_base + x0..src_base + x_end;
        let dst_range = dst_base + x0..dst_base + x_end;
        let (Some(src_row), Some(dst_row)) =
            (src_full.get(src_range), dst_plane.get_mut(dst_range))
        else {
            continue;
        };

        let (src16, src_tail) = src_row.as_chunks::<16>();
        let (dst16, dst_tail) = dst_row.as_chunks_mut::<16>();
        for (src, dst) in src16.iter().zip(dst16.iter_mut()) {
            let out = band_offset16_avx2(dst, src, offsets, band_pos_v, shift, zero, max);
            store_u16x16(dst, out);
        }
        band_offset_tail16_avx2(dst_tail, src_tail, offsets, band_pos_v, shift, zero, max);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn band_offset_tail16_inplace_avx2(
    dst: &mut [u16],
    offsets: &[i32; 4],
    band_pos: __m256i,
    shift: u8,
    zero: __m256i,
    max: __m256i,
) {
    debug_assert!(dst.len() <= 16);
    if dst.is_empty() {
        return;
    }

    let mut d: [u16; 16] = [0u16; 16];
    d[..dst.len()].copy_from_slice(&dst[..]);
    let out = band_offset16_avx2(&d, &d, offsets, band_pos, shift, zero, max);
    let mut tmp = [0u16; 16];
    store_u16x16(&mut tmp, out);
    let len = dst.len();
    dst.copy_from_slice(&tmp[..len]);
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn apply_sao_band_offset_inplace_avx2_impl(
    dst_plane: &mut [u16],
    w: usize,
    band_y0: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    offsets: &[i32; 4],
    band_pos: u8,
    bd: u8,
) {
    if w == 0 || x_end <= x0 || y_end <= y0 || y_end <= band_y0 {
        return;
    }
    let Some(max_val) = sao_max_value(bd) else {
        return;
    };
    let max = _mm256_set1_epi32(max_val);
    let zero = _mm256_setzero_si256();
    let band_pos_v = _mm256_set1_epi32(band_pos as i32);
    let shift = bd.saturating_sub(5);

    for y in y0..y_end {
        let Some(dst_base) = dst_row_base(y, w, band_y0) else {
            continue;
        };
        let dst_range = dst_base + x0..dst_base + x_end;
        let Some(dst_row) = dst_plane.get_mut(dst_range) else {
            continue;
        };

        let (dst16, dst_tail) = dst_row.as_chunks_mut::<16>();
        for dst in dst16.iter_mut() {
            let out = band_offset16_avx2(&*dst, &*dst, offsets, band_pos_v, shift, zero, max);
            store_u16x16(dst, out);
        }
        band_offset_tail16_inplace_avx2(dst_tail, offsets, band_pos_v, shift, zero, max);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_band_offset_inplace_avx2(
    dst: &mut [u16],
    w: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    offsets: &[i32; 4],
    band_pos: u8,
    bd: u8,
) {
    unsafe {
        apply_sao_band_offset_inplace_avx2_impl(
            dst, w, 0, x0, y0, x_end, y_end, offsets, band_pos, bd,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_band_offset_banded_inplace_avx2(
    dst_band: &mut [u16],
    w: usize,
    band_y0: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    offsets: &[i32; 4],
    band_pos: u8,
    bd: u8,
) {
    unsafe {
        apply_sao_band_offset_inplace_avx2_impl(
            dst_band, w, band_y0, x0, y0, x_end, y_end, offsets, band_pos, bd,
        )
    }
}

/// Apply one set of edge offsets to sixteen centres with both neighbours
/// available.
///
/// `plus` and `minus` map `sign(s - n1) + sign(s - n2) + 2` to the magnitude
/// of that class's offset when it is positive and when it is negative. A zero
/// offset leaves the destination unchanged, as in the scalar path, even when
/// the destination differs from the source picture.
#[inline]
#[target_feature(enable = "avx2")]
fn edge_offset16_avx2(
    dst: &mut [u16; 16],
    samples: &[u16; 16],
    n1: &[u16; 16],
    n2: &[u16; 16],
    plus: __m256i,
    minus: __m256i,
    max: __m256i,
) {
    // There is no unsigned 16-bit comparison: flip the top bit of each side.
    let bias = _mm256_set1_epi16(i16::MIN);
    let s = load_u16x16(samples);
    let old = load_u16x16(dst);
    let c = _mm256_xor_si256(s, bias);
    let a = _mm256_xor_si256(load_u16x16(n1), bias);
    let b = _mm256_xor_si256(load_u16x16(n2), bias);

    // Each true comparison is -1, so a difference of two is the sign of
    // `s - neighbour`. The class index goes in the low byte of each lane.
    // Bit 7 of the high byte makes the byte shuffle return zero there, which
    // widens the looked-up byte to the 16-bit lane.
    let sa = _mm256_sub_epi16(_mm256_cmpgt_epi16(a, c), _mm256_cmpgt_epi16(c, a));
    let sb = _mm256_sub_epi16(_mm256_cmpgt_epi16(b, c), _mm256_cmpgt_epi16(c, b));
    let idx = _mm256_add_epi16(
        _mm256_add_epi16(sa, sb),
        _mm256_set1_epi16(0x8002u16 as i16),
    );
    let plus = _mm256_shuffle_epi8(plus, idx);
    let minus = _mm256_shuffle_epi8(minus, idx);

    // One of the two magnitudes is zero. Saturating both ways clips at zero
    // and at 65535 for any sample value; `max` then clips to the bit depth.
    let out = _mm256_subs_epu16(_mm256_adds_epu16(s, plus), minus);
    let out = _mm256_min_epu16(out, max);
    let unchanged = _mm256_cmpeq_epi16(_mm256_or_si256(plus, minus), _mm256_setzero_si256());
    store_u16x16(dst, _mm256_blendv_epi8(out, old, unchanged));
}

/// [`edge_offset16_avx2`] for eight centres, for rows shorter than sixteen.
#[inline]
#[target_feature(enable = "avx2")]
fn edge_offset8_avx2(
    dst: &mut [u16; 8],
    samples: &[u16; 8],
    n1: &[u16; 8],
    n2: &[u16; 8],
    plus: __m128i,
    minus: __m128i,
    max: __m128i,
) {
    let load = |v: &[u16; 8]| unsafe { _mm_loadu_si128(v.as_ptr().cast::<__m128i>()) };
    let bias = _mm_set1_epi16(i16::MIN);
    let s = load(samples);
    let old = load(dst);
    let c = _mm_xor_si128(s, bias);
    let a = _mm_xor_si128(load(n1), bias);
    let b = _mm_xor_si128(load(n2), bias);

    let sa = _mm_sub_epi16(_mm_cmpgt_epi16(a, c), _mm_cmpgt_epi16(c, a));
    let sb = _mm_sub_epi16(_mm_cmpgt_epi16(b, c), _mm_cmpgt_epi16(c, b));
    let idx = _mm_add_epi16(_mm_add_epi16(sa, sb), _mm_set1_epi16(0x8002u16 as i16));
    let plus = _mm_shuffle_epi8(plus, idx);
    let minus = _mm_shuffle_epi8(minus, idx);

    let out = _mm_subs_epu16(_mm_adds_epu16(s, plus), minus);
    let out = _mm_min_epu16(out, max);
    let unchanged = _mm_cmpeq_epi16(_mm_or_si128(plus, minus), _mm_setzero_si128());
    let out = _mm_blendv_epi8(out, old, unchanged);
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast::<__m128i>(), out) };
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
fn apply_sao_edge_offset_avx2_impl(
    dst: &mut [u16],
    src: &[u16],
    w: usize,
    h: usize,
    band_y0: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    offsets: &[i32; 4],
    eo_class: u8,
    bd: u8,
) {
    // A missing neighbour makes the centre ineligible. Clip only at picture
    // edges. An adjacent CTB or band can still supply either neighbour.
    let dx = usize::from(eo_class != 1);
    let dy = usize::from(eo_class != 0);
    let x0 = x0.max(dx);
    let x_end = x_end.min(w.saturating_sub(dx));
    let y0 = y0.max(dy).max(band_y0);
    let y_end = y_end.min(h.saturating_sub(dy));
    if x_end <= x0 || y_end <= y0 || *offsets == [0; 4] {
        return;
    }
    let len = x_end - x0;
    // The tables hold offset magnitudes as bytes. HEVC offsets stay within
    // 124 up to 12-bit samples; range-extension scaling can exceed a byte
    // only above that.
    if len < 8 || bd > 16 || offsets.iter().any(|v| v.unsigned_abs() > 255) {
        return apply_sao_plane_banded_scalar(
            dst, src, w, h, band_y0, x0, y0, x_end, y_end, 2, offsets, 0, eo_class, bd,
        );
    }
    // Indexed by `sign + sign + 2`: two classes below the centre value, none,
    // two above.
    let by_class = [offsets[0], offsets[1], 0, offsets[2], offsets[3]];
    let mut plus = [0u8; 16];
    let mut minus = [0u8; 16];
    for (i, offset) in by_class.into_iter().enumerate() {
        plus[i] = offset.max(0) as u8;
        minus[i] = (-offset).max(0) as u8;
    }
    let plus8 = unsafe { _mm_loadu_si128(plus.as_ptr().cast::<__m128i>()) };
    let minus8 = unsafe { _mm_loadu_si128(minus.as_ptr().cast::<__m128i>()) };
    let plus16 = _mm256_broadcastsi128_si256(plus8);
    let minus16 = _mm256_broadcastsi128_si256(minus8);
    let max = ((1u32 << bd) - 1) as u16 as i16;
    let max8 = _mm_set1_epi16(max);
    let max16 = _mm256_set1_epi16(max);
    let step = match eo_class {
        0 => 1,
        1 => w,
        2 => w + 1,
        _ => w - 1,
    };
    for y in y0..y_end {
        let src_base = y * w + x0;
        let dst_base = (y - band_y0) * w + x0;
        let (Some(mid), Some(a), Some(b), Some(row)) = (
            src.get(src_base..src_base + len),
            src.get(src_base - step..src_base - step + len),
            src.get(src_base + step..src_base + step + len),
            dst.get_mut(dst_base..dst_base + len),
        ) else {
            continue;
        };

        let (dst16, tail) = row.as_chunks_mut::<16>();
        let tail_len = tail.len();
        for (((d, s), n1), n2) in dst16
            .iter_mut()
            .zip(mid.as_chunks::<16>().0)
            .zip(a.as_chunks::<16>().0)
            .zip(b.as_chunks::<16>().0)
        {
            edge_offset16_avx2(d, s, n1, n2, plus16, minus16, max16);
        }
        if tail_len == 0 {
            continue;
        }
        // Replaying samples that an earlier vector covered is exact. Source
        // and neighbours are immutable, and lanes with no offset preserve
        // the old value.
        if len >= 16 {
            edge_offset16_avx2(
                row.last_chunk_mut::<16>().unwrap(),
                mid.last_chunk::<16>().unwrap(),
                a.last_chunk::<16>().unwrap(),
                b.last_chunk::<16>().unwrap(),
                plus16,
                minus16,
                max16,
            );
        } else {
            // Eight to fifteen samples: two vectors of eight cover the row.
            edge_offset8_avx2(
                row.first_chunk_mut::<8>().unwrap(),
                mid.first_chunk::<8>().unwrap(),
                a.first_chunk::<8>().unwrap(),
                b.first_chunk::<8>().unwrap(),
                plus8,
                minus8,
                max8,
            );
            edge_offset8_avx2(
                row.last_chunk_mut::<8>().unwrap(),
                mid.last_chunk::<8>().unwrap(),
                a.last_chunk::<8>().unwrap(),
                b.last_chunk::<8>().unwrap(),
                plus8,
                minus8,
                max8,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_plane_avx2(
    dst: &mut [u16],
    src: &[u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    type_idx: u8,
    offsets: &[i32; 4],
    band_pos: u8,
    eo_class: u8,
    bd: u8,
) {
    if x_end <= x0 || y_end <= y0 {
        return;
    }

    unsafe {
        match type_idx {
            1 => apply_sao_band_offset_avx2_impl(
                dst, src, w, 0, x0, y0, x_end, y_end, offsets, band_pos, bd,
            ),
            2 => apply_sao_edge_offset_avx2_impl(
                dst, src, w, h, 0, x0, y0, x_end, y_end, offsets, eo_class, bd,
            ),
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_plane_banded_avx2(
    dst_band: &mut [u16],
    src_full: &[u16],
    w: usize,
    h: usize,
    band_y0: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    type_idx: u8,
    offsets: &[i32; 4],
    band_pos: u8,
    eo_class: u8,
    bd: u8,
) {
    if x_end <= x0 || y_end <= y0 {
        return;
    }

    unsafe {
        match type_idx {
            1 => apply_sao_band_offset_avx2_impl(
                dst_band, src_full, w, band_y0, x0, y0, x_end, y_end, offsets, band_pos, bd,
            ),
            2 => apply_sao_edge_offset_avx2_impl(
                dst_band, src_full, w, h, band_y0, x0, y0, x_end, y_end, offsets, eo_class, bd,
            ),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sao::apply_sao_plane_scalar;

    #[test]
    fn edge_offsets_match_scalar_at_picture_and_band_edges() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for bd in [8, 10, 12, 16] {
            let max = ((1u32 << bd) - 1) as u16;
            // Rows of fewer than eight samples, of eight to fifteen, and of
            // sixteen or more with and without a tail.
            for (w, h) in [
                (1usize, 1usize),
                (8, 3),
                (10, 9),
                (13, 6),
                (17, 13),
                (18, 4),
                (26, 5),
                (33, 12),
                (34, 3),
                (64, 19),
                (70, 4),
            ] {
                let src: Vec<_> = (0..w * h)
                    .map(|i| {
                        let x = i % w;
                        let y = i / w;
                        match (x / 2 + y / 3) % 5 {
                            0 => 0,
                            1 => max,
                            2 => max / 2,
                            _ => ((x * 31 + y * 57 + x * y * 97) as u16) & max,
                        }
                    })
                    .collect();
                for eo_class in 0..4 {
                    for offsets in [
                        [124, 16, -8, -124],
                        [255, 1, -1, -255],
                        [-7, 0, 0, 5],
                        [0, 3, -7, 0],
                        [0; 4],
                        [256, 2, -3, -256],
                    ] {
                        for (x0, y0, x_end, y_end) in [
                            (0, 0, w, h),
                            (2, 1, w.saturating_sub(3), h.saturating_sub(1)),
                        ] {
                            if x0 >= x_end || y0 >= y_end {
                                continue;
                            }
                            // A different initial destination exposes writes to
                            // inactive lanes, including repeated tail samples.
                            let mut expected = vec![u16::MAX; src.len()];
                            let mut actual = expected.clone();
                            apply_sao_plane_scalar(
                                &mut expected,
                                &src,
                                w,
                                h,
                                x0,
                                y0,
                                x_end,
                                y_end,
                                2,
                                &offsets,
                                0,
                                eo_class,
                                bd,
                            );
                            apply_sao_plane_avx2(
                                &mut actual,
                                &src,
                                w,
                                h,
                                x0,
                                y0,
                                x_end,
                                y_end,
                                2,
                                &offsets,
                                0,
                                eo_class,
                                bd,
                            );
                            assert_eq!(actual, expected, "{w}x{h} bd {bd} class {eo_class}");
                            let mut band = vec![u16::MAX; (y_end - y0) * w];
                            apply_sao_plane_banded_avx2(
                                &mut band, &src, w, h, y0, x0, y0, x_end, y_end, 2, &offsets, 0,
                                eo_class, bd,
                            );
                            assert_eq!(band, &expected[y0 * w..y_end * w]);
                        }
                    }
                }
            }
        }
    }
}
