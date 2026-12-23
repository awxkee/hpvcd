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

use crate::transform::{
    DequantParams, NarrowDequant, ScalingMatrix, TransformSkipParams, dequantize_into_scalar_i16,
    dequantize_into_scalar_i32, dequantize_scaled_into_scalar_i16,
    dequantize_scaled_into_scalar_i32, dequantize_transform_skip_into_scalar_i16,
    dequantize_transform_skip_into_scalar_i32, dequantize_transform_skip_scaled_into_scalar_i16,
    dequantize_transform_skip_scaled_into_scalar_i32,
};

#[inline(always)]
fn supported_n(n: usize) -> bool {
    matches!(n, 4 | 8 | 16 | 32)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_i32x8(src: &[i32; 8]) -> __m256i {
    unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_i32x8(dst: &mut [i32; 8], v: __m256i) {
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_i16x16(dst: &mut [i16; 16], v: __m256i) {
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_i32x8_to_i16x16(lo: __m256i, hi: __m256i) -> __m256i {
    // vpackssdw is lane-local: [lo0..3, hi0..3 | lo4..7, hi4..7].
    // Reorder qwords into the natural output order: [lo0..7, hi0..7].
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(lo, hi))
}

/// Divide the multiplier and rounding term by the same power of two as
/// the denominator to keep the product and rounding term in i32.
#[inline]
fn reduced_params(params: DequantParams, scaled: bool) -> (i32, i32, i32) {
    // With a flat list the factor always contains 16 and shift >= 5.
    // Removing these four bits is enough for every 8- and 10-bit QP.
    // The largest product plus rounding is below 32768 * 65536.
    if !scaled && params.factor <= 16 * 65535 {
        return (
            (params.factor >> 4) as i32,
            (params.add >> 4) as i32,
            params.shift - 4,
        );
    }
    // After cancelling every available power of two, a remaining right
    // shift implies a factor of at most 57, or 57 * 255 with a list.
    let base = if scaled {
        params.factor >> 4
    } else {
        params.factor
    };
    let drop = base.trailing_zeros().min(params.shift as u32);
    let factor = (base >> drop) as i32;
    let shift = params.shift - drop as i32;
    debug_assert!(factor > 0 && factor <= 32768 && (factor <= 57 || shift == 0));
    (factor, (params.add >> drop) as i32, shift)
}

#[inline]
#[target_feature(enable = "avx2")]
fn clip(v: __m256i) -> __m256i {
    _mm256_max_epi32(
        _mm256_min_epi32(v, _mm256_set1_epi32(32767)),
        _mm256_set1_epi32(-32768),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn dequant8(levels: &[i32; 8], factor: __m256i, add: __m256i, shift: __m128i) -> __m256i {
    let product = _mm256_mullo_epi32(clip(load_i32x8(levels)), factor);
    _mm256_sra_epi32(_mm256_add_epi32(product, add), shift)
}

#[inline]
#[target_feature(enable = "avx2")]
fn scaled_factors(entries: __m128i, scale: __m256i) -> [__m256i; 2] {
    [entries, _mm_srli_si128::<8>(entries)].map(|bytes| {
        let product = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(bytes), scale);
        // Larger factors occur only with no remaining shift. They saturate
        // any nonzero input, including -1, which must produce -32768.
        _mm256_min_epi32(product, _mm256_set1_epi32(32768))
    })
}

#[inline]
#[target_feature(enable = "avx2")]
fn dequant_wide<T>(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: Option<ScalingMatrix<'_>>,
    out: &mut [T],
    store: impl Fn(&mut [T; 16], __m256i, __m256i),
) {
    let (factor, round, shift) = reduced_params(params, scaling.is_some());
    let scale = _mm256_set1_epi32(factor);
    let shift = _mm_cvtsi32_si128(shift);
    let add = _mm256_set1_epi32(round);
    let src = levels[..n * n].as_chunks::<16>().0;
    let dst = out[..n * n].as_chunks_mut::<16>().0;
    let kernel = |s: &[i32; 16], d: &mut [T; 16], [f0, f1]: [__m256i; 2]| {
        let lanes = s.as_chunks::<8>().0;
        let lo = dequant8(&lanes[0], f0, add, shift);
        let hi = dequant8(&lanes[1], f1, add, shift);
        store(d, lo, hi);
    };
    if let Some(scaling) = scaling {
        let build = |entries| scaled_factors(entries, scale);
        scaled_block(n, src, dst, scaling, build, kernel);
    } else {
        for (s, d) in src.iter().zip(dst) {
            kernel(s, d, [scale; 2]);
        }
    }
}

#[target_feature(enable = "avx2")]
fn dequant_wide_i16(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: Option<ScalingMatrix<'_>>,
    out: &mut [i16],
) {
    dequant_wide(levels, n, params, scaling, out, |d, lo, hi| {
        store_i16x16(d, pack_i32x8_to_i16x16(lo, hi))
    });
}

#[target_feature(enable = "avx2")]
fn dequant_wide_i32(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: Option<ScalingMatrix<'_>>,
    out: &mut [i32],
) {
    dequant_wide(levels, n, params, scaling, out, |d, lo, hi| {
        let lanes = d.as_chunks_mut::<8>().0;
        store_i32x8(&mut lanes[0], clip(lo));
        store_i32x8(&mut lanes[1], clip(hi));
    });
}

#[target_feature(enable = "avx2")]
fn dequant_unclipped_i32(levels: &[i32], n: usize, params: DequantParams, out: &mut [i32]) {
    let scale = _mm256_set1_epi32(params.factor as i32);
    let add = _mm256_set1_epi32(params.add as i32);
    let shift = _mm_cvtsi32_si128(params.shift);
    let src = levels[..n * n].as_chunks::<8>().0;
    let dst = out[..n * n].as_chunks_mut::<8>().0;
    for (s, d) in src.iter().zip(dst) {
        let product = _mm256_mullo_epi32(load_i32x8(s), scale);
        store_i32x8(d, _mm256_sra_epi32(_mm256_add_epi32(product, add), shift));
    }
}

// Transform skip rounds a second time, after clipping the dequantized
// coefficient. Keep the two shifts separate, even for a flat scaling list.
#[inline]
#[target_feature(enable = "avx2")]
fn skip_residual(v: __m256i, params: TransformSkipParams) -> __m256i {
    let v = clip(v);
    // For 4x4, tr_shift is 15 - bit_depth - 2, i.e. 1..=5.
    debug_assert!((1..=5).contains(&params.tr_shift));
    _mm256_sra_epi32(
        _mm256_add_epi32(v, _mm256_set1_epi32(params.tr_add)),
        _mm_cvtsi32_si128(params.tr_shift),
    )
}

// Specialize both stores so flat 4x4 blocks avoid the scaling-list setup
// even when the caller lacks AVX2 and cannot inline the target-feature call.
#[target_feature(enable = "avx2")]
fn dequant_skip_i16<const SCALED: bool>(
    levels: &[i32],
    params: TransformSkipParams,
    scaling: Option<ScalingMatrix<'_>>,
    out: &mut [i16],
) {
    dequant_wide(
        levels,
        4,
        params.dequant,
        if SCALED { scaling } else { None },
        out,
        |dst, lo, hi| {
            let lo = skip_residual(lo, params);
            let hi = skip_residual(hi, params);
            store_i16x16(dst, pack_i32x8_to_i16x16(lo, hi));
        },
    );
}

#[target_feature(enable = "avx2")]
fn dequant_skip_i32<const SCALED: bool>(
    levels: &[i32],
    params: TransformSkipParams,
    scaling: Option<ScalingMatrix<'_>>,
    out: &mut [i32],
) {
    dequant_wide(
        levels,
        4,
        params.dequant,
        if SCALED { scaling } else { None },
        out,
        |dst, lo, hi| {
            let lanes = dst.as_chunks_mut::<8>().0;
            store_i32x8(&mut lanes[0], skip_residual(lo, params));
            store_i32x8(&mut lanes[1], skip_residual(hi, params));
        },
    );
}

/// For an integral dequantization step the rounding bias disappears.
/// Each input already occupies a dword. A zero in the high half of the
/// multiplier makes VPMADDWD multiply just the signed low half of each
/// input, with a full 32-bit product. Packing clips the result to i16.
#[target_feature(enable = "avx2")]
fn dequant_integer_i16(levels: &[i32], n: usize, multiplier: i32, out: &mut [i16]) {
    let factor = _mm256_set1_epi32(multiplier);
    let src = levels[..n * n].as_chunks::<16>().0;
    let dst = out[..n * n].as_chunks_mut::<16>().0;
    for (s, d) in src.iter().zip(dst) {
        let a = s.as_chunks::<8>().0;
        let lo = _mm256_madd_epi16(load_i32x8(&a[0]), factor);
        let hi = _mm256_madd_epi16(load_i32x8(&a[1]), factor);
        store_i16x16(d, pack_i32x8_to_i16x16(lo, hi));
    }
}

/// Dequantize sixteen levels with one 16-bit multiply.
///
/// The caller guarantees that every level shifted left by `pre` fits i16, so
/// the pack and the shift are exact. `factor` holds the multiplier aligned so
/// that the rounding multiply returns `(level * multiplier + round) >> shift`
/// with nothing left to clip.
#[inline]
#[target_feature(enable = "avx2")]
fn dequant16_narrow_avx2(levels: &[i32; 16], factor: __m256i, pre: __m128i) -> __m256i {
    let src = levels.as_chunks::<8>().0;
    let values = pack_i32x8_to_i16x16(load_i32x8(&src[0]), load_i32x8(&src[1]));
    _mm256_mulhrs_epi16(_mm256_sll_epi16(values, pre), factor)
}

#[target_feature(enable = "avx2")]
fn dequantize_narrow_avx2_impl(levels: &[i32], n: usize, plan: NarrowDequant, out: &mut [i16]) {
    let src = levels[..n * n].as_chunks::<16>().0;
    let dst = out[..n * n].as_chunks_mut::<16>().0;
    let factor = _mm256_set1_epi16((plan.odd << plan.up) as i16);
    let pre = _mm_cvtsi32_si128(plan.pre);
    for (a, b) in src.iter().zip(dst) {
        store_i16x16(b, dequant16_narrow_avx2(a, factor, pre));
    }
}

/// Dequantize a block with a scaling list, one group of rows at a time.
///
/// With `REPS == 1` a vector of sixteen samples takes sixteen scaling-list
/// entries as they are: a whole 4×4 block or two rows of an 8×8 one.
/// Otherwise `VECS` vectors make one transform row and `REPS` transform rows
/// share a scaling-list row: each entry covers a 2×2 or 4×4 square, so the
/// factors are built once for all of them. Only the first sample uses DC.
#[inline]
#[target_feature(enable = "avx2")]
fn scaled_rows<const VECS: usize, const REPS: usize, T, F: Copy>(
    src: &[[i32; 16]],
    dst: &mut [[T; 16]],
    scaling: ScalingMatrix<'_>,
    build: impl Fn(__m128i) -> F,
    kernel: impl Fn(&[i32; 16], &mut [T; 16], F),
) {
    let (coeffs, dc) = scaling.matrix_bytes();
    // Units of `REPS` transform rows, each of `VECS` vectors.
    let src = src.as_chunks::<VECS>().0.as_chunks::<REPS>().0;
    let dst = dst.as_chunks_mut::<VECS>().0.as_chunks_mut::<REPS>().0;
    for (r, (src, dst)) in src.iter().zip(dst).enumerate() {
        // Thirty-two entries hold the widest row, split over two registers.
        let zero = _mm_setzero_si128();
        let (lo, hi) = if REPS == 1 {
            let entries = coeffs.as_chunks::<16>().0[r].as_ptr();
            (unsafe { _mm_loadu_si128(entries.cast::<__m128i>()) }, zero)
        } else {
            let entries = coeffs.as_chunks::<8>().0[r].as_ptr();
            let once = unsafe { _mm_loadl_epi64(entries.cast::<__m128i>()) };
            let twice = _mm_unpacklo_epi8(once, once);
            if REPS == 2 {
                (twice, zero)
            } else {
                (
                    _mm_unpacklo_epi8(twice, twice),
                    _mm_unpackhi_epi8(twice, twice),
                )
            }
        };
        let factors: [F; VECS] = std::array::from_fn(|i| build([lo, hi][i]));
        for (rep, (src, dst)) in src.iter().zip(dst).enumerate() {
            let mut factors = factors;
            if REPS > 1 && r == 0 && rep == 0 {
                factors[0] = build(_mm_insert_epi8::<0>(lo, i32::from(dc)));
            }
            for ((a, b), factor) in src.iter().zip(dst).zip(factors) {
                kernel(a, b, factor);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn scaled_block<T, F: Copy>(
    n: usize,
    src: &[[i32; 16]],
    dst: &mut [[T; 16]],
    scaling: ScalingMatrix<'_>,
    build: impl Fn(__m128i) -> F,
    kernel: impl Fn(&[i32; 16], &mut [T; 16], F),
) {
    match n {
        4 | 8 => scaled_rows::<1, 1, _, _>(src, dst, scaling, build, kernel),
        16 => scaled_rows::<1, 2, _, _>(src, dst, scaling, build, kernel),
        _ => scaled_rows::<2, 4, _, _>(src, dst, scaling, build, kernel),
    }
}

#[target_feature(enable = "avx2")]
fn dequantize_scaled_narrow_avx2_impl(
    levels: &[i32],
    n: usize,
    scale: i16,
    pre: i32,
    scaling: ScalingMatrix<'_>,
    out: &mut [i16],
) {
    let src = levels[..n * n].as_chunks::<16>().0;
    let dst = out[..n * n].as_chunks_mut::<16>().0;
    let scale = _mm256_set1_epi16(scale);
    let pre = _mm_cvtsi32_si128(pre);
    scaled_block(
        n,
        src,
        dst,
        scaling,
        |entries| _mm256_mullo_epi16(_mm256_cvtepu8_epi16(entries), scale),
        |s, d, factor| store_i16x16(d, dequant16_narrow_avx2(s, factor, pre)),
    );
}

pub(crate) fn dequantize_into_avx2(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    max_abs_level: i32,
    out: &mut [i32],
) {
    if !supported_n(n) || !params.simd_i16_range() {
        dequantize_into_scalar_i32(levels, n, params, max_abs_level, out);
        return;
    }
    // A bound on the positive result also bounds the negative side. With
    // at most 12 bits of shift the unrounded product fits i32 here too.
    if max_abs_level as u32 <= 32767
        && ((i64::from(max_abs_level) * params.factor + params.add) >> params.shift) <= 32767
    {
        unsafe { dequant_unclipped_i32(levels, n, params, out) }
    } else {
        unsafe { dequant_wide_i32(levels, n, params, None, out) }
    }
}

pub(crate) fn dequantize_into_avx2_16(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    max_abs_level: i32,
    out: &mut [i16],
) {
    if !supported_n(n) || !params.simd_i16_range() {
        dequantize_into_scalar_i16(levels, n, params, max_abs_level, out);
        return;
    }
    // DequantParams folds the default list value of 16 into the multiplier.
    // The largest integral step at any supported QP fits in a signed word.
    if params.factor & ((1_i64 << params.shift) - 1) == 0 && max_abs_level as u32 <= 32767 {
        let step = (params.factor >> params.shift) as i32;
        debug_assert!((1..=32767).contains(&step));
        unsafe { dequant_integer_i16(levels, n, step, out) };
        return;
    }
    if let Some(plan) = params.narrow(None, max_abs_level) {
        unsafe { dequantize_narrow_avx2_impl(levels, n, plan, out) }
        return;
    }
    unsafe { dequant_wide_i16(levels, n, params, None, out) }
}

pub(crate) fn dequantize_transform_skip_into_avx2(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    max_abs_level: i32,
    out: &mut [i32],
) {
    if n != 4 || !params.dequant.simd_i16_range() {
        dequantize_transform_skip_into_scalar_i32(levels, n, params, max_abs_level, out);
        return;
    }
    unsafe { dequant_skip_i32::<false>(levels, params, None, out) }
}

pub(crate) fn dequantize_transform_skip_into_avx2_16(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    max_abs_level: i32,
    out: &mut [i16],
) {
    if n != 4 || !params.dequant.simd_i16_range() {
        dequantize_transform_skip_into_scalar_i16(levels, n, params, max_abs_level, out);
        return;
    }
    unsafe { dequant_skip_i16::<false>(levels, params, None, out) }
}

pub(crate) fn dequantize_scaled_into_avx2(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: ScalingMatrix<'_>,
    max_abs_level: i32,
    out: &mut [i32],
) {
    if !supported_n(n) || !params.simd_i16_range() {
        dequantize_scaled_into_scalar_i32(levels, n, params, scaling, max_abs_level, out);
        return;
    }
    unsafe { dequant_wide_i32(levels, n, params, Some(scaling), out) }
}

pub(crate) fn dequantize_scaled_into_avx2_16(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: ScalingMatrix<'_>,
    max_abs_level: i32,
    out: &mut [i16],
) {
    if !supported_n(n) || !params.simd_i16_range() {
        dequantize_scaled_into_scalar_i16(levels, n, params, scaling, max_abs_level, out);
        return;
    }
    // VPMULHRSW rounds after shifting by 15. Align each multiplier by
    // 15 - (shift + pre) bits and put the remaining shift on the levels.
    // Choose the smallest pre that fits the largest multiplier in i16.
    // Any right shift of the base is exact: its odd part times even the
    // largest scaling-list entry is at most 57 * 255, and shift <= 12.
    let base = (params.factor >> 4) as u32;
    let bits = (u32::BITS - (base * scaling.max_coeff() as u32).leading_zeros()) as i32;
    let pre = (bits - params.shift).max(0);
    if pre <= 15 && max_abs_level as u32 <= (32767 >> pre) {
        let scale = ((i64::from(base) << 15) >> (params.shift + pre)) as i16;
        unsafe { dequantize_scaled_narrow_avx2_impl(levels, n, scale, pre, scaling, out) }
    } else {
        unsafe { dequant_wide_i16(levels, n, params, Some(scaling), out) }
    }
}

pub(crate) fn dequantize_transform_skip_scaled_into_avx2(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    max_abs_level: i32,
    out: &mut [i32],
) {
    if n != 4 || !params.dequant.simd_i16_range() {
        dequantize_transform_skip_scaled_into_scalar_i32(
            levels,
            n,
            params,
            scaling,
            max_abs_level,
            out,
        );
        return;
    }
    unsafe { dequant_skip_i32::<true>(levels, params, Some(scaling), out) }
}

pub(crate) fn dequantize_transform_skip_scaled_into_avx2_16(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    max_abs_level: i32,
    out: &mut [i16],
) {
    if n != 4 || !params.dequant.simd_i16_range() {
        dequantize_transform_skip_scaled_into_scalar_i16(
            levels,
            n,
            params,
            scaling,
            max_abs_level,
            out,
        );
        return;
    }
    unsafe { dequant_skip_i16::<true>(levels, params, Some(scaling), out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequant16_matches_scalar_for_bounded_levels() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        crate::transform::check_dequant16_bounded(
            dequantize_into_avx2_16,
            dequantize_scaled_into_avx2_16,
        );
    }

    #[test]
    fn dequant32_matches_scalar_around_the_unclipped_limit() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for n in [4, 8, 16, 32] {
            for bd in 8..=12 {
                for qp in 0..=51 + 6 * (i32::from(bd) - 8) {
                    let p = crate::transform::dequant_params(n, qp, bd, false);
                    let limit = (((32768_i64 << p.shift) - 1 - p.add) / p.factor).min(32767) as i32;
                    for bound in [limit, limit + 1] {
                        let levels: [i32; 1024] =
                            std::array::from_fn(|i| if i % 2 == 0 { bound } else { -bound });
                        let mut expected = [0; 1024];
                        let mut actual = [0; 1024];
                        dequantize_into_scalar_i32(&levels, n, p, bound, &mut expected);
                        dequantize_into_avx2(&levels, n, p, bound, &mut actual);
                        assert_eq!(actual, expected, "n={n} bd={bd} qp={qp} max={bound}");
                    }
                }
            }
        }
    }

    #[test]
    fn dequant_matches_scalar_at_clipping_and_rounding_limits() {
        use crate::transform::transform_skip_params;

        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Large entries can saturate even -1. Small entries expose whether
        // levels were clipped before multiplication. Vary lanes across rows.
        let entries = std::array::from_fn(|i| [255, 1, 0, 3, 57, 128, 16][i % 7]);
        let mut expected = [0; 1024];
        let mut actual = [0; 1024];
        let mut packed = [0; 1024];
        for n in [4, 8, 16, 32] {
            let scaling = ScalingMatrix::new(&entries, 127, n, false);
            let expected = &mut expected[..n * n];
            let actual = &mut actual[..n * n];
            let packed = &mut packed[..n * n];
            for bound in [1, 31, 32767, 32768, i32::MAX] {
                let levels: [i32; 1024] = std::array::from_fn(|i| {
                    [-1, bound, -bound, 1, 0, bound / 2, -(bound / 2), 1, -1][i % 9]
                });
                let levels = &levels[..n * n];
                for bd in 8..=12 {
                    for qp in 0..=51 + 6 * (i32::from(bd) - 8) {
                        let skip = transform_skip_params(n, qp, bd, false);
                        let p = skip.dequant;
                        dequantize_into_scalar_i32(levels, n, p, bound, expected);
                        dequantize_into_avx2(levels, n, p, bound, actual);
                        assert_eq!(actual, expected, "plain n={n} bd={bd} qp={qp} max={bound}");
                        dequantize_scaled_into_scalar_i32(levels, n, p, scaling, bound, expected);
                        dequantize_scaled_into_avx2(levels, n, p, scaling, bound, actual);
                        assert_eq!(actual, expected, "scaled n={n} bd={bd} qp={qp} max={bound}");
                        dequantize_scaled_into_avx2_16(levels, n, p, scaling, bound, packed);
                        assert!(
                            packed
                                .iter()
                                .copied()
                                .map(i32::from)
                                .eq(expected.iter().copied())
                        );
                        if n == 4 {
                            dequantize_transform_skip_scaled_into_scalar_i32(
                                levels, n, skip, scaling, bound, expected,
                            );
                            dequantize_transform_skip_scaled_into_avx2(
                                levels, n, skip, scaling, bound, actual,
                            );
                            assert_eq!(actual, expected, "skip bd={bd} qp={qp} max={bound}");
                            dequantize_transform_skip_scaled_into_avx2_16(
                                levels, n, skip, scaling, bound, packed,
                            );
                            assert!(
                                packed
                                    .iter()
                                    .copied()
                                    .map(i32::from)
                                    .eq(expected.iter().copied())
                            );
                        }
                    }
                }
            }
        }
    }
}
