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

use core::arch::aarch64::*;

use crate::transform::{
    DequantParams, ScalingMatrix, TransformSkipParams, dequantize_scaled_into_scalar_i16,
    dequantize_scaled_into_scalar_i32, dequantize_transform_skip_scaled_into_scalar_i16,
    dequantize_transform_skip_scaled_into_scalar_i32, narrow_dequant_shifts,
};

#[inline]
fn supported_n(n: usize) -> bool {
    matches!(n, 4 | 8 | 16 | 32)
}

#[inline]
fn mul_i32_safe_from_max(max_abs_level: i32, params: DequantParams) -> bool {
    if params.factor <= 0 || params.factor > i32::MAX as i64 || params.add > i32::MAX as i64 {
        return false;
    }
    let limit = ((i32::MAX as i64 - params.add) / params.factor).max(0);
    params.clipped_max_abs(max_abs_level) <= limit
}

#[inline]
fn scaled_mul_i32_safe_from_max(max_abs_level: i32, params: DequantParams, max_coeff: i64) -> bool {
    let base_factor = params.factor / 16;
    if base_factor <= 0 || params.add > i32::MAX as i64 {
        return false;
    }
    let max_factor = base_factor * max_coeff;
    if max_factor <= 0 || max_factor > i32::MAX as i64 {
        return false;
    }
    let limit = ((i32::MAX as i64 - params.add) / max_factor).max(0);
    params.clipped_max_abs(max_abs_level) <= limit
}

#[inline]
fn neon_i64_factor_ok(params: DequantParams) -> bool {
    params.factor > 0 && params.factor <= i32::MAX as i64
}

#[inline]
fn neon_scaled_i64_factor_ok(params: DequantParams, max_coeff: i64) -> bool {
    let base_factor = params.factor / 16;
    base_factor > 0 && base_factor * max_coeff <= i32::MAX as i64
}

#[inline(always)]
fn scaling_factors4(base_factor: i64, scaling: ScalingMatrix<'_>, idx: usize) -> [i32; 4] {
    scaling
        .coeffs4(idx)
        .map(|coeff| (base_factor * i64::from(coeff)) as i32)
}

#[inline]
#[target_feature(enable = "neon")]
fn load_i32x4(src: &[i32; 4]) -> int32x4_t {
    unsafe { vld1q_s32(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_i32x4(dst: &mut [i32; 4], v: int32x4_t) {
    unsafe { vst1q_s32(dst.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_i16x8(dst: &mut [i16; 8], v: int16x8_t) {
    unsafe { vst1q_s16(dst.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn clip_i16_s32x4_with(v: int32x4_t, lo: int32x4_t, hi: int32x4_t) -> int32x4_t {
    vminq_s32(vmaxq_s32(v, lo), hi)
}

#[inline]
#[target_feature(enable = "neon")]
fn load_dequant_levels4(src: &[i32; 4], clip_lo: int32x4_t, clip_hi: int32x4_t) -> int32x4_t {
    // HEVC clips the coefficient level before inverse quantisation. This is
    // observable with scaling-list coefficients below the neutral value 16.
    clip_i16_s32x4_with(load_i32x4(src), clip_lo, clip_hi)
}

#[inline]
#[target_feature(enable = "neon")]
fn dequant4_neon_const(
    levels: &[i32; 4],
    factor: i32,
    add: int64x2_t,
    shift: int64x2_t,
    clip_lo: int32x4_t,
    clip_hi: int32x4_t,
) -> int32x4_t {
    let v = load_dequant_levels4(levels, clip_lo, clip_hi);

    let lo = vshlq_s64(vaddq_s64(vmull_n_s32(vget_low_s32(v), factor), add), shift);
    let hi = vshlq_s64(vaddq_s64(vmull_n_s32(vget_high_s32(v), factor), add), shift);
    clip_i16_s32x4_with(
        vcombine_s32(vqmovn_s64(lo), vqmovn_s64(hi)),
        clip_lo,
        clip_hi,
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn dequant4_scaled_neon_const(
    levels: &[i32; 4],
    factors: &[i32; 4],
    add: int64x2_t,
    shift: int64x2_t,
    clip_lo: int32x4_t,
    clip_hi: int32x4_t,
) -> int32x4_t {
    let v = load_dequant_levels4(levels, clip_lo, clip_hi);
    let f = load_i32x4(factors);

    let lo = vshlq_s64(
        vaddq_s64(vmull_s32(vget_low_s32(v), vget_low_s32(f)), add),
        shift,
    );
    let hi = vshlq_s64(
        vaddq_s64(vmull_s32(vget_high_s32(v), vget_high_s32(f)), add),
        shift,
    );
    clip_i16_s32x4_with(
        vcombine_s32(vqmovn_s64(lo), vqmovn_s64(hi)),
        clip_lo,
        clip_hi,
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn dequant4_neon_i32_const(
    levels: &[i32; 4],
    factor: int32x4_t,
    add: int32x4_t,
    shift: int32x4_t,
    clip_lo: int32x4_t,
    clip_hi: int32x4_t,
) -> int32x4_t {
    let v = load_dequant_levels4(levels, clip_lo, clip_hi);
    let v = vmulq_s32(v, factor);
    let v = vaddq_s32(v, add);
    clip_i16_s32x4_with(vshlq_s32(v, shift), clip_lo, clip_hi)
}

#[inline]
#[target_feature(enable = "neon")]
fn dequant4_scaled_neon_i32_const(
    levels: &[i32; 4],
    factors: &[i32; 4],
    add: int32x4_t,
    shift: int32x4_t,
    clip_lo: int32x4_t,
    clip_hi: int32x4_t,
) -> int32x4_t {
    let v = load_dequant_levels4(levels, clip_lo, clip_hi);
    let f = load_i32x4(factors);
    let v = vmulq_s32(v, f);
    let v = vaddq_s32(v, add);
    clip_i16_s32x4_with(vshlq_s32(v, shift), clip_lo, clip_hi)
}

#[target_feature(enable = "neon")]
fn dequantize_into_neon_impl(levels: &[i32], n: usize, params: DequantParams, out: &mut [i32]) {
    let count = n * n;
    let (levels, _) = levels[..count].as_chunks::<4>();
    let (out, _) = out[..count].as_chunks_mut::<4>();

    let factor = params.factor as i32;
    let add = vdupq_n_s64(params.add);
    let shift = vdupq_n_s64(-(params.shift as i64));
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);

    let (level_groups, level_tail) = levels.as_chunks::<4>();
    let (out_groups, out_tail) = out.as_chunks_mut::<4>();

    for (src, dst) in level_groups.iter().zip(out_groups.iter_mut()) {
        let v0 = dequant4_neon_const(&src[0], factor, add, shift, clip_lo, clip_hi);
        let v1 = dequant4_neon_const(&src[1], factor, add, shift, clip_lo, clip_hi);
        let v2 = dequant4_neon_const(&src[2], factor, add, shift, clip_lo, clip_hi);
        let v3 = dequant4_neon_const(&src[3], factor, add, shift, clip_lo, clip_hi);
        store_i32x4(&mut dst[0], v0);
        store_i32x4(&mut dst[1], v1);
        store_i32x4(&mut dst[2], v2);
        store_i32x4(&mut dst[3], v3);
    }

    for (src, dst) in level_tail.iter().zip(out_tail.iter_mut()) {
        store_i32x4(
            dst,
            dequant4_neon_const(src, factor, add, shift, clip_lo, clip_hi),
        );
    }
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_into_neon_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    out: &mut [i32],
) {
    debug_assert_eq!(n, 4);
    let (levels, _) = levels[..16].as_chunks::<4>();
    let (out, _) = out[..16].as_chunks_mut::<4>();

    let factor = params.dequant.factor as i32;
    let add = vdupq_n_s64(params.dequant.add);
    let shift = vdupq_n_s64(-(params.dequant.shift as i64));
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let d0 = dequant4_neon_const(&levels[0], factor, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_neon_const(&levels[1], factor, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_neon_const(&levels[2], factor, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_neon_const(&levels[3], factor, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    store_i32x4(&mut out[0], clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    store_i32x4(&mut out[1], clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    store_i32x4(&mut out[2], clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    store_i32x4(&mut out[3], clip_i16_s32x4_with(v3, clip_lo, clip_hi));
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_into_neon16_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    out: &mut [i16],
) {
    debug_assert_eq!(n, 4);
    let (levels, _) = levels[..16].as_chunks::<8>();
    let (out, _) = out[..16].as_chunks_mut::<8>();

    let factor = params.dequant.factor as i32;
    let add = vdupq_n_s64(params.dequant.add);
    let shift = vdupq_n_s64(-(params.dequant.shift as i64));
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let (src0, _) = levels[0].as_chunks::<4>();
    let (src1, _) = levels[1].as_chunks::<4>();
    let d0 = dequant4_neon_const(&src0[0], factor, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_neon_const(&src0[1], factor, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_neon_const(&src1[0], factor, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_neon_const(&src1[1], factor, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    let lo0 = vqmovn_s32(clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    let hi0 = vqmovn_s32(clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    let lo1 = vqmovn_s32(clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    let hi1 = vqmovn_s32(clip_i16_s32x4_with(v3, clip_lo, clip_hi));
    store_i16x8(&mut out[0], vcombine_s16(lo0, hi0));
    store_i16x8(&mut out[1], vcombine_s16(lo1, hi1));
}

#[target_feature(enable = "neon")]
fn dequantize_scaled_into_neon_impl(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [i32],
) {
    let count = n * n;
    let base_factor = params.factor / 16;
    let (levels, _) = levels[..count].as_chunks::<4>();
    let (out, _) = out[..count].as_chunks_mut::<4>();

    let add = vdupq_n_s64(params.add);
    let shift = vdupq_n_s64(-(params.shift as i64));
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);

    let (level_groups, level_tail) = levels.as_chunks::<4>();
    let (out_groups, out_tail) = out.as_chunks_mut::<4>();

    for (group_idx, (src, dst)) in level_groups.iter().zip(out_groups.iter_mut()).enumerate() {
        let idx = group_idx * 16;
        let f0 = scaling_factors4(base_factor, scaling, idx);
        let f1 = scaling_factors4(base_factor, scaling, idx + 4);
        let f2 = scaling_factors4(base_factor, scaling, idx + 8);
        let f3 = scaling_factors4(base_factor, scaling, idx + 12);
        let v0 = dequant4_scaled_neon_const(&src[0], &f0, add, shift, clip_lo, clip_hi);
        let v1 = dequant4_scaled_neon_const(&src[1], &f1, add, shift, clip_lo, clip_hi);
        let v2 = dequant4_scaled_neon_const(&src[2], &f2, add, shift, clip_lo, clip_hi);
        let v3 = dequant4_scaled_neon_const(&src[3], &f3, add, shift, clip_lo, clip_hi);
        store_i32x4(&mut dst[0], v0);
        store_i32x4(&mut dst[1], v1);
        store_i32x4(&mut dst[2], v2);
        store_i32x4(&mut dst[3], v3);
    }

    let tail_base = level_groups.len() * 16;
    for (block_idx, (src, dst)) in level_tail.iter().zip(out_tail.iter_mut()).enumerate() {
        let factors = scaling_factors4(base_factor, scaling, tail_base + block_idx * 4);
        store_i32x4(
            dst,
            dequant4_scaled_neon_const(src, &factors, add, shift, clip_lo, clip_hi),
        );
    }
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_scaled_into_neon_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [i32],
) {
    debug_assert_eq!(n, 4);
    let base_factor = params.dequant.factor / 16;
    let (levels, _) = levels[..16].as_chunks::<4>();
    let (out, _) = out[..16].as_chunks_mut::<4>();

    let add = vdupq_n_s64(params.dequant.add);
    let shift = vdupq_n_s64(-(params.dequant.shift as i64));
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let f0 = scaling_factors4(base_factor, scaling, 0);
    let f1 = scaling_factors4(base_factor, scaling, 4);
    let f2 = scaling_factors4(base_factor, scaling, 8);
    let f3 = scaling_factors4(base_factor, scaling, 12);
    let d0 = dequant4_scaled_neon_const(&levels[0], &f0, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_scaled_neon_const(&levels[1], &f1, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_scaled_neon_const(&levels[2], &f2, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_scaled_neon_const(&levels[3], &f3, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    store_i32x4(&mut out[0], clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    store_i32x4(&mut out[1], clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    store_i32x4(&mut out[2], clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    store_i32x4(&mut out[3], clip_i16_s32x4_with(v3, clip_lo, clip_hi));
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_scaled_into_neon16_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [i16],
) {
    debug_assert_eq!(n, 4);
    let base_factor = params.dequant.factor / 16;
    let (levels, _) = levels[..16].as_chunks::<8>();
    let (out, _) = out[..16].as_chunks_mut::<8>();

    let add = vdupq_n_s64(params.dequant.add);
    let shift = vdupq_n_s64(-(params.dequant.shift as i64));
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let (src0, _) = levels[0].as_chunks::<4>();
    let (src1, _) = levels[1].as_chunks::<4>();
    let f0 = scaling_factors4(base_factor, scaling, 0);
    let f1 = scaling_factors4(base_factor, scaling, 4);
    let f2 = scaling_factors4(base_factor, scaling, 8);
    let f3 = scaling_factors4(base_factor, scaling, 12);
    let d0 = dequant4_scaled_neon_const(&src0[0], &f0, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_scaled_neon_const(&src0[1], &f1, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_scaled_neon_const(&src1[0], &f2, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_scaled_neon_const(&src1[1], &f3, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    let lo0 = vqmovn_s32(clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    let hi0 = vqmovn_s32(clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    let lo1 = vqmovn_s32(clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    let hi1 = vqmovn_s32(clip_i16_s32x4_with(v3, clip_lo, clip_hi));
    store_i16x8(&mut out[0], vcombine_s16(lo0, hi0));
    store_i16x8(&mut out[1], vcombine_s16(lo1, hi1));
}

#[target_feature(enable = "neon")]
fn dequantize_into_neon_i32_impl(levels: &[i32], n: usize, params: DequantParams, out: &mut [i32]) {
    let count = n * n;
    let (levels, _) = levels[..count].as_chunks::<4>();
    let (out, _) = out[..count].as_chunks_mut::<4>();

    let factor = vdupq_n_s32(params.factor as i32);
    let add = vdupq_n_s32(params.add as i32);
    let shift = vdupq_n_s32(-params.shift);
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);

    let (level_groups, level_tail) = levels.as_chunks::<4>();
    let (out_groups, out_tail) = out.as_chunks_mut::<4>();

    for (src, dst) in level_groups.iter().zip(out_groups.iter_mut()) {
        let v0 = dequant4_neon_i32_const(&src[0], factor, add, shift, clip_lo, clip_hi);
        let v1 = dequant4_neon_i32_const(&src[1], factor, add, shift, clip_lo, clip_hi);
        let v2 = dequant4_neon_i32_const(&src[2], factor, add, shift, clip_lo, clip_hi);
        let v3 = dequant4_neon_i32_const(&src[3], factor, add, shift, clip_lo, clip_hi);
        store_i32x4(&mut dst[0], v0);
        store_i32x4(&mut dst[1], v1);
        store_i32x4(&mut dst[2], v2);
        store_i32x4(&mut dst[3], v3);
    }

    for (src, dst) in level_tail.iter().zip(out_tail.iter_mut()) {
        store_i32x4(
            dst,
            dequant4_neon_i32_const(src, factor, add, shift, clip_lo, clip_hi),
        );
    }
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_into_neon_i32_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    out: &mut [i32],
) {
    debug_assert_eq!(n, 4);
    let (levels, _) = levels[..16].as_chunks::<4>();
    let (out, _) = out[..16].as_chunks_mut::<4>();

    let factor = vdupq_n_s32(params.dequant.factor as i32);
    let add = vdupq_n_s32(params.dequant.add as i32);
    let shift = vdupq_n_s32(-params.dequant.shift);
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let d0 = dequant4_neon_i32_const(&levels[0], factor, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_neon_i32_const(&levels[1], factor, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_neon_i32_const(&levels[2], factor, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_neon_i32_const(&levels[3], factor, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    store_i32x4(&mut out[0], clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    store_i32x4(&mut out[1], clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    store_i32x4(&mut out[2], clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    store_i32x4(&mut out[3], clip_i16_s32x4_with(v3, clip_lo, clip_hi));
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_into_neon16_i32_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    out: &mut [i16],
) {
    debug_assert_eq!(n, 4);
    let (levels, _) = levels[..16].as_chunks::<8>();
    let (out, _) = out[..16].as_chunks_mut::<8>();

    let factor = vdupq_n_s32(params.dequant.factor as i32);
    let add = vdupq_n_s32(params.dequant.add as i32);
    let shift = vdupq_n_s32(-params.dequant.shift);
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let (src0, _) = levels[0].as_chunks::<4>();
    let (src1, _) = levels[1].as_chunks::<4>();
    let d0 = dequant4_neon_i32_const(&src0[0], factor, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_neon_i32_const(&src0[1], factor, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_neon_i32_const(&src1[0], factor, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_neon_i32_const(&src1[1], factor, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    let lo0 = vqmovn_s32(clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    let hi0 = vqmovn_s32(clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    let lo1 = vqmovn_s32(clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    let hi1 = vqmovn_s32(clip_i16_s32x4_with(v3, clip_lo, clip_hi));
    store_i16x8(&mut out[0], vcombine_s16(lo0, hi0));
    store_i16x8(&mut out[1], vcombine_s16(lo1, hi1));
}

#[target_feature(enable = "neon")]
fn dequantize_scaled_into_neon_i32_impl(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [i32],
) {
    let count = n * n;
    let base_factor = params.factor / 16;
    let (levels, _) = levels[..count].as_chunks::<4>();
    let (out, _) = out[..count].as_chunks_mut::<4>();

    let add = vdupq_n_s32(params.add as i32);
    let shift = vdupq_n_s32(-params.shift);
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);

    let (level_groups, level_tail) = levels.as_chunks::<4>();
    let (out_groups, out_tail) = out.as_chunks_mut::<4>();

    for (group_idx, (src, dst)) in level_groups.iter().zip(out_groups.iter_mut()).enumerate() {
        let idx = group_idx * 16;
        let f0 = scaling_factors4(base_factor, scaling, idx);
        let f1 = scaling_factors4(base_factor, scaling, idx + 4);
        let f2 = scaling_factors4(base_factor, scaling, idx + 8);
        let f3 = scaling_factors4(base_factor, scaling, idx + 12);
        let v0 = dequant4_scaled_neon_i32_const(&src[0], &f0, add, shift, clip_lo, clip_hi);
        let v1 = dequant4_scaled_neon_i32_const(&src[1], &f1, add, shift, clip_lo, clip_hi);
        let v2 = dequant4_scaled_neon_i32_const(&src[2], &f2, add, shift, clip_lo, clip_hi);
        let v3 = dequant4_scaled_neon_i32_const(&src[3], &f3, add, shift, clip_lo, clip_hi);
        store_i32x4(&mut dst[0], v0);
        store_i32x4(&mut dst[1], v1);
        store_i32x4(&mut dst[2], v2);
        store_i32x4(&mut dst[3], v3);
    }

    let tail_base = level_groups.len() * 16;
    for (block_idx, (src, dst)) in level_tail.iter().zip(out_tail.iter_mut()).enumerate() {
        let factors = scaling_factors4(base_factor, scaling, tail_base + block_idx * 4);
        store_i32x4(
            dst,
            dequant4_scaled_neon_i32_const(src, &factors, add, shift, clip_lo, clip_hi),
        );
    }
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_scaled_into_neon_i32_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [i32],
) {
    debug_assert_eq!(n, 4);
    let base_factor = params.dequant.factor / 16;
    let (levels, _) = levels[..16].as_chunks::<4>();
    let (out, _) = out[..16].as_chunks_mut::<4>();

    let add = vdupq_n_s32(params.dequant.add as i32);
    let shift = vdupq_n_s32(-params.dequant.shift);
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let f0 = scaling_factors4(base_factor, scaling, 0);
    let f1 = scaling_factors4(base_factor, scaling, 4);
    let f2 = scaling_factors4(base_factor, scaling, 8);
    let f3 = scaling_factors4(base_factor, scaling, 12);
    let d0 = dequant4_scaled_neon_i32_const(&levels[0], &f0, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_scaled_neon_i32_const(&levels[1], &f1, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_scaled_neon_i32_const(&levels[2], &f2, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_scaled_neon_i32_const(&levels[3], &f3, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    store_i32x4(&mut out[0], clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    store_i32x4(&mut out[1], clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    store_i32x4(&mut out[2], clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    store_i32x4(&mut out[3], clip_i16_s32x4_with(v3, clip_lo, clip_hi));
}

#[target_feature(enable = "neon")]
fn dequantize_transform_skip_scaled_into_neon16_i32_impl(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [i16],
) {
    debug_assert_eq!(n, 4);
    let base_factor = params.dequant.factor / 16;
    let (levels, _) = levels[..16].as_chunks::<8>();
    let (out, _) = out[..16].as_chunks_mut::<8>();

    let add = vdupq_n_s32(params.dequant.add as i32);
    let shift = vdupq_n_s32(-params.dequant.shift);
    let clip_lo = vdupq_n_s32(-32768);
    let clip_hi = vdupq_n_s32(32767);
    let tr_add = vdupq_n_s32(params.tr_add);
    let tr_shift = vdupq_n_s32(-params.tr_shift);

    let (src0, _) = levels[0].as_chunks::<4>();
    let (src1, _) = levels[1].as_chunks::<4>();
    let f0 = scaling_factors4(base_factor, scaling, 0);
    let f1 = scaling_factors4(base_factor, scaling, 4);
    let f2 = scaling_factors4(base_factor, scaling, 8);
    let f3 = scaling_factors4(base_factor, scaling, 12);
    let d0 = dequant4_scaled_neon_i32_const(&src0[0], &f0, add, shift, clip_lo, clip_hi);
    let d1 = dequant4_scaled_neon_i32_const(&src0[1], &f1, add, shift, clip_lo, clip_hi);
    let d2 = dequant4_scaled_neon_i32_const(&src1[0], &f2, add, shift, clip_lo, clip_hi);
    let d3 = dequant4_scaled_neon_i32_const(&src1[1], &f3, add, shift, clip_lo, clip_hi);

    let (v0, v1, v2, v3) = if params.tr_shift >= 0 {
        (
            vshlq_s32(vaddq_s32(d0, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d1, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d2, tr_add), tr_shift),
            vshlq_s32(vaddq_s32(d3, tr_add), tr_shift),
        )
    } else {
        (
            vshlq_s32(d0, tr_shift),
            vshlq_s32(d1, tr_shift),
            vshlq_s32(d2, tr_shift),
            vshlq_s32(d3, tr_shift),
        )
    };

    let lo0 = vqmovn_s32(clip_i16_s32x4_with(v0, clip_lo, clip_hi));
    let hi0 = vqmovn_s32(clip_i16_s32x4_with(v1, clip_lo, clip_hi));
    let lo1 = vqmovn_s32(clip_i16_s32x4_with(v2, clip_lo, clip_hi));
    let hi1 = vqmovn_s32(clip_i16_s32x4_with(v3, clip_lo, clip_hi));
    store_i16x8(&mut out[0], vcombine_s16(lo0, hi0));
    store_i16x8(&mut out[1], vcombine_s16(lo1, hi1));
}

pub(crate) fn dequantize_into_neon(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    max_abs_level: i32,
    out: &mut [i32],
) {
    if !supported_n(n) || !params.simd_i16_range() {
        crate::transform::dequantize_into_scalar_i32(levels, n, params, max_abs_level, out);
        return;
    }
    if mul_i32_safe_from_max(max_abs_level, params) {
        unsafe { dequantize_into_neon_i32_impl(levels, n, params, out) }
    } else if neon_i64_factor_ok(params) {
        unsafe { dequantize_into_neon_impl(levels, n, params, out) }
    } else {
        crate::transform::dequantize_into_scalar_i32(levels, n, params, max_abs_level, out);
    }
}

// Saturating the input implements the required clipping before the multiply.
// A saturating left shift is exact here because the result narrows to i16.
#[inline]
#[target_feature(enable = "neon")]
fn dequant8(levels: &[i32; 8], factor: int16x8_t, shift: int32x4_t) -> int16x8_t {
    let src = levels.as_chunks::<4>().0;
    let values = vcombine_s16(
        vqmovn_s32(load_i32x4(&src[0])),
        vqmovn_s32(load_i32x4(&src[1])),
    );
    let lo = vmull_s16(vget_low_s16(values), vget_low_s16(factor));
    let hi = vmull_high_s16(values, factor);
    vcombine_s16(
        vqmovn_s32(vqrshlq_s32(lo, shift)),
        vqmovn_s32(vqrshlq_s32(hi, shift)),
    )
}

/// Dequantize eight levels with one 16-bit multiply.
///
/// The caller guarantees that every level shifted left by `pre_shift` fits
/// i16, so plain narrowing and a plain shift are exact. `factor` holds the
/// multiplier aligned so that the rounding doubling multiply returns
/// `(level * multiplier + round) >> shift` with nothing left to clip.
#[inline]
#[target_feature(enable = "neon")]
fn dequant8_narrow(levels: &[i32; 8], factor: int16x8_t, pre_shift: int16x8_t) -> int16x8_t {
    let src = levels.as_chunks::<4>().0;
    let values = vcombine_s16(
        vmovn_s32(load_i32x4(&src[0])),
        vmovn_s32(load_i32x4(&src[1])),
    );
    vqrdmulhq_s16(vshlq_s16(values, pre_shift), factor)
}

/// Dequantize a block with a scaling list, one scaling-list row at a time.
///
/// `VECS` vectors of eight samples make one transform row, and `REPS`
/// transform rows share a scaling-list row: each entry of the 8×8 list covers
/// a 2×2 or 4×4 square in larger transforms, so the factors are built once
/// for all of them. A 4×4 block is a single unit of two vectors.
///
/// Factors are `entry * scale << up`. `dc_factor` replaces the first one in
/// blocks that have a DC override.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
fn dequant_scaled_rows<const VECS: usize, const REPS: usize>(
    src: &[[i32; 8]],
    dst: &mut [[i16; 8]],
    coeffs: &[u8; 64],
    scale: uint8x8_t,
    up: int16x8_t,
    dc_factor: i16,
    kernel: impl Fn(&[i32; 8], int16x8_t) -> int16x8_t,
) {
    // Units of `REPS` transform rows, each of `VECS` vectors.
    let src = src.as_chunks::<VECS>().0.as_chunks::<REPS>().0;
    let dst = dst.as_chunks_mut::<VECS>().0.as_chunks_mut::<REPS>().0;
    for (r, (src, dst)) in src.iter().zip(dst).enumerate() {
        // Thirty-two entries hold the widest row, split over two registers.
        let zero = vdupq_n_u8(0);
        let (lo, hi) = if VECS == 2 && REPS == 1 {
            (
                unsafe { vld1q_u8(coeffs.as_chunks::<16>().0[r].as_ptr()) },
                zero,
            )
        } else {
            let x = unsafe { vld1_u8(coeffs.as_chunks::<8>().0[r].as_ptr()) };
            let once = vcombine_u8(x, x);
            let twice = vzip1q_u8(once, once);
            match REPS {
                1 => (once, zero),
                2 => (twice, zero),
                _ => (vzip1q_u8(twice, twice), vzip2q_u8(twice, twice)),
            }
        };
        let halves = [
            vget_low_u8(lo),
            vget_high_u8(lo),
            vget_low_u8(hi),
            vget_high_u8(hi),
        ];
        let mut factors = [vdupq_n_s16(0); VECS];
        for (factor, half) in factors.iter_mut().zip(halves) {
            *factor = vreinterpretq_s16_u16(vshlq_u16(vmull_u8(half, scale), up));
        }
        for (rep, (src, dst)) in src.iter().zip(dst).enumerate() {
            let mut factors = factors;
            if REPS > 1 && r == 0 && rep == 0 {
                factors[0] = vsetq_lane_s16::<0>(dc_factor, factors[0]);
            }
            for ((a, b), factor) in src.iter().zip(dst).zip(factors) {
                store_i16x8(b, kernel(a, factor));
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
fn dequant_scaled(
    src: &[[i32; 8]],
    dst: &mut [[i16; 8]],
    n: usize,
    coeffs: &[u8; 64],
    scale: uint8x8_t,
    up: int16x8_t,
    dc_factor: i16,
    kernel: impl Fn(&[i32; 8], int16x8_t) -> int16x8_t,
) {
    match n {
        4 => dequant_scaled_rows::<2, 1>(src, dst, coeffs, scale, up, dc_factor, kernel),
        8 => dequant_scaled_rows::<1, 1>(src, dst, coeffs, scale, up, dc_factor, kernel),
        16 => dequant_scaled_rows::<2, 2>(src, dst, coeffs, scale, up, dc_factor, kernel),
        _ => dequant_scaled_rows::<4, 4>(src, dst, coeffs, scale, up, dc_factor, kernel),
    }
}

#[target_feature(enable = "neon")]
fn dequantize_into_neon16_impl(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: Option<ScalingMatrix<'_>>,
    max_abs_level: i32,
    out: &mut [i16],
) {
    // Move powers of two into the rounding shift. The largest odd part of
    // any HEVC base multiplier is 57. Even with a scaling coefficient of
    // 255 the factor fits i16, so a widening multiply gives the full product.
    let base = if scaling.is_some() {
        params.factor / 16
    } else {
        params.factor
    };
    debug_assert!(base > 0);
    debug_assert_eq!(params.add, 1 << (params.shift - 1));
    let powers_of_two = base.trailing_zeros();
    let odd = base >> powers_of_two;
    debug_assert!(odd <= 57);
    let right_shift = params.shift - powers_of_two as i32;
    let shift = vdupq_n_s32(-right_shift);
    let src = levels[..n * n].as_chunks::<8>().0;
    let dst = out[..n * n].as_chunks_mut::<8>().0;
    let Some(scaling) = scaling else {
        // Nearly every block takes the narrow path: a level too large for it
        // is close to the point where the output saturates.
        if let Some((pre, up)) = narrow_dequant_shifts(odd, right_shift, max_abs_level) {
            let f = vdupq_n_s16((odd << up) as i16);
            let pre = vdupq_n_s16(pre as i16);
            for (a, b) in src.iter().zip(dst) {
                store_i16x8(b, dequant8_narrow(a, f, pre));
            }
            return;
        }
        let f = vdupq_n_s16(odd as i16);
        for (a, b) in src.iter().zip(dst) {
            store_i16x8(b, dequant8(a, f, shift));
        }
        return;
    };
    let (coeffs, dc) = scaling.matrix_bytes();
    let scale = vdup_n_u8(odd as u8);
    let dc_factor = i64::from(dc) * odd;
    if let Some((pre, up)) =
        narrow_dequant_shifts(odd * scaling.max_coeff(), right_shift, max_abs_level)
    {
        let pre = vdupq_n_s16(pre as i16);
        dequant_scaled(
            src,
            dst,
            n,
            coeffs,
            scale,
            vdupq_n_s16(up as i16),
            (dc_factor << up) as i16,
            |levels, factor| dequant8_narrow(levels, factor, pre),
        );
        return;
    }
    dequant_scaled(
        src,
        dst,
        n,
        coeffs,
        scale,
        vdupq_n_s16(0),
        dc_factor as i16,
        |levels, factor| dequant8(levels, factor, shift),
    );
}

pub(crate) fn dequantize_into_neon16(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    max_abs_level: i32,
    out: &mut [i16],
) {
    if !supported_n(n) || !params.simd_i16_range() {
        crate::transform::dequantize_into_scalar_i16(levels, n, params, max_abs_level, out);
        return;
    }
    unsafe { dequantize_into_neon16_impl(levels, n, params, None, max_abs_level, out) }
}

pub(crate) fn dequantize_transform_skip_into_neon(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    max_abs_level: i32,
    out: &mut [i32],
) {
    if n != 4 || !params.dequant.simd_i16_range() {
        crate::transform::dequantize_transform_skip_into_scalar_i32(
            levels,
            n,
            params,
            max_abs_level,
            out,
        );
        return;
    }
    if mul_i32_safe_from_max(max_abs_level, params.dequant) {
        unsafe { dequantize_transform_skip_into_neon_i32_impl(levels, n, params, out) }
    } else if neon_i64_factor_ok(params.dequant) {
        unsafe { dequantize_transform_skip_into_neon_impl(levels, n, params, out) }
    } else {
        crate::transform::dequantize_transform_skip_into_scalar_i32(
            levels,
            n,
            params,
            max_abs_level,
            out,
        );
    }
}

pub(crate) fn dequantize_transform_skip_into_neon16(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    max_abs_level: i32,
    out: &mut [i16],
) {
    if n != 4 || !params.dequant.simd_i16_range() {
        crate::transform::dequantize_transform_skip_into_scalar_i16(
            levels,
            n,
            params,
            max_abs_level,
            out,
        );
        return;
    }
    if mul_i32_safe_from_max(max_abs_level, params.dequant) {
        unsafe { dequantize_transform_skip_into_neon16_i32_impl(levels, n, params, out) }
    } else if neon_i64_factor_ok(params.dequant) {
        unsafe { dequantize_transform_skip_into_neon16_impl(levels, n, params, out) }
    } else {
        crate::transform::dequantize_transform_skip_into_scalar_i16(
            levels,
            n,
            params,
            max_abs_level,
            out,
        );
    }
}

pub(crate) fn dequantize_scaled_into_neon(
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
    let max_coeff = scaling.max_coeff();
    if scaled_mul_i32_safe_from_max(max_abs_level, params, max_coeff) {
        unsafe { dequantize_scaled_into_neon_i32_impl(levels, n, params, scaling, out) }
    } else if neon_scaled_i64_factor_ok(params, max_coeff) {
        unsafe { dequantize_scaled_into_neon_impl(levels, n, params, scaling, out) }
    } else {
        dequantize_scaled_into_scalar_i32(levels, n, params, scaling, max_abs_level, out);
    }
}

pub(crate) fn dequantize_scaled_into_neon16(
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
    unsafe { dequantize_into_neon16_impl(levels, n, params, Some(scaling), max_abs_level, out) }
}

pub(crate) fn dequantize_transform_skip_scaled_into_neon(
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
    let max_coeff = scaling.max_coeff();
    if scaled_mul_i32_safe_from_max(max_abs_level, params.dequant, max_coeff) {
        unsafe {
            dequantize_transform_skip_scaled_into_neon_i32_impl(levels, n, params, scaling, out)
        }
    } else if neon_scaled_i64_factor_ok(params.dequant, max_coeff) {
        unsafe { dequantize_transform_skip_scaled_into_neon_impl(levels, n, params, scaling, out) }
    } else {
        dequantize_transform_skip_scaled_into_scalar_i32(
            levels,
            n,
            params,
            scaling,
            max_abs_level,
            out,
        );
    }
}

pub(crate) fn dequantize_transform_skip_scaled_into_neon16(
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
    let max_coeff = scaling.max_coeff();
    if scaled_mul_i32_safe_from_max(max_abs_level, params.dequant, max_coeff) {
        unsafe {
            dequantize_transform_skip_scaled_into_neon16_i32_impl(levels, n, params, scaling, out)
        }
    } else if neon_scaled_i64_factor_ok(params.dequant, max_coeff) {
        unsafe {
            dequantize_transform_skip_scaled_into_neon16_impl(levels, n, params, scaling, out)
        }
    } else {
        dequantize_transform_skip_scaled_into_scalar_i16(
            levels,
            n,
            params,
            scaling,
            max_abs_level,
            out,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::{dequant_params, dequantize_into_scalar_i16};

    #[test]
    fn dequant16_matches_scalar_for_bounded_levels() {
        crate::transform::check_dequant16_bounded(
            dequantize_into_neon16,
            dequantize_scaled_into_neon16,
        );
    }

    #[test]
    fn dequant16_matches_scalar_for_all_qps() {
        let levels: [i32; 1024] = std::array::from_fn(|i| {
            [
                1,
                -1,
                122,
                -777,
                32768,
                -32769,
                32767,
                -32768,
                0,
                2,
                -2,
                i32::MIN,
                i32::MAX,
                15,
                85,
                -3,
                -7,
            ][i % 17]
        });
        let coeffs = std::array::from_fn(|i| (i * 137) as u8);
        for n in [4, 8, 16, 32] {
            let scaling = ScalingMatrix::new(&coeffs, 255, n, false);
            for bd in 8..=12 {
                for qp in 0..=51 + 6 * (i32::from(bd) - 8) {
                    let params = dequant_params(n, qp, bd, false);
                    let mut expected = [0; 1024];
                    let mut actual = expected;
                    dequantize_scaled_into_scalar_i16(
                        &levels,
                        n,
                        params,
                        scaling,
                        i32::MAX,
                        &mut expected,
                    );
                    dequantize_scaled_into_neon16(
                        &levels,
                        n,
                        params,
                        scaling,
                        i32::MAX,
                        &mut actual,
                    );
                    assert_eq!(actual, expected, "scaled n={n} qp={qp} bd={bd}");
                    dequantize_into_scalar_i16(&levels, n, params, i32::MAX, &mut expected);
                    dequantize_into_neon16(&levels, n, params, i32::MAX, &mut actual);
                    assert_eq!(actual, expected, "plain n={n} qp={qp} bd={bd}");
                }
            }
        }
    }
}
