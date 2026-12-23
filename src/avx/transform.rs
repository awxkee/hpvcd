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

use crate::transform::DST4;

#[inline]
#[target_feature(enable = "avx2")]
fn load_s32x8(src: &[i32]) -> __m256i {
    debug_assert!(src.len() >= 8);
    unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_s32x4_as_x8(src: &[i32]) -> __m256i {
    debug_assert!(src.len() >= 4);
    unsafe {
        let lo = _mm_loadu_si128(src.as_ptr().cast::<__m128i>());
        _mm256_inserti128_si256::<0>(_mm256_setzero_si256(), lo)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_s32_block<const N: usize>(src: &[i32]) -> __m256i {
    if N == 4 {
        load_s32x4_as_x8(src)
    } else {
        load_s32x8(src)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_s32x8(dst: &mut [i32], v: __m256i) {
    debug_assert!(dst.len() >= 8);
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_s32x4_from_x8(dst: &mut [i32], v: __m256i) {
    debug_assert!(dst.len() >= 4);
    unsafe {
        _mm_storeu_si128(
            dst.as_mut_ptr().cast::<__m128i>(),
            _mm256_castsi256_si128(v),
        )
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose_4x4_s32(v: [__m128i; 4]) -> [__m128i; 4] {
    let t0 = _mm_unpacklo_epi32(v[0], v[1]);
    let t1 = _mm_unpackhi_epi32(v[0], v[1]);
    let t2 = _mm_unpacklo_epi32(v[2], v[3]);
    let t3 = _mm_unpackhi_epi32(v[2], v[3]);
    [
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose_8x8_s32(v: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(v[0], v[1]);
    let t1 = _mm256_unpackhi_epi32(v[0], v[1]);
    let t2 = _mm256_unpacklo_epi32(v[2], v[3]);
    let t3 = _mm256_unpackhi_epi32(v[2], v[3]);
    let t4 = _mm256_unpacklo_epi32(v[4], v[5]);
    let t5 = _mm256_unpackhi_epi32(v[4], v[5]);
    let t6 = _mm256_unpacklo_epi32(v[6], v[7]);
    let t7 = _mm256_unpackhi_epi32(v[6], v[7]);

    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);

    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn tr_store_4x4_s32(
    dst: &mut [i32],
    stride: usize,
    lane_base: usize,
    elem_base: usize,
    v: [__m256i; 4],
) {
    debug_assert!(dst.len() >= (lane_base + 4) * stride);
    debug_assert!(elem_base + 4 <= stride);
    let lo = [
        _mm256_castsi256_si128(v[0]),
        _mm256_castsi256_si128(v[1]),
        _mm256_castsi256_si128(v[2]),
        _mm256_castsi256_si128(v[3]),
    ];
    let t = transpose_4x4_s32(lo);
    store_s32x4_from_x8(
        &mut dst[lane_base * stride + elem_base..],
        _mm256_inserti128_si256::<0>(_mm256_setzero_si256(), t[0]),
    );
    store_s32x4_from_x8(
        &mut dst[(lane_base + 1) * stride + elem_base..],
        _mm256_inserti128_si256::<0>(_mm256_setzero_si256(), t[1]),
    );
    store_s32x4_from_x8(
        &mut dst[(lane_base + 2) * stride + elem_base..],
        _mm256_inserti128_si256::<0>(_mm256_setzero_si256(), t[2]),
    );
    store_s32x4_from_x8(
        &mut dst[(lane_base + 3) * stride + elem_base..],
        _mm256_inserti128_si256::<0>(_mm256_setzero_si256(), t[3]),
    );
}

#[inline]
#[target_feature(enable = "avx2")]
fn tr_store_8x8_s32(
    dst: &mut [i32],
    stride: usize,
    lane_base: usize,
    elem_base: usize,
    v: [__m256i; 8],
) {
    debug_assert!(dst.len() >= (lane_base + 8) * stride);
    debug_assert!(elem_base + 8 <= stride);
    let t = transpose_8x8_s32(v);
    store_s32x8(&mut dst[lane_base * stride + elem_base..], t[0]);
    store_s32x8(&mut dst[(lane_base + 1) * stride + elem_base..], t[1]);
    store_s32x8(&mut dst[(lane_base + 2) * stride + elem_base..], t[2]);
    store_s32x8(&mut dst[(lane_base + 3) * stride + elem_base..], t[3]);
    store_s32x8(&mut dst[(lane_base + 4) * stride + elem_base..], t[4]);
    store_s32x8(&mut dst[(lane_base + 5) * stride + elem_base..], t[5]);
    store_s32x8(&mut dst[(lane_base + 6) * stride + elem_base..], t[6]);
    store_s32x8(&mut dst[(lane_base + 7) * stride + elem_base..], t[7]);
}

#[inline]
#[target_feature(enable = "avx2")]
fn zero() -> __m256i {
    _mm256_setzero_si256()
}

#[inline]
#[target_feature(enable = "avx2")]
fn add(a: __m256i, b: __m256i) -> __m256i {
    _mm256_add_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub(a: __m256i, b: __m256i) -> __m256i {
    _mm256_sub_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn mul_const(v: __m256i, c: i32) -> __m256i {
    _mm256_mullo_epi32(v, _mm256_set1_epi32(c))
}

#[inline]
#[target_feature(enable = "avx2")]
fn madd_const(acc: __m256i, v: __m256i, c: i32) -> __m256i {
    add(acc, mul_const(v, c))
}

macro_rules! lin_s32x8 {
    ($v0:expr, $k0:expr $(, $v:expr, $k:expr)+ $(,)?) => {{
        let mut acc = mul_const($v0, $k0);
        $(
            acc = madd_const(acc, $v, $k);
        )+
        acc
    }};
}

#[inline]
#[target_feature(enable = "avx2")]
fn round_shift_s32x8(v: __m256i, add: i32, shift: i32) -> __m256i {
    let v = _mm256_add_epi32(v, _mm256_set1_epi32(add));
    _mm256_sra_epi32(v, _mm_cvtsi32_si128(shift))
}

#[inline]
#[target_feature(enable = "avx2")]
fn round_shift_clip_i16_s32x8(v: __m256i, add: i32, shift: i32) -> __m256i {
    let v = round_shift_s32x8(v, add, shift);
    _mm256_max_epi32(
        _mm256_min_epi32(v, _mm256_set1_epi32(32767)),
        _mm256_set1_epi32(-32768),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct_odd_16_s32x8(c: [__m256i; 16]) -> [__m256i; 8] {
    let c1 = c[1];
    let c3 = c[3];
    let c5 = c[5];
    let c7 = c[7];
    let c9 = c[9];
    let c11 = c[11];
    let c13 = c[13];
    let c15 = c[15];
    [
        lin_s32x8!(
            c1, 90, c3, 87, c5, 80, c7, 70, c9, 57, c11, 43, c13, 25, c15, 9
        ),
        lin_s32x8!(
            c1, 87, c3, 57, c5, 9, c7, -43, c9, -80, c11, -90, c13, -70, c15, -25
        ),
        lin_s32x8!(
            c1, 80, c3, 9, c5, -70, c7, -87, c9, -25, c11, 57, c13, 90, c15, 43
        ),
        lin_s32x8!(
            c1, 70, c3, -43, c5, -87, c7, 9, c9, 90, c11, 25, c13, -80, c15, -57
        ),
        lin_s32x8!(
            c1, 57, c3, -80, c5, -25, c7, 90, c9, -9, c11, -87, c13, 43, c15, 70
        ),
        lin_s32x8!(
            c1, 43, c3, -90, c5, 57, c7, 25, c9, -87, c11, 70, c13, 9, c15, -80
        ),
        lin_s32x8!(
            c1, 25, c3, -70, c5, 90, c7, -80, c9, 43, c11, 9, c13, -57, c15, 87
        ),
        lin_s32x8!(
            c1, 9, c3, -25, c5, 43, c7, -57, c9, 70, c11, -80, c13, 87, c15, -90
        ),
    ]
}
#[inline]
#[target_feature(enable = "avx2")]
fn idct_odd_32_s32x8(c: [__m256i; 32]) -> [__m256i; 16] {
    let c1 = c[1];
    let c3 = c[3];
    let c5 = c[5];
    let c7 = c[7];
    let c9 = c[9];
    let c11 = c[11];
    let c13 = c[13];
    let c15 = c[15];
    let c17 = c[17];
    let c19 = c[19];
    let c21 = c[21];
    let c23 = c[23];
    let c25 = c[25];
    let c27 = c[27];
    let c29 = c[29];
    let c31 = c[31];
    [
        lin_s32x8!(
            c1, 90, c3, 90, c5, 88, c7, 85, c9, 82, c11, 78, c13, 73, c15, 67, c17, 61, c19, 54,
            c21, 46, c23, 38, c25, 31, c27, 22, c29, 13, c31, 4
        ),
        lin_s32x8!(
            c1, 90, c3, 82, c5, 67, c7, 46, c9, 22, c11, -4, c13, -31, c15, -54, c17, -73, c19,
            -85, c21, -90, c23, -88, c25, -78, c27, -61, c29, -38, c31, -13
        ),
        lin_s32x8!(
            c1, 88, c3, 67, c5, 31, c7, -13, c9, -54, c11, -82, c13, -90, c15, -78, c17, -46, c19,
            -4, c21, 38, c23, 73, c25, 90, c27, 85, c29, 61, c31, 22
        ),
        lin_s32x8!(
            c1, 85, c3, 46, c5, -13, c7, -67, c9, -90, c11, -73, c13, -22, c15, 38, c17, 82, c19,
            88, c21, 54, c23, -4, c25, -61, c27, -90, c29, -78, c31, -31
        ),
        lin_s32x8!(
            c1, 82, c3, 22, c5, -54, c7, -90, c9, -61, c11, 13, c13, 78, c15, 85, c17, 31, c19,
            -46, c21, -90, c23, -67, c25, 4, c27, 73, c29, 88, c31, 38
        ),
        lin_s32x8!(
            c1, 78, c3, -4, c5, -82, c7, -73, c9, 13, c11, 85, c13, 67, c15, -22, c17, -88, c19,
            -61, c21, 31, c23, 90, c25, 54, c27, -38, c29, -90, c31, -46
        ),
        lin_s32x8!(
            c1, 73, c3, -31, c5, -90, c7, -22, c9, 78, c11, 67, c13, -38, c15, -90, c17, -13, c19,
            82, c21, 61, c23, -46, c25, -88, c27, -4, c29, 85, c31, 54
        ),
        lin_s32x8!(
            c1, 67, c3, -54, c5, -78, c7, 38, c9, 85, c11, -22, c13, -90, c15, 4, c17, 90, c19, 13,
            c21, -88, c23, -31, c25, 82, c27, 46, c29, -73, c31, -61
        ),
        lin_s32x8!(
            c1, 61, c3, -73, c5, -46, c7, 82, c9, 31, c11, -88, c13, -13, c15, 90, c17, -4, c19,
            -90, c21, 22, c23, 85, c25, -38, c27, -78, c29, 54, c31, 67
        ),
        lin_s32x8!(
            c1, 54, c3, -85, c5, -4, c7, 88, c9, -46, c11, -61, c13, 82, c15, 13, c17, -90, c19,
            38, c21, 67, c23, -78, c25, -22, c27, 90, c29, -31, c31, -73
        ),
        lin_s32x8!(
            c1, 46, c3, -90, c5, 38, c7, 54, c9, -90, c11, 31, c13, 61, c15, -88, c17, 22, c19, 67,
            c21, -85, c23, 13, c25, 73, c27, -82, c29, 4, c31, 78
        ),
        lin_s32x8!(
            c1, 38, c3, -88, c5, 73, c7, -4, c9, -67, c11, 90, c13, -46, c15, -31, c17, 85, c19,
            -78, c21, 13, c23, 61, c25, -90, c27, 54, c29, 22, c31, -82
        ),
        lin_s32x8!(
            c1, 31, c3, -78, c5, 90, c7, -61, c9, 4, c11, 54, c13, -88, c15, 82, c17, -38, c19,
            -22, c21, 73, c23, -90, c25, 67, c27, -13, c29, -46, c31, 85
        ),
        lin_s32x8!(
            c1, 22, c3, -61, c5, 85, c7, -90, c9, 73, c11, -38, c13, -4, c15, 46, c17, -78, c19,
            90, c21, -82, c23, 54, c25, -13, c27, -31, c29, 67, c31, -88
        ),
        lin_s32x8!(
            c1, 13, c3, -38, c5, 61, c7, -78, c9, 88, c11, -90, c13, 85, c15, -73, c17, 54, c19,
            -31, c21, 4, c23, 22, c25, -46, c27, 67, c29, -82, c31, 90
        ),
        lin_s32x8!(
            c1, 4, c3, -13, c5, 22, c7, -31, c9, 38, c11, -46, c13, 54, c15, -61, c17, 67, c19,
            -73, c21, 78, c23, -82, c25, 85, c27, -88, c29, 90, c31, -90
        ),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct_raw_4_s32x8(c: [__m256i; 4]) -> [__m256i; 4] {
    let e0 = mul_const(add(c[0], c[2]), 64);
    let e1 = mul_const(sub(c[0], c[2]), 64);
    let o0 = add(mul_const(c[1], 83), mul_const(c[3], 36));
    let o1 = sub(mul_const(c[1], 36), mul_const(c[3], 83));

    [add(e0, o0), add(e1, o1), sub(e1, o1), sub(e0, o0)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct_raw_8_s32x8(c: [__m256i; 8]) -> [__m256i; 8] {
    let ee = idct_raw_4_s32x8([c[0], c[2], c[4], c[6]]);

    let c1 = c[1];
    let c3 = c[3];
    let c5 = c[5];
    let c7 = c[7];
    let o0 = add(
        add(mul_const(c1, 89), mul_const(c3, 75)),
        add(mul_const(c5, 50), mul_const(c7, 18)),
    );
    let o1 = sub(
        sub(mul_const(c1, 75), mul_const(c3, 18)),
        add(mul_const(c5, 89), mul_const(c7, 50)),
    );
    let o2 = add(
        sub(mul_const(c1, 50), mul_const(c3, 89)),
        add(mul_const(c5, 18), mul_const(c7, 75)),
    );
    let o3 = sub(
        add(mul_const(c1, 18), mul_const(c5, 75)),
        add(mul_const(c3, 50), mul_const(c7, 89)),
    );
    let oo = [o0, o1, o2, o3];

    let mut out = [zero(); 8];
    for k in 0..4 {
        out[k] = add(ee[k], oo[k]);
        out[7 - k] = sub(ee[k], oo[k]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct_raw_16_s32x8(c: [__m256i; 16]) -> [__m256i; 16] {
    let ee = idct_raw_8_s32x8(std::array::from_fn(|j| c[2 * j]));
    let oo = idct_odd_16_s32x8(c);

    let mut out = [zero(); 16];
    for k in 0..8 {
        out[k] = add(ee[k], oo[k]);
        out[15 - k] = sub(ee[k], oo[k]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct_raw_32_s32x8(c: [__m256i; 32]) -> [__m256i; 32] {
    let ee = idct_raw_16_s32x8(std::array::from_fn(|j| c[2 * j]));
    let oo = idct_odd_32_s32x8(c);

    let mut out = [zero(); 32];
    for k in 0..16 {
        out[k] = add(ee[k], oo[k]);
        out[31 - k] = sub(ee[k], oo[k]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct_raw_s32x8<const N: usize>(c: [__m256i; N]) -> [__m256i; N] {
    debug_assert!(N == 4 || N == 8 || N == 16 || N == 32);

    match N {
        4 => {
            let src = [c[0], c[1], c[2], c[3]];
            let r = idct_raw_4_s32x8(src);
            std::array::from_fn(|i| r[i])
        }
        8 => {
            let src = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
            let r = idct_raw_8_s32x8(src);
            std::array::from_fn(|i| r[i])
        }
        16 => {
            let src = [
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12],
                c[13], c[14], c[15],
            ];
            let r = idct_raw_16_s32x8(src);
            std::array::from_fn(|i| r[i])
        }
        32 => {
            let src = [
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12],
                c[13], c[14], c[15], c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23], c[24],
                c[25], c[26], c[27], c[28], c[29], c[30], c[31],
            ];
            let r = idct_raw_32_s32x8(src);
            std::array::from_fn(|i| r[i])
        }
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2")]
fn inv_dct_n_into_avx2<const N: usize>(coeff: &[i32], bit_depth: u8, nx: usize, out: &mut [i32]) {
    match N {
        4 => inv_dct_n_into_avx2_scratch::<N>(coeff, bit_depth, nx, &mut [0; 16], out),
        8 => inv_dct_n_into_avx2_scratch::<N>(coeff, bit_depth, nx, &mut [0; 64], out),
        16 => inv_dct_n_into_avx2_scratch::<N>(coeff, bit_depth, nx, &mut [0; 256], out),
        _ => inv_dct_n_into_avx2_scratch::<N>(coeff, bit_depth, nx, &mut [0; 1024], out),
    }
}

/// `tmp` is the zeroed `N`×`N` intermediate block.
#[inline]
#[target_feature(enable = "avx2")]
fn inv_dct_n_into_avx2_scratch<const N: usize>(
    coeff: &[i32],
    bit_depth: u8,
    nx: usize,
    tmp: &mut [i32],
    out: &mut [i32],
) {
    debug_assert!(N == 4 || N == 8 || N == 16 || N == 32);
    debug_assert!(tmp.len() == N * N);
    debug_assert!(coeff.len() >= N * N);
    debug_assert!(out.len() >= N * N);

    let shift1 = 7i32;
    let add1 = 1i32 << (shift1 - 1);
    let shift2 = 20 - bit_depth as i32;
    let add2 = 1i32 << (shift2 - 1);

    if N == 4 {
        let ncol = 4;
        for c in (0..ncol).step_by(4) {
            let src: [__m256i; N] =
                std::array::from_fn(|k| load_s32_block::<N>(&coeff[k * N + c..]));
            let raw = idct_raw_s32x8::<N>(src);
            let v = std::array::from_fn(|j| round_shift_clip_i16_s32x8(raw[j], add1, shift1));
            tr_store_4x4_s32(tmp, N, c, 0, v);
        }
        for r in (0..N).step_by(4) {
            let src: [__m256i; N] = std::array::from_fn(|k| load_s32_block::<N>(&tmp[k * N + r..]));
            let raw = idct_raw_s32x8::<N>(src);
            let v = std::array::from_fn(|j| round_shift_s32x8(raw[j], add2, shift2));
            tr_store_4x4_s32(out, N, r, 0, v);
        }
        return;
    }

    // Columns >= nx are zero on input; skip them. The first stage writes a
    // transposed scratch in 8x8 tiles, so stage 2 uses contiguous loads and
    // stores whole rows without gather/scatter.
    let ncol = ((nx.min(N) + 7) & !7).max(8);
    for c in (0..ncol).step_by(8) {
        let src: [__m256i; N] = std::array::from_fn(|k| load_s32_block::<N>(&coeff[k * N + c..]));
        let raw = idct_raw_s32x8::<N>(src);
        for m in (0..N).step_by(8) {
            let v = std::array::from_fn(|j| round_shift_clip_i16_s32x8(raw[m + j], add1, shift1));
            tr_store_8x8_s32(tmp, N, c, m, v);
        }
    }

    for r in (0..N).step_by(8) {
        let src: [__m256i; N] = std::array::from_fn(|k| load_s32_block::<N>(&tmp[k * N + r..]));
        let raw = idct_raw_s32x8::<N>(src);
        for x in (0..N).step_by(8) {
            let v = std::array::from_fn(|j| round_shift_s32x8(raw[x + j], add2, shift2));
            tr_store_8x8_s32(out, N, r, x, v);
        }
    }
}

#[target_feature(enable = "avx2")]
fn inv_transform_dst4_into_avx2(coeff: &[i32], bit_depth: u8, out: &mut [i32]) {
    debug_assert!(coeff.len() >= 16);
    debug_assert!(out.len() >= 16);

    let shift1 = 7i32;
    let add1 = 1i32 << (shift1 - 1);
    let shift2 = 20 - bit_depth as i32;
    let add2 = 1i32 << (shift2 - 1);
    let mut tmp = [0i32; 16];

    let mut acc = [zero(); 4];
    for k in 0..4 {
        let ck = load_s32x4_as_x8(&coeff[k * 4..]);
        for (acc, &tm) in acc.iter_mut().zip(DST4[k].iter()) {
            *acc = madd_const(*acc, ck, tm);
        }
    }
    let v = std::array::from_fn(|m| round_shift_clip_i16_s32x8(acc[m], add1, shift1));
    tr_store_4x4_s32(&mut tmp, 4, 0, 0, v);

    let src: [__m256i; 4] = std::array::from_fn(|k| load_s32x4_as_x8(&tmp[k * 4..]));
    let mut v = [zero(); 4];
    for x in 0..4 {
        let mut acc = zero();
        for (rk, trow) in src.iter().copied().zip(DST4.iter()) {
            acc = madd_const(acc, rk, trow[x]);
        }
        v[x] = round_shift_s32x8(acc, add2, shift2);
    }
    tr_store_4x4_s32(out, 4, 0, 0, v);
}

pub(crate) fn inv_transform_into_avx2(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    nx: usize,
    out: &mut [i32],
) {
    unsafe {
        match n {
            4 => inv_dct_n_into_avx2::<4>(coeff, bit_depth, nx, out),
            8 => inv_dct_n_into_avx2::<8>(coeff, bit_depth, nx, out),
            16 => inv_dct_n_into_avx2::<16>(coeff, bit_depth, nx, out),
            32 => inv_dct_n_into_avx2::<32>(coeff, bit_depth, nx, out),
            _ => unreachable!("unsupported inverse transform size"),
        }
    }
}

pub(crate) fn inv_transform_dst_into_avx2(coeff: &[i32], bit_depth: u8, out: &mut [i32]) {
    unsafe { inv_transform_dst4_into_avx2(coeff, bit_depth, out) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ld_i16x8(src: &[i16]) -> __m256i {
    debug_assert!(src.len() >= 8);
    unsafe {
        let lo = _mm_loadl_epi64(src.as_ptr().cast::<__m128i>());
        let hi = _mm_loadl_epi64(src.as_ptr().add(4).cast::<__m128i>());
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn pr(a: __m256i, b: __m256i) -> __m256i {
    _mm256_unpacklo_epi16(a, b)
}

/// (k0,k1) i16 pair times interleaved lanes: one pmaddwd = two mul-adds.
#[inline]
#[target_feature(enable = "avx2")]
fn pmadd_lanes(p: __m256i, k0: i32, k1: i32) -> __m256i {
    _mm256_madd_epi16(p, _mm256_set1_epi32(((k1 & 0xffff) << 16) | (k0 & 0xffff)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn tr_store_8x8_i16(
    dst: &mut [i16],
    stride: usize,
    lane_base: usize,
    elem_base: usize,
    v: [__m256i; 8],
) {
    // Each input holds eight rounded outputs. Saturate before transposing,
    // so the two 128-bit halves transpose four independent rows apiece.
    let a = _mm256_packs_epi32(v[0], v[4]);
    let b = _mm256_packs_epi32(v[1], v[5]);
    let c = _mm256_packs_epi32(v[2], v[6]);
    let d = _mm256_packs_epi32(v[3], v[7]);
    let ab0 = _mm256_unpacklo_epi16(a, b);
    let ab1 = _mm256_unpackhi_epi16(a, b);
    let cd0 = _mm256_unpacklo_epi16(c, d);
    let cd1 = _mm256_unpackhi_epi16(c, d);
    let x0 = _mm256_unpacklo_epi32(ab0, cd0);
    let x1 = _mm256_unpackhi_epi32(ab0, cd0);
    let x2 = _mm256_unpacklo_epi32(ab1, cd1);
    let x3 = _mm256_unpackhi_epi32(ab1, cd1);
    let rows = [
        _mm256_unpacklo_epi64(x0, x2),
        _mm256_unpackhi_epi64(x0, x2),
        _mm256_unpacklo_epi64(x1, x3),
        _mm256_unpackhi_epi64(x1, x3),
    ];
    assert!(matches!(stride, 8 | 16 | 32) && elem_base <= stride - 8);
    let dst = &mut dst[lane_base * stride..][..8 * stride];
    for (i, row) in rows.into_iter().enumerate() {
        // SAFETY: Each half writes eight i16 values within one of the eight
        // destination rows. Neither the block nor its rows require alignment.
        unsafe {
            let p = dst.as_mut_ptr().add(i * stride + elem_base);
            _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(row));
            _mm_storeu_si128(p.add(4 * stride).cast(), _mm256_extracti128_si256::<1>(row));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn odd_pair<const ACTIVE: usize, const FIRST: usize>(c: &[__m256i; ACTIVE]) -> Option<__m256i> {
    if FIRST < ACTIVE {
        let second = if FIRST + 2 < ACTIVE {
            c[FIRST + 2]
        } else {
            zero()
        };
        Some(pr(c[FIRST], second))
    } else {
        None
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn pmadd(pair: Option<__m256i>, k0: i32, k1: i32) -> __m256i {
    if let Some(pair) = pair {
        pmadd_lanes(pair, k0, k1)
    } else {
        zero()
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn odd8_p<const ACTIVE: usize>(c: &[__m256i; ACTIVE]) -> [__m256i; 4] {
    let p0 = odd_pair::<ACTIVE, 1>(c);
    let p1 = odd_pair::<ACTIVE, 5>(c);
    [
        add(pmadd(p0, 89, 75), pmadd(p1, 50, 18)),
        add(pmadd(p0, 75, -18), pmadd(p1, -89, -50)),
        add(pmadd(p0, 50, -89), pmadd(p1, 18, 75)),
        add(pmadd(p0, 18, -50), pmadd(p1, 75, -89)),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn odd16_p<const ACTIVE: usize>(c: &[__m256i; ACTIVE]) -> [__m256i; 8] {
    let p0 = odd_pair::<ACTIVE, 1>(c);
    let p1 = odd_pair::<ACTIVE, 5>(c);
    let p2 = odd_pair::<ACTIVE, 9>(c);
    let p3 = odd_pair::<ACTIVE, 13>(c);
    [
        add(
            add(pmadd(p0, 90, 87), pmadd(p1, 80, 70)),
            add(pmadd(p2, 57, 43), pmadd(p3, 25, 9)),
        ),
        add(
            add(pmadd(p0, 87, 57), pmadd(p1, 9, -43)),
            add(pmadd(p2, -80, -90), pmadd(p3, -70, -25)),
        ),
        add(
            add(pmadd(p0, 80, 9), pmadd(p1, -70, -87)),
            add(pmadd(p2, -25, 57), pmadd(p3, 90, 43)),
        ),
        add(
            add(pmadd(p0, 70, -43), pmadd(p1, -87, 9)),
            add(pmadd(p2, 90, 25), pmadd(p3, -80, -57)),
        ),
        add(
            add(pmadd(p0, 57, -80), pmadd(p1, -25, 90)),
            add(pmadd(p2, -9, -87), pmadd(p3, 43, 70)),
        ),
        add(
            add(pmadd(p0, 43, -90), pmadd(p1, 57, 25)),
            add(pmadd(p2, -87, 70), pmadd(p3, 9, -80)),
        ),
        add(
            add(pmadd(p0, 25, -70), pmadd(p1, 90, -80)),
            add(pmadd(p2, 43, 9), pmadd(p3, -57, 87)),
        ),
        add(
            add(pmadd(p0, 9, -25), pmadd(p1, 43, -57)),
            add(pmadd(p2, 70, -80), pmadd(p3, 87, -90)),
        ),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn odd32_p<const ACTIVE: usize>(c: &[__m256i; ACTIVE]) -> [__m256i; 16] {
    let p0 = odd_pair::<ACTIVE, 1>(c);
    let p1 = odd_pair::<ACTIVE, 5>(c);
    let p2 = odd_pair::<ACTIVE, 9>(c);
    let p3 = odd_pair::<ACTIVE, 13>(c);
    let p4 = odd_pair::<ACTIVE, 17>(c);
    let p5 = odd_pair::<ACTIVE, 21>(c);
    let p6 = odd_pair::<ACTIVE, 25>(c);
    let p7 = odd_pair::<ACTIVE, 29>(c);
    [
        add(
            add(
                add(pmadd(p0, 90, 90), pmadd(p1, 88, 85)),
                add(pmadd(p2, 82, 78), pmadd(p3, 73, 67)),
            ),
            add(
                add(pmadd(p4, 61, 54), pmadd(p5, 46, 38)),
                add(pmadd(p6, 31, 22), pmadd(p7, 13, 4)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 90, 82), pmadd(p1, 67, 46)),
                add(pmadd(p2, 22, -4), pmadd(p3, -31, -54)),
            ),
            add(
                add(pmadd(p4, -73, -85), pmadd(p5, -90, -88)),
                add(pmadd(p6, -78, -61), pmadd(p7, -38, -13)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 88, 67), pmadd(p1, 31, -13)),
                add(pmadd(p2, -54, -82), pmadd(p3, -90, -78)),
            ),
            add(
                add(pmadd(p4, -46, -4), pmadd(p5, 38, 73)),
                add(pmadd(p6, 90, 85), pmadd(p7, 61, 22)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 85, 46), pmadd(p1, -13, -67)),
                add(pmadd(p2, -90, -73), pmadd(p3, -22, 38)),
            ),
            add(
                add(pmadd(p4, 82, 88), pmadd(p5, 54, -4)),
                add(pmadd(p6, -61, -90), pmadd(p7, -78, -31)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 82, 22), pmadd(p1, -54, -90)),
                add(pmadd(p2, -61, 13), pmadd(p3, 78, 85)),
            ),
            add(
                add(pmadd(p4, 31, -46), pmadd(p5, -90, -67)),
                add(pmadd(p6, 4, 73), pmadd(p7, 88, 38)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 78, -4), pmadd(p1, -82, -73)),
                add(pmadd(p2, 13, 85), pmadd(p3, 67, -22)),
            ),
            add(
                add(pmadd(p4, -88, -61), pmadd(p5, 31, 90)),
                add(pmadd(p6, 54, -38), pmadd(p7, -90, -46)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 73, -31), pmadd(p1, -90, -22)),
                add(pmadd(p2, 78, 67), pmadd(p3, -38, -90)),
            ),
            add(
                add(pmadd(p4, -13, 82), pmadd(p5, 61, -46)),
                add(pmadd(p6, -88, -4), pmadd(p7, 85, 54)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 67, -54), pmadd(p1, -78, 38)),
                add(pmadd(p2, 85, -22), pmadd(p3, -90, 4)),
            ),
            add(
                add(pmadd(p4, 90, 13), pmadd(p5, -88, -31)),
                add(pmadd(p6, 82, 46), pmadd(p7, -73, -61)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 61, -73), pmadd(p1, -46, 82)),
                add(pmadd(p2, 31, -88), pmadd(p3, -13, 90)),
            ),
            add(
                add(pmadd(p4, -4, -90), pmadd(p5, 22, 85)),
                add(pmadd(p6, -38, -78), pmadd(p7, 54, 67)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 54, -85), pmadd(p1, -4, 88)),
                add(pmadd(p2, -46, -61), pmadd(p3, 82, 13)),
            ),
            add(
                add(pmadd(p4, -90, 38), pmadd(p5, 67, -78)),
                add(pmadd(p6, -22, 90), pmadd(p7, -31, -73)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 46, -90), pmadd(p1, 38, 54)),
                add(pmadd(p2, -90, 31), pmadd(p3, 61, -88)),
            ),
            add(
                add(pmadd(p4, 22, 67), pmadd(p5, -85, 13)),
                add(pmadd(p6, 73, -82), pmadd(p7, 4, 78)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 38, -88), pmadd(p1, 73, -4)),
                add(pmadd(p2, -67, 90), pmadd(p3, -46, -31)),
            ),
            add(
                add(pmadd(p4, 85, -78), pmadd(p5, 13, 61)),
                add(pmadd(p6, -90, 54), pmadd(p7, 22, -82)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 31, -78), pmadd(p1, 90, -61)),
                add(pmadd(p2, 4, 54), pmadd(p3, -88, 82)),
            ),
            add(
                add(pmadd(p4, -38, -22), pmadd(p5, 73, -90)),
                add(pmadd(p6, 67, -13), pmadd(p7, -46, 85)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 22, -61), pmadd(p1, 85, -90)),
                add(pmadd(p2, 73, -38), pmadd(p3, -4, 46)),
            ),
            add(
                add(pmadd(p4, -78, 90), pmadd(p5, -82, 54)),
                add(pmadd(p6, -13, -31), pmadd(p7, 67, -88)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 13, -38), pmadd(p1, 61, -78)),
                add(pmadd(p2, 88, -90), pmadd(p3, 85, -73)),
            ),
            add(
                add(pmadd(p4, 54, -31), pmadd(p5, 4, 22)),
                add(pmadd(p6, -46, 67), pmadd(p7, -82, 90)),
            ),
        ),
        add(
            add(
                add(pmadd(p0, 4, -13), pmadd(p1, 22, -31)),
                add(pmadd(p2, 38, -46), pmadd(p3, 54, -61)),
            ),
            add(
                add(pmadd(p4, 67, -73), pmadd(p5, 78, -82)),
                add(pmadd(p6, 85, -88), pmadd(p7, 90, -90)),
            ),
        ),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct4_p(c: [__m256i; 4]) -> [__m256i; 4] {
    let pe = pr(c[0], c[2]);
    let po = pr(c[1], c[3]);
    let e0 = pmadd_lanes(pe, 64, 64);
    let e1 = pmadd_lanes(pe, 64, -64);
    let o0 = pmadd_lanes(po, 83, 36);
    let o1 = pmadd_lanes(po, 36, -83);
    [add(e0, o0), add(e1, o1), sub(e1, o1), sub(e0, o0)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct8_p<const ACTIVE: usize>(c: &[__m256i; ACTIVE]) -> [__m256i; 8] {
    let ee = if ACTIVE == 2 {
        [pmadd_lanes(pr(c[0], zero()), 64, 0); 4]
    } else if ACTIVE == 4 {
        idct4_p([c[0], c[2], zero(), zero()])
    } else {
        idct4_p([c[0], c[2], c[4], c[6]])
    };
    let oo = odd8_p(c);
    let mut out = [zero(); 8];
    for k in 0..4 {
        out[k] = add(ee[k], oo[k]);
        out[7 - k] = sub(ee[k], oo[k]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct16_p<const ACTIVE: usize>(c: &[__m256i; ACTIVE]) -> [__m256i; 16] {
    let ee = if ACTIVE == 2 {
        [pmadd_lanes(pr(c[0], zero()), 64, 0); 8]
    } else if ACTIVE == 4 {
        idct8_p(&[c[0], c[2]])
    } else if ACTIVE == 8 {
        idct8_p::<4>(&std::array::from_fn(|j| c[2 * j]))
    } else {
        idct8_p::<8>(&std::array::from_fn(|j| c[2 * j]))
    };
    let oo = odd16_p(c);
    let mut out = [zero(); 16];
    for k in 0..8 {
        out[k] = add(ee[k], oo[k]);
        out[15 - k] = sub(ee[k], oo[k]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct32_p<const ACTIVE: usize>(c: &[__m256i; ACTIVE]) -> [__m256i; 32] {
    let ee = match ACTIVE {
        4 => idct16_p::<2>(&std::array::from_fn(|j| c[2 * j])),
        8 => idct16_p::<4>(&std::array::from_fn(|j| c[2 * j])),
        16 => idct16_p::<8>(&std::array::from_fn(|j| c[2 * j])),
        _ => idct16_p::<16>(&std::array::from_fn(|j| c[2 * j])),
    };
    let oo = odd32_p(c);
    let mut out = [zero(); 32];
    for k in 0..16 {
        out[k] = add(ee[k], oo[k]);
        out[31 - k] = sub(ee[k], oo[k]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn idct_p<const N: usize>(c: &[__m256i; N]) -> [__m256i; N] {
    match N {
        8 => {
            let src = std::array::from_fn(|i| c[i]);
            let r = idct8_p::<8>(&src);
            std::array::from_fn(|i| r[i])
        }
        16 => {
            let src = std::array::from_fn(|i| c[i]);
            let r = idct16_p::<16>(&src);
            std::array::from_fn(|i| r[i])
        }
        32 => {
            let src = std::array::from_fn(|i| c[i]);
            let r = idct32_p::<32>(&src);
            std::array::from_fn(|i| r[i])
        }
        _ => unreachable!(),
    }
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn inv_dct32_pruned_second_pass<const ACTIVE: usize>(
    tmp: &[i16],
    add: i32,
    shift: i32,
    out: &mut [i16],
) {
    for r in (0..32).step_by(8) {
        let src = std::array::from_fn(|k| ld_i16x8(&tmp[k * 32 + r..]));
        let raw = idct32_p::<ACTIVE>(&src);
        for x in (0..32).step_by(8) {
            let v = std::array::from_fn(|j| round_shift_s32x8(raw[x + j], add, shift));
            tr_store_8x8_i16(out, 32, r, x, v);
        }
    }
}

#[target_feature(enable = "avx2")]
fn inv_dct_n_into_avx2_16<const N: usize>(
    coeff: &[i16],
    bit_depth: u8,
    nx: usize,
    coded_groups: u64,
    out: &mut [i16],
) {
    match N {
        8 => inv_dct_n_into_avx2_16_scratch::<N>(
            coeff,
            bit_depth,
            nx,
            coded_groups,
            &mut [0; 64],
            out,
        ),
        16 => inv_dct_n_into_avx2_16_scratch::<N>(
            coeff,
            bit_depth,
            nx,
            coded_groups,
            &mut [0; 256],
            out,
        ),
        32 => inv_dct_n_into_avx2_16_scratch::<N>(
            coeff,
            bit_depth,
            nx,
            coded_groups,
            &mut [0; 1024],
            out,
        ),
        _ => unreachable!("unsupported packed inverse transform size"),
    }
}

/// `tmp` is the zeroed `N`×`N` intermediate block.
#[inline]
#[target_feature(enable = "avx2")]
fn inv_dct_n_into_avx2_16_scratch<const N: usize>(
    coeff: &[i16],
    bit_depth: u8,
    nx: usize,
    coded_groups: u64,
    tmp: &mut [i16],
    out: &mut [i16],
) {
    debug_assert!(N == 8 || N == 16 || N == 32);
    debug_assert!(tmp.len() == N * N);
    let coeff = &coeff[..N * N];
    debug_assert!(out.len() >= N * N);

    let shift1 = 7i32;
    let add1 = 1i32 << (shift1 - 1);
    let shift2 = 20 - bit_depth as i32;
    let add2 = 1i32 << (shift2 - 1);

    // Columns >= nx are zero on input; skip them (tmp stays zero there).
    let ncol = ((nx.min(N) + 7) & !7).max(8);
    for c in (0..ncol).step_by(8) {
        let active_groups = if N == 32 && coded_groups != u64::MAX {
            // An eight-column strip contains two four-column groups.
            let rows = coded_groups & (0x0303_0303_0303_0303 << (c / 4));
            (u64::BITS - rows.leading_zeros()).div_ceil(8)
        } else {
            (N / 4) as u32
        };
        let raw = if N == 32 && active_groups <= 4 {
            let raw = match active_groups {
                0 => continue,
                1 => idct32_p::<4>(&std::array::from_fn(|k| ld_i16x8(&coeff[k * N + c..]))),
                2 => idct32_p::<8>(&std::array::from_fn(|k| ld_i16x8(&coeff[k * N + c..]))),
                _ => idct32_p::<16>(&std::array::from_fn(|k| ld_i16x8(&coeff[k * N + c..]))),
            };
            std::array::from_fn(|j| raw[j])
        } else {
            let src = std::array::from_fn(|k| ld_i16x8(&coeff[k * N + c..]));
            idct_p::<N>(&src)
        };
        for m in (0..N).step_by(8) {
            let v = std::array::from_fn(|j| round_shift_s32x8(raw[m + j], add1, shift1));
            tr_store_8x8_i16(tmp, N, c, m, v);
        }
    }

    if N == 32 && coded_groups != u64::MAX && nx <= 16 {
        // Even within the last SIMD strip, lanes past nx have zero input.
        match nx {
            ..=4 => inv_dct32_pruned_second_pass::<4>(tmp, add2, shift2, out),
            5..=8 => inv_dct32_pruned_second_pass::<8>(tmp, add2, shift2, out),
            _ => inv_dct32_pruned_second_pass::<16>(tmp, add2, shift2, out),
        }
        return;
    }

    for r in (0..N).step_by(8) {
        let src: [__m256i; N] = std::array::from_fn(|k| ld_i16x8(&tmp[k * N + r..]));
        let raw = idct_p::<N>(&src);
        for x in (0..N).step_by(8) {
            let v = std::array::from_fn(|j| round_shift_s32x8(raw[x + j], add2, shift2));
            tr_store_8x8_i16(out, N, r, x, v);
        }
    }
}

#[target_feature(enable = "avx2")]
fn inv_transform4_into_avx2_16<const DST: bool>(coeff: &[i16], bit_depth: u8, out: &mut [i16]) {
    const DCT4: [[i32; 4]; 4] = [
        [64, 64, 64, 64],
        [83, 36, -36, -83],
        [64, -64, -64, 64],
        [36, -83, 83, -36],
    ];
    let matrix = if DST { &DST4 } else { &DCT4 };
    let pair = |k: usize, x: usize| (matrix[k][x] & 0xffff) | (matrix[k + 1][x] << 16);

    let coeff = &coeff[..16];
    let out = &mut out[..16];
    // SAFETY: The input slice contains all sixteen i16 coefficients.
    let src = unsafe { _mm256_loadu_si256(coeff.as_ptr().cast()) };
    // Pair adjacent input rows at each column. Compute output rows 0 and 2
    // together, then 1 and 3, so lane-local saturation gives raster order.
    let mask = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
    let pairs = _mm256_shuffle_epi8(src, _mm256_broadcastsi128_si256(mask));
    let p01 = _mm256_permute2x128_si256::<0x00>(pairs, pairs);
    let p23 = _mm256_permute2x128_si256::<0x11>(pairs, pairs);
    let vertical = |y| {
        let weights = |k| {
            let a = pair(k, y);
            let b = pair(k, y + 2);
            _mm256_setr_epi32(a, a, a, a, b, b, b, b)
        };
        let sum = add(
            _mm256_madd_epi16(p01, weights(0)),
            _mm256_madd_epi16(p23, weights(2)),
        );
        round_shift_s32x8(sum, 64, 7)
    };
    let mid = _mm256_packs_epi32(vertical(0), vertical(1));

    // Each row now holds two adjacent pairs. Duplicate each pair to
    // calculate two adjacent columns at once, keeping all four rows live.
    let p01 = _mm256_shuffle_epi32::<0xa0>(mid);
    let p23 = _mm256_shuffle_epi32::<0xf5>(mid);
    let shift = 20 - i32::from(bit_depth);
    let horizontal = |x| {
        let weights = |k| {
            let a = pair(k, x);
            let b = pair(k, x + 1);
            _mm256_setr_epi32(a, b, a, b, a, b, a, b)
        };
        let sum = add(
            _mm256_madd_epi16(p01, weights(0)),
            _mm256_madd_epi16(p23, weights(2)),
        );
        round_shift_s32x8(sum, 1 << (shift - 1), shift)
    };
    let packed = _mm256_packs_epi32(horizontal(0), horizontal(2));
    let result = _mm256_shuffle_epi32::<0xd8>(packed);
    // SAFETY: The output slice contains the complete 4×4 block.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), result) }
}

pub(crate) fn inv_transform_into_avx2_16(
    coeff: &[i16],
    n: usize,
    bit_depth: u8,
    nx: usize,
    out: &mut [i16],
) {
    unsafe {
        match n {
            4 => inv_transform4_into_avx2_16::<false>(coeff, bit_depth, out),
            8 => inv_dct_n_into_avx2_16::<8>(coeff, bit_depth, nx, u64::MAX, out),
            16 => inv_dct_n_into_avx2_16::<16>(coeff, bit_depth, nx, u64::MAX, out),
            32 => inv_dct_n_into_avx2_16::<32>(coeff, bit_depth, nx, u64::MAX, out),
            _ => unreachable!("unsupported inverse transform size"),
        }
    }
}

/// Inverse DCT with one coded flag per 4×4 input group, in row-major order.
pub(crate) fn inv_transform_coded32_into_avx2_16(
    coeff: &[i16],
    bit_depth: u8,
    nx: usize,
    coded_groups: u64,
    out: &mut [i16],
) {
    let coeff = &coeff[..32 * 32];
    let out = &mut out[..32 * 32];
    // SAFETY: resolve_inv_transform_coded32_16 selects this backend only on
    // CPUs that support AVX2. Both slices hold a full 32×32 block.
    unsafe { inv_dct_n_into_avx2_16::<32>(coeff, bit_depth, nx, coded_groups, out) }
}

pub(crate) fn inv_transform_dst_into_avx2_16(coeff: &[i16], bit_depth: u8, out: &mut [i16]) {
    unsafe { inv_transform4_into_avx2_16::<true>(coeff, bit_depth, out) }
}

#[cfg(test)]
mod tests {
    use super::{inv_transform_dst_into_avx2_16, inv_transform_into_avx2_16};
    use crate::transform::{inv_transform_dst_into_scalar16, inv_transform_into_scalar16};

    #[test]
    fn packed_dct4_rounds_signed_dc() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut coeff = [0; 16];
        let mut out = [0; 16];
        for (dc, expected) in [(62, 0), (63, 1), (-65, 0), (-66, -1)] {
            coeff[0] = dc;
            inv_transform_into_avx2_16(&coeff, 4, 8, 1, &mut out);
            assert_eq!(out, [expected; 16], "DC = {dc}");
        }
    }

    #[test]
    fn packed_avx2_inverse_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut coeff = [0i16; 1025];
        let mut expected = [0i16; 1024];
        let mut actual = [12345i16; 1026];
        for n in [4, 8, 16, 32] {
            let count = n * n;
            let src = &mut coeff[1..=count];
            let reference = &mut expected[..count];
            for sample in 0..=count.min(64) {
                src.fill(0);
                let nx = if sample < count.min(64) {
                    let pos = sample * (count - 1) / (count.min(64) - 1);
                    src[pos] = if sample % 2 == 0 { i16::MIN } else { i16::MAX };
                    pos % n + 1
                } else {
                    for (i, v) in src.iter_mut().enumerate() {
                        *v = (i * 7919 + 19937) as i16;
                    }
                    n
                };
                let out = &mut actual[1..=count];
                inv_transform_into_scalar16(src, n, 8, nx, reference);
                inv_transform_into_avx2_16(src, n, 8, nx, out);
                assert_eq!(out, reference, "DCT {n}×{n} sample {sample}");
                if n == 4 {
                    inv_transform_dst_into_scalar16(src, 8, reference);
                    inv_transform_dst_into_avx2_16(src, 8, out);
                    assert_eq!(out, reference, "DST sample {sample}");
                }
                assert_eq!(actual[0], 12345);
                assert_eq!(actual[count + 1], 12345);
            }
        }
    }
}
