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

pub(crate) static DST4: [[i32; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

static DEQUANT_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];

/// Coefficient/residual storage element: `i16` for 8-bit depth, `i32` for 10/12-bit.
/// Butterfly accumulators are always i32; this only picks the in/out storage width.
pub(crate) trait Coeff: Copy + Default + Send + Sync + 'static {
    fn from_i32(v: i32) -> Self;
    fn to_i32(self) -> i32;
}
impl Coeff for i32 {
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v
    }
    #[inline(always)]
    fn to_i32(self) -> i32 {
        self
    }
}
impl Coeff for i16 {
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v as i16
    }
    #[inline(always)]
    fn to_i32(self) -> i32 {
        self as i32
    }
}

#[inline(always)]
fn idct_odd_8(c: [i32; 8]) -> [i32; 4] {
    [
        89 * c[1] + 75 * c[3] + 50 * c[5] + 18 * c[7],
        75 * c[1] + -18 * c[3] + -89 * c[5] + -50 * c[7],
        50 * c[1] + -89 * c[3] + 18 * c[5] + 75 * c[7],
        18 * c[1] + -50 * c[3] + 75 * c[5] + -89 * c[7],
    ]
}
#[inline(always)]
fn idct_odd_16(c: [i32; 16]) -> [i32; 8] {
    [
        90 * c[1]
            + 87 * c[3]
            + 80 * c[5]
            + 70 * c[7]
            + 57 * c[9]
            + 43 * c[11]
            + 25 * c[13]
            + 9 * c[15],
        87 * c[1]
            + 57 * c[3]
            + 9 * c[5]
            + -43 * c[7]
            + -80 * c[9]
            + -90 * c[11]
            + -70 * c[13]
            + -25 * c[15],
        80 * c[1]
            + 9 * c[3]
            + -70 * c[5]
            + -87 * c[7]
            + -25 * c[9]
            + 57 * c[11]
            + 90 * c[13]
            + 43 * c[15],
        70 * c[1]
            + -43 * c[3]
            + -87 * c[5]
            + 9 * c[7]
            + 90 * c[9]
            + 25 * c[11]
            + -80 * c[13]
            + -57 * c[15],
        57 * c[1]
            + -80 * c[3]
            + -25 * c[5]
            + 90 * c[7]
            + -9 * c[9]
            + -87 * c[11]
            + 43 * c[13]
            + 70 * c[15],
        43 * c[1]
            + -90 * c[3]
            + 57 * c[5]
            + 25 * c[7]
            + -87 * c[9]
            + 70 * c[11]
            + 9 * c[13]
            + -80 * c[15],
        25 * c[1]
            + -70 * c[3]
            + 90 * c[5]
            + -80 * c[7]
            + 43 * c[9]
            + 9 * c[11]
            + -57 * c[13]
            + 87 * c[15],
        9 * c[1]
            + -25 * c[3]
            + 43 * c[5]
            + -57 * c[7]
            + 70 * c[9]
            + -80 * c[11]
            + 87 * c[13]
            + -90 * c[15],
    ]
}
#[inline(always)]
fn idct_odd_32(c: [i32; 32]) -> [i32; 16] {
    [
        90 * c[1]
            + 90 * c[3]
            + 88 * c[5]
            + 85 * c[7]
            + 82 * c[9]
            + 78 * c[11]
            + 73 * c[13]
            + 67 * c[15]
            + 61 * c[17]
            + 54 * c[19]
            + 46 * c[21]
            + 38 * c[23]
            + 31 * c[25]
            + 22 * c[27]
            + 13 * c[29]
            + 4 * c[31],
        90 * c[1]
            + 82 * c[3]
            + 67 * c[5]
            + 46 * c[7]
            + 22 * c[9]
            + -4 * c[11]
            + -31 * c[13]
            + -54 * c[15]
            + -73 * c[17]
            + -85 * c[19]
            + -90 * c[21]
            + -88 * c[23]
            + -78 * c[25]
            + -61 * c[27]
            + -38 * c[29]
            + -13 * c[31],
        88 * c[1]
            + 67 * c[3]
            + 31 * c[5]
            + -13 * c[7]
            + -54 * c[9]
            + -82 * c[11]
            + -90 * c[13]
            + -78 * c[15]
            + -46 * c[17]
            + -4 * c[19]
            + 38 * c[21]
            + 73 * c[23]
            + 90 * c[25]
            + 85 * c[27]
            + 61 * c[29]
            + 22 * c[31],
        85 * c[1]
            + 46 * c[3]
            + -13 * c[5]
            + -67 * c[7]
            + -90 * c[9]
            + -73 * c[11]
            + -22 * c[13]
            + 38 * c[15]
            + 82 * c[17]
            + 88 * c[19]
            + 54 * c[21]
            + -4 * c[23]
            + -61 * c[25]
            + -90 * c[27]
            + -78 * c[29]
            + -31 * c[31],
        82 * c[1]
            + 22 * c[3]
            + -54 * c[5]
            + -90 * c[7]
            + -61 * c[9]
            + 13 * c[11]
            + 78 * c[13]
            + 85 * c[15]
            + 31 * c[17]
            + -46 * c[19]
            + -90 * c[21]
            + -67 * c[23]
            + 4 * c[25]
            + 73 * c[27]
            + 88 * c[29]
            + 38 * c[31],
        78 * c[1]
            + -4 * c[3]
            + -82 * c[5]
            + -73 * c[7]
            + 13 * c[9]
            + 85 * c[11]
            + 67 * c[13]
            + -22 * c[15]
            + -88 * c[17]
            + -61 * c[19]
            + 31 * c[21]
            + 90 * c[23]
            + 54 * c[25]
            + -38 * c[27]
            + -90 * c[29]
            + -46 * c[31],
        73 * c[1]
            + -31 * c[3]
            + -90 * c[5]
            + -22 * c[7]
            + 78 * c[9]
            + 67 * c[11]
            + -38 * c[13]
            + -90 * c[15]
            + -13 * c[17]
            + 82 * c[19]
            + 61 * c[21]
            + -46 * c[23]
            + -88 * c[25]
            + -4 * c[27]
            + 85 * c[29]
            + 54 * c[31],
        67 * c[1]
            + -54 * c[3]
            + -78 * c[5]
            + 38 * c[7]
            + 85 * c[9]
            + -22 * c[11]
            + -90 * c[13]
            + 4 * c[15]
            + 90 * c[17]
            + 13 * c[19]
            + -88 * c[21]
            + -31 * c[23]
            + 82 * c[25]
            + 46 * c[27]
            + -73 * c[29]
            + -61 * c[31],
        61 * c[1]
            + -73 * c[3]
            + -46 * c[5]
            + 82 * c[7]
            + 31 * c[9]
            + -88 * c[11]
            + -13 * c[13]
            + 90 * c[15]
            + -4 * c[17]
            + -90 * c[19]
            + 22 * c[21]
            + 85 * c[23]
            + -38 * c[25]
            + -78 * c[27]
            + 54 * c[29]
            + 67 * c[31],
        54 * c[1]
            + -85 * c[3]
            + -4 * c[5]
            + 88 * c[7]
            + -46 * c[9]
            + -61 * c[11]
            + 82 * c[13]
            + 13 * c[15]
            + -90 * c[17]
            + 38 * c[19]
            + 67 * c[21]
            + -78 * c[23]
            + -22 * c[25]
            + 90 * c[27]
            + -31 * c[29]
            + -73 * c[31],
        46 * c[1]
            + -90 * c[3]
            + 38 * c[5]
            + 54 * c[7]
            + -90 * c[9]
            + 31 * c[11]
            + 61 * c[13]
            + -88 * c[15]
            + 22 * c[17]
            + 67 * c[19]
            + -85 * c[21]
            + 13 * c[23]
            + 73 * c[25]
            + -82 * c[27]
            + 4 * c[29]
            + 78 * c[31],
        38 * c[1]
            + -88 * c[3]
            + 73 * c[5]
            + -4 * c[7]
            + -67 * c[9]
            + 90 * c[11]
            + -46 * c[13]
            + -31 * c[15]
            + 85 * c[17]
            + -78 * c[19]
            + 13 * c[21]
            + 61 * c[23]
            + -90 * c[25]
            + 54 * c[27]
            + 22 * c[29]
            + -82 * c[31],
        31 * c[1]
            + -78 * c[3]
            + 90 * c[5]
            + -61 * c[7]
            + 4 * c[9]
            + 54 * c[11]
            + -88 * c[13]
            + 82 * c[15]
            + -38 * c[17]
            + -22 * c[19]
            + 73 * c[21]
            + -90 * c[23]
            + 67 * c[25]
            + -13 * c[27]
            + -46 * c[29]
            + 85 * c[31],
        22 * c[1]
            + -61 * c[3]
            + 85 * c[5]
            + -90 * c[7]
            + 73 * c[9]
            + -38 * c[11]
            + -4 * c[13]
            + 46 * c[15]
            + -78 * c[17]
            + 90 * c[19]
            + -82 * c[21]
            + 54 * c[23]
            + -13 * c[25]
            + -31 * c[27]
            + 67 * c[29]
            + -88 * c[31],
        13 * c[1]
            + -38 * c[3]
            + 61 * c[5]
            + -78 * c[7]
            + 88 * c[9]
            + -90 * c[11]
            + 85 * c[13]
            + -73 * c[15]
            + 54 * c[17]
            + -31 * c[19]
            + 4 * c[21]
            + 22 * c[23]
            + -46 * c[25]
            + 67 * c[27]
            + -82 * c[29]
            + 90 * c[31],
        4 * c[1]
            + -13 * c[3]
            + 22 * c[5]
            + -31 * c[7]
            + 38 * c[9]
            + -46 * c[11]
            + 54 * c[13]
            + -61 * c[15]
            + 67 * c[17]
            + -73 * c[19]
            + 78 * c[21]
            + -82 * c[23]
            + 85 * c[25]
            + -88 * c[27]
            + 90 * c[29]
            + -90 * c[31],
    ]
}
#[inline(always)]
fn idct_raw_4(c: [i32; 4]) -> [i32; 4] {
    let e0 = 64 * (c[0] + c[2]);
    let e1 = 64 * (c[0] - c[2]);
    let o0 = 83 * c[1] + 36 * c[3];
    let o1 = 36 * c[1] - 83 * c[3];

    [e0 + o0, e1 + o1, e1 - o1, e0 - o0]
}

#[inline(always)]
fn idct_raw_8(c: [i32; 8]) -> [i32; 8] {
    let ee = idct_raw_4([c[0], c[2], c[4], c[6]]);
    let oo = idct_odd_8(c);
    let mut out = [0i32; 8];
    for (k, (&ee, &oo)) in ee.iter().zip(oo.iter()).enumerate() {
        out[k] = ee + oo;
        out[7 - k] = ee - oo;
    }
    out
}

#[inline(always)]
fn idct_raw_16(c: [i32; 16]) -> [i32; 16] {
    let ee = idct_raw_8(std::array::from_fn(|j| c[2 * j]));
    let oo = idct_odd_16(c);
    let mut out = [0i32; 16];
    for (k, (&ee, &oo)) in ee.iter().zip(oo.iter()).enumerate() {
        out[k] = ee + oo;
        out[15 - k] = ee - oo;
    }
    out
}

#[inline(always)]
fn idct_raw_32(c: [i32; 32]) -> [i32; 32] {
    let ee = idct_raw_16(std::array::from_fn(|j| c[2 * j]));
    let oo = idct_odd_32(c);
    let mut out = [0i32; 32];
    for (k, (&ee, &oo)) in ee.iter().zip(oo.iter()).enumerate() {
        out[k] = ee + oo;
        out[31 - k] = ee - oo;
    }
    out
}

#[inline(always)]
fn idct_raw<const N: usize>(c: [i32; N]) -> [i32; N] {
    debug_assert!(N == 4 || N == 8 || N == 16 || N == 32);

    match N {
        4 => {
            let src = [c[0], c[1], c[2], c[3]];
            let r = idct_raw_4(src);
            std::array::from_fn(|i| r[i])
        }
        8 => {
            let src = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
            let r = idct_raw_8(src);
            std::array::from_fn(|i| r[i])
        }
        16 => {
            let src = [
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12],
                c[13], c[14], c[15],
            ];
            let r = idct_raw_16(src);
            std::array::from_fn(|i| r[i])
        }
        32 => {
            let src = [
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12],
                c[13], c[14], c[15], c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23], c[24],
                c[25], c[26], c[27], c[28], c[29], c[30], c[31],
            ];
            let r = idct_raw_32(src);
            std::array::from_fn(|i| r[i])
        }
        _ => unreachable!(),
    }
}

/// 2-D partial-butterfly inverse DCT into `out[..N*N]`.
#[inline]
fn inv_dct_n_into<const N: usize, S: Coeff>(
    coeff: &[S],
    bit_depth: u8,
    max_log2_tr_dynamic_range: i32,
    nx: usize,
    out: &mut [S],
) {
    debug_assert!(N == 4 || N == 8 || N == 16 || N == 32);
    debug_assert!(coeff.len() >= N * N);
    debug_assert!(out.len() >= N * N);

    let shift1 = 7i32;
    let add1 = 1i32 << (shift1 - 1);
    let shift2 = max_log2_tr_dynamic_range + 5 - bit_depth as i32;
    let add2 = 1i32 << (shift2 - 1);
    let clip_min = -(1i32 << max_log2_tr_dynamic_range);
    let clip_max = (1i32 << max_log2_tr_dynamic_range) - 1;
    // Extended precision raises the normative transform range above i16, so
    // the scalar reference path keeps the complete stage-1 result in i32.
    let mut tmp = [[0i32; N]; N];

    // Columns >= nx are all-zero on input, so their stage-1 output stays zero in tmp.
    let nx = nx.min(N);
    for c in 0..nx {
        let col: [i32; N] = std::array::from_fn(|k| coeff[k * N + c].to_i32());
        let raw = idct_raw::<N>(col);
        for (row, raw) in tmp.iter_mut().zip(raw) {
            row[c] = ((raw + add1) >> shift1).clamp(clip_min, clip_max);
        }
    }

    let out_rows = out.as_chunks_mut::<N>().0;
    for (tmp_row, out_row) in tmp.iter().zip(out_rows.iter_mut()) {
        let raw = idct_raw::<N>(*tmp_row);
        for (dst, &raw) in out_row.iter_mut().zip(raw.iter()) {
            *dst = S::from_i32((raw + add2) >> shift2);
        }
    }
    clear_transform_tail(out_rows);
}

#[inline]
fn inv_transform_n_into<const N: usize, S: Coeff>(
    coeff: &[S],
    t: &[[i32; N]; N],
    bit_depth: u8,
    max_log2_tr_dynamic_range: i32,
    nx: usize,
    out: &mut [S],
) {
    let bd = bit_depth as i32;
    let shift1 = 7i32;
    let add1 = 1i32 << (shift1 - 1);
    let shift2 = max_log2_tr_dynamic_range + 5 - bd;
    let add2 = 1i32 << (shift2 - 1);
    let clip_min = -(1i32 << max_log2_tr_dynamic_range);
    let clip_max = (1i32 << max_log2_tr_dynamic_range) - 1;

    let mut tmp = [[0i32; N]; N];
    let mut acc = [0i32; N];

    let nx = nx.min(N);
    for c in 0..nx {
        acc[..N].fill(0);
        for k in 0..N {
            let ck = coeff[k * N + c].to_i32();
            if ck == 0 {
                continue; // sparse skip — most residual coeffs are zero
            }
            let trow = &t[k];
            for (acc, &tm) in acc[..N].iter_mut().zip(trow.iter()) {
                *acc += tm * ck;
            }
        }
        for (row, &acc) in tmp.iter_mut().zip(&acc) {
            row[c] = ((acc + add1) >> shift1).clamp(clip_min, clip_max);
        }
    }

    let out_rows = out.as_chunks_mut::<N>().0;
    for (rowv, out_row) in tmp.iter().zip(out_rows.iter_mut()) {
        acc[..N].fill(0);
        for (&rk, trow) in rowv.iter().zip(t.iter()) {
            if rk == 0 {
                continue;
            }
            for (acc, &tm) in acc[..N].iter_mut().zip(trow.iter()) {
                *acc += tm * rk;
            }
        }
        for (dst, &acc) in out_row.iter_mut().zip(acc[..N].iter()) {
            *dst = S::from_i32((acc + add2) >> shift2);
        }
    }
    clear_transform_tail(out_rows);
}

#[inline]
fn clear_transform_tail<const N: usize, S: Coeff>(rows: &mut [[S; N]]) {
    // Preserve the zero-filled complete rows of an oversized output slice.
    let end = rows.len().min(32 * 32 / N);
    if end > N {
        rows[N..end].fill([S::from_i32(0); N]);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DequantParams {
    pub factor: i64,
    pub add: i64,
    pub shift: i32,
    /// Normative inverse-quantisation input/output range for this component.
    pub clip_min: i64,
    pub clip_max: i64,
}

impl DequantParams {
    #[inline]
    pub(crate) fn simd_i16_range(self) -> bool {
        self.clip_min == -32768 && self.clip_max == 32767
    }

    #[cfg(any(
        all(feature = "neon", target_arch = "aarch64"),
        all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    #[inline]
    pub(crate) fn clipped_max_abs(self, max_abs_level: i32) -> i64 {
        let clip_abs = self.clip_min.saturating_neg().max(self.clip_max);
        i64::from(max_abs_level.max(0)).min(clip_abs)
    }
}

/// Shifts for a 16-bit dequantizing multiply, or `None` when a block needs a
/// wider one.
///
/// With `shift` the rounding right shift left after powers of two are removed
/// from the multiplier (negative for a left shift) and `max_factor` the
/// largest odd multiplier, the result is
/// `(level * factor + (1 << (shift - 1))) >> shift`. A rounding doubling
/// multiply of `level << pre` by `factor << up` computes exactly that when
/// `pre + up == 15 - shift`. The largest `up` that keeps the multiplier in i16
/// leaves the smallest `pre`, and the result magnitude then stays below
/// `max_abs_level << pre`, so the output needs no clipping either.
#[cfg(any(
    test,
    all(feature = "neon", target_arch = "aarch64"),
    all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")),
    all(feature = "avx", target_arch = "x86_64"),
))]
#[inline]
pub(crate) fn narrow_dequant_shifts(
    max_factor: i64,
    shift: i32,
    max_abs_level: i32,
) -> Option<(i32, i32)> {
    let bits = (i64::BITS - max_factor.leading_zeros()) as i32;
    if max_factor <= 0 || bits > 15 || shift > 15 {
        return None;
    }
    let pre = (bits - shift).max(0);
    if pre > 15 || max_abs_level < 0 || (i64::from(max_abs_level) << pre) > i64::from(i16::MAX) {
        return None;
    }
    Some((pre, 15 - shift - pre))
}

/// A block that one 16-bit multiply per sample dequantizes exactly: levels
/// shifted left by `pre`, times `entry * odd << up` with a rounding doubling
/// multiply, where `entry` is the scaling-list value (1 without a list).
#[cfg(any(
    all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")),
    all(feature = "avx", target_arch = "x86_64"),
))]
#[derive(Clone, Copy)]
pub(crate) struct NarrowDequant {
    pub odd: i64,
    pub pre: i32,
    pub up: i32,
}

#[cfg(any(
    all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")),
    all(feature = "avx", target_arch = "x86_64"),
))]
impl DequantParams {
    /// The 16-bit plan for a block whose levels stay within `max_abs_level`.
    /// `max_coeff` is the largest scaling-list entry, `None` without a list.
    #[inline]
    pub(crate) fn narrow(
        self,
        max_coeff: Option<i64>,
        max_abs_level: i32,
    ) -> Option<NarrowDequant> {
        // Without a list the neutral entry of 16 is folded into the factor.
        let base = if max_coeff.is_some() {
            self.factor / 16
        } else {
            self.factor
        };
        if !self.simd_i16_range()
            || base <= 0
            || self.shift < 1
            || self.add != 1 << (self.shift - 1)
        {
            return None;
        }
        // Powers of two move into the rounding shift.
        let powers_of_two = base.trailing_zeros();
        let odd = base >> powers_of_two;
        let (pre, up) = narrow_dequant_shifts(
            odd.checked_mul(max_coeff.unwrap_or(1))?,
            self.shift - powers_of_two as i32,
            max_abs_level,
        )?;
        Some(NarrowDequant { odd, pre, up })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TransformSkipParams {
    pub dequant: DequantParams,
    pub tr_add: i32,
    pub tr_shift: i32,
}

#[derive(Clone, Copy)]
pub(crate) struct ScalingMatrix<'a> {
    coeffs: &'a [u8; 64],
    dc: u8,
    log2_size: u32,
    flat_16: bool,
    max_coeff: i64,
}

impl<'a> ScalingMatrix<'a> {
    #[cfg(any(
        all(feature = "neon", target_arch = "aarch64"),
        all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")),
        all(feature = "avx", target_arch = "x86_64"),
    ))]
    #[inline]
    pub(crate) fn matrix_bytes(self) -> (&'a [u8; 64], u8) {
        (self.coeffs, self.dc)
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn new(coeffs: &'a [u8; 64], dc: u8, n: usize, flat_16: bool) -> Self {
        let log2_size = n.trailing_zeros();
        let used = if log2_size == 2 { 16 } else { 64 };
        let mut max_coeff = coeffs[..used].iter().copied().max().unwrap_or(0);
        if log2_size >= 4 {
            max_coeff = max_coeff.max(dc);
        }
        Self::new_with_max(coeffs, dc, n, flat_16, max_coeff)
    }

    #[inline]
    pub(crate) fn new_with_max(
        coeffs: &'a [u8; 64],
        dc: u8,
        n: usize,
        flat_16: bool,
        max_coeff: u8,
    ) -> Self {
        ScalingMatrix {
            coeffs,
            dc,
            log2_size: n.trailing_zeros(),
            flat_16,
            max_coeff: if flat_16 { 16 } else { i64::from(max_coeff) },
        }
    }

    #[inline]
    pub(crate) fn is_flat_16(self) -> bool {
        self.flat_16
    }

    #[inline]
    pub(crate) fn coeff(self, idx: usize) -> i64 {
        if self.log2_size == 2 {
            return self.coeffs[idx] as i64;
        }
        if idx == 0 && self.log2_size >= 4 {
            return self.dc as i64;
        }

        let n = 1usize << self.log2_size;
        let y = idx / n;
        let x = idx - y * n;
        let downshift = self.log2_size.saturating_sub(3) as usize;
        let sx = x >> downshift;
        let sy = y >> downshift;
        self.coeffs[sy * 8 + sx] as i64
    }

    /// Four coefficients starting at a four-sample-aligned transform position.
    #[cfg(any(
        test,
        all(feature = "neon", target_arch = "aarch64"),
        all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    #[inline]
    pub(crate) fn coeffs4(self, idx: usize) -> [u8; 4] {
        debug_assert_eq!(idx % 4, 0);
        match self.log2_size {
            2 | 3 => self.coeffs.as_chunks::<4>().0[idx / 4],
            4 => {
                let row = idx / (16 * 2);
                let col = (idx % 16) / 4;
                let [a, b] = self.coeffs.as_chunks::<2>().0[row * 4 + col];
                [if idx == 0 { self.dc } else { a }, a, b, b]
            }
            5 => {
                let row = idx / (32 * 4);
                let col = (idx % 32) / 4;
                let a = self.coeffs[row * 8 + col];
                [if idx == 0 { self.dc } else { a }, a, a, a]
            }
            _ => std::array::from_fn(|lane| self.coeff(idx + lane) as u8),
        }
    }

    /// Scale one aligned group of sixteen transform coefficients.
    #[cfg(any(
        test,
        all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    #[inline(always)]
    pub(crate) fn factors16(self, idx: usize, base_factor: i64) -> [[i32; 4]; 4] {
        debug_assert_eq!(idx % 16, 0);
        let scale = |coeff| (base_factor * i64::from(coeff)) as i32;
        match self.log2_size {
            2 | 3 => {
                let groups = self.coeffs.as_chunks::<16>().0;
                let coeffs = groups[idx / 16].as_chunks::<4>().0;
                std::array::from_fn(|group| coeffs[group].map(scale))
            }
            4 => {
                let [a, b, c, d, e, f, g, h] = self.coeffs.as_chunks::<8>().0[idx / 32].map(scale);
                let first = if idx == 0 { scale(self.dc) } else { a };
                [[first, a, b, b], [c, c, d, d], [e, e, f, f], [g, g, h, h]]
            }
            5 => {
                let group = (idx / 128) * 2 + (idx % 32) / 16;
                let [a, b, c, d] = self.coeffs.as_chunks::<4>().0[group].map(scale);
                let first = if idx == 0 { scale(self.dc) } else { a };
                [[first, a, a, a], [b; 4], [c; 4], [d; 4]]
            }
            _ => std::array::from_fn(|group| self.coeffs4(idx + group * 4).map(scale)),
        }
    }

    #[inline]
    pub(crate) fn max_coeff(self) -> i64 {
        self.max_coeff
    }
}

#[inline]
pub(crate) fn max_log2_transform_dynamic_range(bit_depth: u8, extended_precision: bool) -> i32 {
    if extended_precision {
        15.max(bit_depth as i32 + 6)
    } else {
        15
    }
}

#[inline]
pub(crate) fn dequant_params(
    n: usize,
    qp_prime: i32,
    bit_depth: u8,
    extended_precision: bool,
) -> DequantParams {
    let log2n = (n as u32).trailing_zeros() as i64;
    let bd = bit_depth as i64;
    let max_range = max_log2_transform_dynamic_range(bit_depth, extended_precision) as i64;
    // Equivalent to HM's rightShift with the neutral scaling-list value (16)
    // folded into `factor`: bitDepth + log2TrSize + 10 - MaxLog2TrDynamicRange.
    let bd_shift = bd + log2n + 10 - max_range;
    debug_assert!(bd_shift > 0);
    let max_qp_prime = 51 + 6 * (bit_depth as i32 - 8);
    let qp_scaled = qp_prime.clamp(0, max_qp_prime) as i64;
    let scale = DEQUANT_SCALE[(qp_scaled % 6) as usize];
    let per = 1i64 << (qp_scaled / 6);
    DequantParams {
        factor: scale * per * 16,
        add: 1i64 << (bd_shift - 1),
        shift: bd_shift as i32,
        clip_min: -(1i64 << max_range),
        clip_max: (1i64 << max_range) - 1,
    }
}

#[inline]
pub(crate) fn transform_skip_params(
    n: usize,
    qp_prime: i32,
    bit_depth: u8,
    extended_precision: bool,
) -> TransformSkipParams {
    let dequant = dequant_params(n, qp_prime, bit_depth, extended_precision);
    let log2n = (n as u32).trailing_zeros() as i32;
    let max_range = max_log2_transform_dynamic_range(bit_depth, extended_precision);
    let mut tr_shift = max_range - bit_depth as i32 - log2n;
    // RExt extended precision forbids the negative transform-skip shift used by
    // legacy very-high-bit-depth processing.
    if extended_precision {
        tr_shift = tr_shift.max(0);
    }
    let tr_add = if tr_shift > 0 {
        1i32 << (tr_shift - 1)
    } else {
        0
    };
    TransformSkipParams {
        dequant,
        tr_add,
        tr_shift,
    }
}

#[inline]
fn apply_transform_skip_shift(deq: i32, params: TransformSkipParams) -> i32 {
    if params.tr_shift >= 0 {
        (deq + params.tr_add) >> params.tr_shift
    } else {
        deq << (-params.tr_shift)
    }
}

pub(crate) fn dequantize_into_scalar<S: Coeff>(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    out: &mut [S],
) {
    for (o, &l) in out[..n * n].iter_mut().zip(levels.iter()) {
        // l*factor can exceed i32 at high QP, so the intermediate stays i64.
        let l = i64::from(l).clamp(params.clip_min, params.clip_max);
        let v = ((l * params.factor + params.add) >> params.shift)
            .clamp(params.clip_min, params.clip_max);
        *o = S::from_i32(v as i32);
    }
}

pub(crate) fn dequantize_transform_skip_into_scalar<S: Coeff>(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    out: &mut [S],
) {
    for (o, &l) in out[..n * n].iter_mut().zip(levels.iter()) {
        let l = i64::from(l).clamp(params.dequant.clip_min, params.dequant.clip_max);
        let deq = ((l * params.dequant.factor + params.dequant.add) >> params.dequant.shift)
            .clamp(params.dequant.clip_min, params.dequant.clip_max) as i32;
        let residual = apply_transform_skip_shift(deq, params);
        *o = S::from_i32(residual);
    }
}

pub(crate) fn dequantize_scaled_into_scalar<S: Coeff>(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [S],
) {
    let base_factor = params.factor / 16;
    for (idx, (o, &l)) in out[..n * n].iter_mut().zip(levels.iter()).enumerate() {
        let factor = base_factor * scaling.coeff(idx);
        let l = i64::from(l).clamp(params.clip_min, params.clip_max);
        let v = ((l * factor + params.add) >> params.shift).clamp(params.clip_min, params.clip_max);
        *o = S::from_i32(v as i32);
    }
}

pub(crate) fn dequantize_transform_skip_scaled_into_scalar<S: Coeff>(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    out: &mut [S],
) {
    let base_factor = params.dequant.factor / 16;
    for (idx, (o, &l)) in out[..n * n].iter_mut().zip(levels.iter()).enumerate() {
        let factor = base_factor * scaling.coeff(idx);
        let l = i64::from(l).clamp(params.dequant.clip_min, params.dequant.clip_max);
        let deq = ((l * factor + params.dequant.add) >> params.dequant.shift)
            .clamp(params.dequant.clip_min, params.dequant.clip_max) as i32;
        let residual = apply_transform_skip_shift(deq, params);
        *o = S::from_i32(residual);
    }
}

pub(crate) fn dequantize_into_scalar_i32(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    _max_abs_level: i32,
    out: &mut [i32],
) {
    dequantize_into_scalar(levels, n, params, out);
}

pub(crate) fn dequantize_into_scalar_i16(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    _max_abs_level: i32,
    out: &mut [i16],
) {
    dequantize_into_scalar(levels, n, params, out);
}

pub(crate) fn dequantize_transform_skip_into_scalar_i32(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    _max_abs_level: i32,
    out: &mut [i32],
) {
    dequantize_transform_skip_into_scalar(levels, n, params, out);
}

pub(crate) fn dequantize_transform_skip_into_scalar_i16(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    _max_abs_level: i32,
    out: &mut [i16],
) {
    dequantize_transform_skip_into_scalar(levels, n, params, out);
}

pub(crate) fn dequantize_scaled_into_scalar_i32(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: ScalingMatrix<'_>,
    _max_abs_level: i32,
    out: &mut [i32],
) {
    dequantize_scaled_into_scalar(levels, n, params, scaling, out);
}

pub(crate) fn dequantize_scaled_into_scalar_i16(
    levels: &[i32],
    n: usize,
    params: DequantParams,
    scaling: ScalingMatrix<'_>,
    _max_abs_level: i32,
    out: &mut [i16],
) {
    dequantize_scaled_into_scalar(levels, n, params, scaling, out);
}

pub(crate) fn dequantize_transform_skip_scaled_into_scalar_i32(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    _max_abs_level: i32,
    out: &mut [i32],
) {
    dequantize_transform_skip_scaled_into_scalar(levels, n, params, scaling, out);
}

pub(crate) fn dequantize_transform_skip_scaled_into_scalar_i16(
    levels: &[i32],
    n: usize,
    params: TransformSkipParams,
    scaling: ScalingMatrix<'_>,
    _max_abs_level: i32,
    out: &mut [i16],
) {
    dequantize_transform_skip_scaled_into_scalar(levels, n, params, scaling, out);
}

// `n` = transform width/height. Output is clipped to the HEVC residual dynamic
// range used by the rest of this decoder.
pub(crate) type DequantFn = fn(&[i32], usize, DequantParams, i32, &mut [i32]);
pub(crate) type DequantFn16 = fn(&[i32], usize, DequantParams, i32, &mut [i16]);
pub(crate) type DequantSkipFn = fn(&[i32], usize, TransformSkipParams, i32, &mut [i32]);
pub(crate) type DequantSkipFn16 = fn(&[i32], usize, TransformSkipParams, i32, &mut [i16]);
pub(crate) type DequantScaledFn =
    for<'a> fn(&[i32], usize, DequantParams, ScalingMatrix<'a>, i32, &mut [i32]);
pub(crate) type DequantScaledFn16 =
    for<'a> fn(&[i32], usize, DequantParams, ScalingMatrix<'a>, i32, &mut [i16]);
pub(crate) type DequantSkipScaledFn =
    for<'a> fn(&[i32], usize, TransformSkipParams, ScalingMatrix<'a>, i32, &mut [i32]);
pub(crate) type DequantSkipScaledFn16 =
    for<'a> fn(&[i32], usize, TransformSkipParams, ScalingMatrix<'a>, i32, &mut [i16]);

static DEQUANT: std::sync::OnceLock<DequantFn> = std::sync::OnceLock::new();
static DEQUANT16: std::sync::OnceLock<DequantFn16> = std::sync::OnceLock::new();
static DEQUANT_SKIP: std::sync::OnceLock<DequantSkipFn> = std::sync::OnceLock::new();
static DEQUANT_SKIP16: std::sync::OnceLock<DequantSkipFn16> = std::sync::OnceLock::new();
static DEQUANT_SCALED: std::sync::OnceLock<DequantScaledFn> = std::sync::OnceLock::new();
static DEQUANT_SCALED16: std::sync::OnceLock<DequantScaledFn16> = std::sync::OnceLock::new();
static DEQUANT_SKIP_SCALED: std::sync::OnceLock<DequantSkipScaledFn> = std::sync::OnceLock::new();
static DEQUANT_SKIP_SCALED16: std::sync::OnceLock<DequantSkipScaledFn16> =
    std::sync::OnceLock::new();

#[inline]
pub(crate) fn resolve_dequant() -> DequantFn {
    *DEQUANT.get_or_init(|| {
        let mut _f: DequantFn = dequantize_into_scalar_i32;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_into_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_into_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_into_avx2;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_dequant16() -> DequantFn16 {
    *DEQUANT16.get_or_init(|| {
        let mut _f: DequantFn16 = dequantize_into_scalar_i16;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_into_neon16;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_into_sse41_16;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_into_avx2_16;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_dequant_skip() -> DequantSkipFn {
    *DEQUANT_SKIP.get_or_init(|| {
        let mut _f: DequantSkipFn = dequantize_transform_skip_into_scalar_i32;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_transform_skip_into_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_transform_skip_into_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_transform_skip_into_avx2;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_dequant_skip16() -> DequantSkipFn16 {
    *DEQUANT_SKIP16.get_or_init(|| {
        let mut _f: DequantSkipFn16 = dequantize_transform_skip_into_scalar_i16;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_transform_skip_into_neon16;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_transform_skip_into_sse41_16;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_transform_skip_into_avx2_16;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_dequant_scaled() -> DequantScaledFn {
    *DEQUANT_SCALED.get_or_init(|| {
        let mut _f: DequantScaledFn = dequantize_scaled_into_scalar_i32;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_scaled_into_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_scaled_into_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_scaled_into_avx2;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_dequant_scaled16() -> DequantScaledFn16 {
    *DEQUANT_SCALED16.get_or_init(|| {
        let mut _f: DequantScaledFn16 = dequantize_scaled_into_scalar_i16;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_scaled_into_neon16;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_scaled_into_sse41_16;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_scaled_into_avx2_16;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_dequant_skip_scaled() -> DequantSkipScaledFn {
    *DEQUANT_SKIP_SCALED.get_or_init(|| {
        let mut _f: DequantSkipScaledFn = dequantize_transform_skip_scaled_into_scalar_i32;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_transform_skip_scaled_into_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_transform_skip_scaled_into_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_transform_skip_scaled_into_avx2;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_dequant_skip_scaled16() -> DequantSkipScaledFn16 {
    *DEQUANT_SKIP_SCALED16.get_or_init(|| {
        let mut _f: DequantSkipScaledFn16 = dequantize_transform_skip_scaled_into_scalar_i16;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::dequantize_transform_skip_scaled_into_neon16;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::dequantize_transform_skip_scaled_into_sse41_16;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::dequantize_transform_skip_scaled_into_avx2_16;
            }
        }

        _f
    })
}
// `nx` = number of nonzero input columns (last_x + 1); stage 1 skips the rest.
pub(crate) type InvTransformFn = fn(&[i32], usize, u8, usize, &mut [i32]);
pub(crate) type InvTransform4Fn = fn(&[i32], u8, &mut [i32]);
pub(crate) type InvTransformFn16 = fn(&[i16], usize, u8, usize, &mut [i16]);
pub(crate) type InvTransform4Fn16 = fn(&[i16], u8, &mut [i16]);
pub(crate) type InvTransformCoded32Fn16 = fn(&[i16], u8, usize, u64, &mut [i16]);

static INV_TRANSFORM: std::sync::OnceLock<InvTransformFn> = std::sync::OnceLock::new();
static INV_TRANSFORM_DST4: std::sync::OnceLock<InvTransform4Fn> = std::sync::OnceLock::new();
static INV_TRANSFORM16: std::sync::OnceLock<InvTransformFn16> = std::sync::OnceLock::new();
static INV_TRANSFORM_DST4_16: std::sync::OnceLock<InvTransform4Fn16> = std::sync::OnceLock::new();
static INV_TRANSFORM_CODED32_16: std::sync::OnceLock<Option<InvTransformCoded32Fn16>> =
    std::sync::OnceLock::new();

#[inline]
pub(crate) fn resolve_inv_transform() -> InvTransformFn {
    *INV_TRANSFORM.get_or_init(|| {
        let mut _f: InvTransformFn = inv_transform_into_scalar;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::inv_transform_into_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::inv_transform_into_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::inv_transform_into_avx2;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_inv_transform_dst4() -> InvTransform4Fn {
    *INV_TRANSFORM_DST4.get_or_init(|| {
        let mut _f: InvTransform4Fn = inv_transform_dst_into_scalar;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::inv_transform_dst_into_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::inv_transform_dst_into_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::inv_transform_dst_into_avx2;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_inv_transform16() -> InvTransformFn16 {
    *INV_TRANSFORM16.get_or_init(|| {
        let mut _f: InvTransformFn16 = inv_transform_into_scalar16;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::inv_transform_into_neon16;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::inv_transform_into_sse41_16;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::inv_transform_into_avx2_16;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_inv_transform_coded32_16() -> Option<InvTransformCoded32Fn16> {
    *INV_TRANSFORM_CODED32_16.get_or_init(|| {
        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            Some(crate::neon::inv_transform_coded32_into_neon16)
        }

        #[cfg(not(all(feature = "neon", target_arch = "aarch64")))]
        {
            #[cfg(all(feature = "avx", target_arch = "x86_64"))]
            if std::is_x86_feature_detected!("avx2") {
                return Some(crate::avx::inv_transform_coded32_into_avx2_16);
            }

            #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
            if std::is_x86_feature_detected!("sse4.1") {
                return Some(crate::sse::inv_transform_coded32_into_sse41_16);
            }

            None
        }
    })
}

#[inline]
pub(crate) fn resolve_inv_transform_dst4_16() -> InvTransform4Fn16 {
    *INV_TRANSFORM_DST4_16.get_or_init(|| {
        let mut _f: InvTransform4Fn16 = inv_transform_dst_into_scalar16;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::inv_transform_dst_into_neon16;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::inv_transform_dst_into_sse41_16;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::inv_transform_dst_into_avx2_16;
            }
        }

        _f
    })
}

/// Scalar inverse DCT into `out[..n*n]` — no heap allocation.
pub(crate) fn inv_transform_into_scalar(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    nx: usize,
    out: &mut [i32],
) {
    match n {
        4 => inv_dct_n_into::<4, i32>(coeff, bit_depth, 15, nx, out),
        8 => inv_dct_n_into::<8, i32>(coeff, bit_depth, 15, nx, out),
        16 => inv_dct_n_into::<16, i32>(coeff, bit_depth, 15, nx, out),
        32 => inv_dct_n_into::<32, i32>(coeff, bit_depth, 15, nx, out),
        _ => panic!("unsupported transform size {n}"),
    }
}

/// Scalar inverse DCT using the RExt component transform dynamic range.
pub(crate) fn inv_transform_into_scalar_extended(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    nx: usize,
    out: &mut [i32],
) {
    let max_range = max_log2_transform_dynamic_range(bit_depth, true);
    match n {
        4 => inv_dct_n_into::<4, i32>(coeff, bit_depth, max_range, nx, out),
        8 => inv_dct_n_into::<8, i32>(coeff, bit_depth, max_range, nx, out),
        16 => inv_dct_n_into::<16, i32>(coeff, bit_depth, max_range, nx, out),
        32 => inv_dct_n_into::<32, i32>(coeff, bit_depth, max_range, nx, out),
        _ => panic!("unsupported transform size {n}"),
    }
}

/// Scalar inverse 4×4 DST/ADST-like intra transform into `out[..16]`.
pub(crate) fn inv_transform_dst_into_scalar(coeff: &[i32], bit_depth: u8, out: &mut [i32]) {
    inv_transform_n_into::<4, i32>(coeff, &DST4, bit_depth, 15, 4, out);
}

/// Scalar inverse 4×4 DST using the RExt component transform dynamic range.
pub(crate) fn inv_transform_dst_into_scalar_extended(
    coeff: &[i32],
    bit_depth: u8,
    out: &mut [i32],
) {
    let max_range = max_log2_transform_dynamic_range(bit_depth, true);
    inv_transform_n_into::<4, i32>(coeff, &DST4, bit_depth, max_range, 4, out);
}

/// Scalar i16 inverse DCT (8-bit depth path).
pub(crate) fn inv_transform_into_scalar16(
    coeff: &[i16],
    n: usize,
    bit_depth: u8,
    nx: usize,
    out: &mut [i16],
) {
    match n {
        4 => inv_dct_n_into::<4, i16>(coeff, bit_depth, 15, nx, out),
        8 => inv_dct_n_into::<8, i16>(coeff, bit_depth, 15, nx, out),
        16 => inv_dct_n_into::<16, i16>(coeff, bit_depth, 15, nx, out),
        32 => inv_dct_n_into::<32, i16>(coeff, bit_depth, 15, nx, out),
        _ => panic!("unsupported transform size {n}"),
    }
}

/// Scalar i16 inverse 4×4 DST (8-bit depth path).
pub(crate) fn inv_transform_dst_into_scalar16(coeff: &[i16], bit_depth: u8, out: &mut [i16]) {
    inv_transform_n_into::<4, i16>(coeff, &DST4, bit_depth, 15, 4, out);
}

/// Compare 16-bit dequantizers with the scalar code on levels within a bound
/// the caller reports, as residual decoding does. Bounds on both sides of
/// every narrow-multiply limit are covered.
#[cfg(test)]
pub(crate) fn check_dequant16_bounded(plain: DequantFn16, scaled: DequantScaledFn16) {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let coeff_sets: [[u8; 64]; 3] = [
        std::array::from_fn(|i| (i * 137) as u8),
        std::array::from_fn(|i| 1 + (i as u8 % 31)),
        [255; 64],
    ];
    for n in [4, 8, 16, 32] {
        for bd in [8u8, 10, 12] {
            for qp in 0..=51 + 6 * (i32::from(bd) - 8) {
                let params = dequant_params(n, qp, bd, false);
                for bound_bits in 0..=16u32 {
                    for edge in [-1i64, 0, 1] {
                        let bound = ((1i64 << bound_bits) + edge).clamp(0, 40000) as i32;
                        let levels: [i32; 1024] = std::array::from_fn(|i| match i % 7 {
                            0 => bound,
                            1 => -bound,
                            _ => {
                                let v = (next() % (2 * bound as u64 + 1)) as i32;
                                v - bound
                            }
                        });
                        let mut expected = [0; 1024];
                        let mut actual = [0x5a5a; 1024];
                        dequantize_into_scalar_i16(&levels, n, params, bound, &mut expected);
                        plain(&levels, n, params, bound, &mut actual);
                        assert_eq!(
                            actual[..n * n],
                            expected[..n * n],
                            "plain n={n} qp={qp} bd={bd} bound={bound}"
                        );
                        let coeffs = &coeff_sets[(bound_bits as usize + qp as usize) % 3];
                        let scaling = ScalingMatrix::new(coeffs, 200, n, false);
                        dequantize_scaled_into_scalar_i16(
                            &levels,
                            n,
                            params,
                            scaling,
                            bound,
                            &mut expected,
                        );
                        scaled(&levels, n, params, scaling, bound, &mut actual);
                        assert_eq!(
                            actual[..n * n],
                            expected[..n * n],
                            "scaled n={n} qp={qp} bd={bd} bound={bound}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DequantFn, DequantFn16, DequantScaledFn, DequantScaledFn16, DequantSkipFn, DequantSkipFn16,
        DequantSkipScaledFn, DequantSkipScaledFn16, ScalingMatrix, dequant_params,
        dequantize_into_scalar_i16, dequantize_into_scalar_i32, dequantize_scaled_into_scalar_i16,
        dequantize_scaled_into_scalar_i32, dequantize_transform_skip_into_scalar_i16,
        dequantize_transform_skip_into_scalar_i32,
        dequantize_transform_skip_scaled_into_scalar_i16,
        dequantize_transform_skip_scaled_into_scalar_i32, inv_transform_into_scalar_extended,
        inv_transform_into_scalar16, max_log2_transform_dynamic_range,
        resolve_inv_transform_coded32_16, resolve_inv_transform16, transform_skip_params,
    };

    const SCALING_COEFFS: [u8; 64] = [
        0, 1, 2, 3, 4, 8, 16, 32, 64, 127, 255, 17, 5, 9, 23, 41, 16, 16, 16, 16, 16, 16, 16, 16,
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    ];

    fn levels(count: usize, stress: bool) -> Vec<i32> {
        const SAFE: [i32; 16] = [0, 1, -1, 2, -2, 3, -3, 7, -7, 15, -15, 31, -31, 63, -63, 5];
        const STRESS: [i32; 16] = [
            0, 1, -1, 255, -255, 4095, -4095, 32767, -32767, 100_000, -100_000, 1_000_000,
            -1_000_000, 17, -33, 511,
        ];
        let src = if stress { &STRESS } else { &SAFE };
        (0..count).map(|i| src[i % src.len()]).collect()
    }

    fn max_abs_level(levels: &[i32]) -> i32 {
        levels.iter().map(|v| v.abs()).max().unwrap_or(0)
    }

    #[test]
    fn scalar_inverse_transforms_preserve_oversized_output_rows() {
        let coeff = [17; 16];
        for dst_only in [false, true] {
            let run = |out: &mut [i32]| {
                if dst_only {
                    super::inv_transform_dst_into_scalar_extended(&coeff, 12, out);
                } else {
                    inv_transform_into_scalar_extended(&coeff, 4, 12, 4, out);
                }
            };
            let mut block = [1; 16];
            let mut partial = [1; 23];
            let mut oversized = [1; 1027];
            run(&mut block);
            run(&mut partial);
            run(&mut oversized);
            assert_eq!(&partial[..16], &block);
            assert_eq!(&partial[16..20], &[0; 4]);
            assert_eq!(&partial[20..], &[1; 3]);
            assert_eq!(&oversized[..16], &block);
            assert!(oversized[16..1024].iter().all(|&v| v == 0));
            assert_eq!(&oversized[1024..], &[1; 3]);
        }
    }

    #[test]
    fn extended_precision_uses_component_dynamic_range() {
        assert_eq!(max_log2_transform_dynamic_range(8, false), 15);
        assert_eq!(max_log2_transform_dynamic_range(8, true), 15);
        assert_eq!(max_log2_transform_dynamic_range(10, true), 16);
        assert_eq!(max_log2_transform_dynamic_range(12, true), 18);
    }

    #[test]
    fn extended_dequant_preserves_values_above_i16() {
        let params = dequant_params(4, 75, 12, true);
        assert_eq!(params.clip_min, -262_144);
        assert_eq!(params.clip_max, 262_143);

        let mut out = [0i32; 16];
        dequantize_into_scalar_i32(&[1; 16], 4, params, 1, &mut out);
        assert!(
            out[0] > i16::MAX as i32,
            "extended result was truncated: {}",
            out[0]
        );
        assert!(out.iter().all(|&v| v == out[0]));
    }

    #[test]
    fn extended_transform_skip_uses_extended_dynamic_range() {
        let legacy = transform_skip_params(32, 0, 12, false);
        let extended = transform_skip_params(32, 0, 12, true);
        assert_eq!(legacy.tr_shift, -2);
        assert_eq!(extended.tr_shift, 1);
    }

    #[test]
    fn extended_inverse_transform_accepts_full_12bit_range() {
        let mut coeff = [0i32; 16];
        coeff[0] = (1 << 18) - 1;
        let mut out = [0i32; 16];
        inv_transform_into_scalar_extended(&coeff, 4, 12, 1, &mut out);
        assert!(out.iter().all(|&v| v != i32::MIN));
        assert!(out.iter().any(|&v| v != 0));
    }

    #[test]
    fn scaling_matrix_max_ignores_unused_4x4_entries() {
        let mut coeffs = [0u8; 64];
        coeffs[..16].fill(7);
        coeffs[63] = 255;

        assert_eq!(ScalingMatrix::new(&coeffs, 0, 4, false).max_coeff(), 7);
        assert_eq!(ScalingMatrix::new(&coeffs, 0, 8, false).max_coeff(), 255);
        assert_eq!(ScalingMatrix::new(&coeffs, 0, 4, true).max_coeff(), 16);
    }

    #[test]
    fn scaling_matrix_groups_match_individual_coefficients() {
        let coeffs = std::array::from_fn(|i| (3 * i) as u8);
        for n in [4, 8, 16, 32] {
            let scaling = ScalingMatrix::new(&coeffs, 200, n, false);
            for idx in (0..n * n).step_by(4) {
                let expected = std::array::from_fn(|lane| scaling.coeff(idx + lane) as u8);
                assert_eq!(scaling.coeffs4(idx), expected, "{n}x{n}, index {idx}");
            }
            let base_factor = 51 << 8;
            for idx in (0..n * n).step_by(16) {
                let expected = std::array::from_fn(|group| {
                    std::array::from_fn(|lane| {
                        (base_factor * scaling.coeff(idx + group * 4 + lane)) as i32
                    })
                });
                assert_eq!(
                    scaling.factors16(idx, base_factor),
                    expected,
                    "{n}x{n}, index {idx}"
                );
            }
        }
    }

    #[test]
    fn coded_32x32_transform_matches_full_transform() {
        let Some(transform) = resolve_inv_transform_coded32_16() else {
            return;
        };
        let dense_transform = resolve_inv_transform16();
        let masks = (0..64).map(|group| 1u64 << group).chain([
            0,
            u64::MAX,
            0x0000_0000_0001_0202,
            0x8100_1000_0080_0242,
            0x5500_5500_5500_5500,
        ]);
        for groups in masks {
            let mut coeff = [0i16; 1024];
            let mut nx = 0;
            for group in (0..64).filter(|&group| groups & (1 << group) != 0) {
                let width = 1 + ((group + group / 8) % 4);
                let x0 = group % 8 * 4;
                let y0 = group / 8 * 4;
                nx = nx.max(x0 + width);
                for y in y0..y0 + 4 {
                    for x in x0..x0 + width {
                        coeff[y * 32 + x] = (7_313 * y + 3_973 * x + 1) as i16;
                    }
                }
            }
            for bit_depth in [8, 10, 12, 16] {
                let mut expected = [0i16; 1024];
                let mut actual = [i16::MIN; 1025];
                if bit_depth == 8 {
                    inv_transform_into_scalar16(&coeff, 32, bit_depth, nx, &mut expected);
                } else {
                    // The decoder uses i16 only through 8-bit. At higher depths,
                    // compare the two SIMD paths with the same saturating stores.
                    dense_transform(&coeff, 32, bit_depth, nx, &mut expected);
                }
                transform(&coeff, bit_depth, nx, groups, &mut actual);
                assert_eq!(
                    &actual[..1024],
                    &expected,
                    "groups {groups:#x}, depth {bit_depth}"
                );
                assert_eq!(actual[1024], i16::MIN);
            }
        }
    }

    fn validate_dequant_backend(
        backend: &str,
        dequant: DequantFn,
        dequant16: DequantFn16,
        dequant_scaled: DequantScaledFn,
        dequant_scaled16: DequantScaledFn16,
        dequant_skip: DequantSkipFn,
        dequant_skip16: DequantSkipFn16,
        dequant_skip_scaled: DequantSkipScaledFn,
        dequant_skip_scaled16: DequantSkipScaledFn16,
    ) {
        let scaling = ScalingMatrix::new(&SCALING_COEFFS, 16, 4, false);

        // Exercise both the normal multiply and overflow-safe paths.
        for bit_depth in [8u8, 10, 12] {
            let max_qp_prime = 51 + 6 * (i32::from(bit_depth) - 8);
            for qp_prime in [0, max_qp_prime / 2, max_qp_prime] {
                let params = transform_skip_params(4, qp_prime, bit_depth, false);
                for stress in [false, true] {
                    let levels = levels(16, stress);
                    let max_abs = max_abs_level(&levels);

                    let mut expected_dequant32 = [0i32; 16];
                    let mut actual_dequant32 = [i32::MIN; 16];
                    dequantize_into_scalar_i32(
                        &levels,
                        4,
                        params.dequant,
                        max_abs,
                        &mut expected_dequant32,
                    );
                    dequant(&levels, 4, params.dequant, max_abs, &mut actual_dequant32);
                    assert_eq!(
                        actual_dequant32, expected_dequant32,
                        "{backend} i32 dequant mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );

                    let mut expected_dequant16 = [0i16; 16];
                    let mut actual_dequant16 = [i16::MIN; 16];
                    dequantize_into_scalar_i16(
                        &levels,
                        4,
                        params.dequant,
                        max_abs,
                        &mut expected_dequant16,
                    );
                    dequant16(&levels, 4, params.dequant, max_abs, &mut actual_dequant16);
                    assert_eq!(
                        actual_dequant16, expected_dequant16,
                        "{backend} i16 dequant mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );

                    let mut expected_dequant_scaled32 = [0i32; 16];
                    let mut actual_dequant_scaled32 = [i32::MIN; 16];
                    dequantize_scaled_into_scalar_i32(
                        &levels,
                        4,
                        params.dequant,
                        scaling,
                        max_abs,
                        &mut expected_dequant_scaled32,
                    );
                    dequant_scaled(
                        &levels,
                        4,
                        params.dequant,
                        scaling,
                        max_abs,
                        &mut actual_dequant_scaled32,
                    );
                    assert_eq!(
                        actual_dequant_scaled32, expected_dequant_scaled32,
                        "{backend} scaled i32 dequant mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );

                    let mut expected_dequant_scaled16 = [0i16; 16];
                    let mut actual_dequant_scaled16 = [i16::MIN; 16];
                    dequantize_scaled_into_scalar_i16(
                        &levels,
                        4,
                        params.dequant,
                        scaling,
                        max_abs,
                        &mut expected_dequant_scaled16,
                    );
                    dequant_scaled16(
                        &levels,
                        4,
                        params.dequant,
                        scaling,
                        max_abs,
                        &mut actual_dequant_scaled16,
                    );
                    assert_eq!(
                        actual_dequant_scaled16, expected_dequant_scaled16,
                        "{backend} scaled i16 dequant mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );

                    let mut expected32 = [0i32; 16];
                    let mut actual32 = [i32::MIN; 16];
                    dequantize_transform_skip_into_scalar_i32(
                        &levels,
                        4,
                        params,
                        max_abs,
                        &mut expected32,
                    );
                    dequant_skip(&levels, 4, params, max_abs, &mut actual32);
                    assert_eq!(
                        actual32, expected32,
                        "{backend} i32 TS mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );

                    let mut expected16 = [0i16; 16];
                    let mut actual16 = [i16::MIN; 16];
                    dequantize_transform_skip_into_scalar_i16(
                        &levels,
                        4,
                        params,
                        max_abs,
                        &mut expected16,
                    );
                    dequant_skip16(&levels, 4, params, max_abs, &mut actual16);
                    assert_eq!(
                        actual16, expected16,
                        "{backend} i16 TS mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );

                    let mut expected_scaled32 = [0i32; 16];
                    let mut actual_scaled32 = [i32::MIN; 16];
                    dequantize_transform_skip_scaled_into_scalar_i32(
                        &levels,
                        4,
                        params,
                        scaling,
                        max_abs,
                        &mut expected_scaled32,
                    );
                    dequant_skip_scaled(&levels, 4, params, scaling, max_abs, &mut actual_scaled32);
                    assert_eq!(
                        actual_scaled32, expected_scaled32,
                        "{backend} scaled i32 TS mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );

                    let mut expected_scaled16 = [0i16; 16];
                    let mut actual_scaled16 = [i16::MIN; 16];
                    dequantize_transform_skip_scaled_into_scalar_i16(
                        &levels,
                        4,
                        params,
                        scaling,
                        max_abs,
                        &mut expected_scaled16,
                    );
                    dequant_skip_scaled16(
                        &levels,
                        4,
                        params,
                        scaling,
                        max_abs,
                        &mut actual_scaled16,
                    );
                    assert_eq!(
                        actual_scaled16, expected_scaled16,
                        "{backend} scaled i16 TS mismatch: bd={bit_depth}, qp'={qp_prime}, stress={stress}"
                    );
                }
            }
        }

        for n in [8usize, 16, 32] {
            let scaling = ScalingMatrix::new(&SCALING_COEFFS, 209, n, false);
            let mut expected32 = vec![0i32; n * n];
            let mut actual32 = vec![i32::MIN; n * n];
            let mut expected16 = vec![0i16; n * n];
            let mut actual16 = vec![i16::MIN; n * n];

            for (qp_prime, stress) in [(23, false), (75, true)] {
                let levels = levels(n * n, stress);
                let max_abs = max_abs_level(&levels);
                let params = dequant_params(n, qp_prime, 12, false);
                dequantize_scaled_into_scalar_i32(
                    &levels,
                    n,
                    params,
                    scaling,
                    max_abs,
                    &mut expected32,
                );
                dequantize_scaled_into_scalar_i16(
                    &levels,
                    n,
                    params,
                    scaling,
                    max_abs,
                    &mut expected16,
                );
                dequant_scaled(&levels, n, params, scaling, max_abs, &mut actual32);
                dequant_scaled16(&levels, n, params, scaling, max_abs, &mut actual16);
                assert_eq!(actual32, expected32, "{backend} {n}x{n} scaled i32");
                assert_eq!(actual16, expected16, "{backend} {n}x{n} scaled i16");
            }

            // RExt permits transform skip beyond 4x4 via the generic path.
            let levels = levels(n * n, true);
            let max_abs = max_abs_level(&levels);
            let params = transform_skip_params(n, 75, 12, false);

            dequantize_transform_skip_into_scalar_i32(&levels, n, params, max_abs, &mut expected32);
            dequant_skip(&levels, n, params, max_abs, &mut actual32);
            assert_eq!(
                actual32, expected32,
                "{backend} {n}x{n} TS fallback mismatch"
            );

            dequantize_transform_skip_into_scalar_i16(&levels, n, params, max_abs, &mut expected16);
            dequant_skip16(&levels, n, params, max_abs, &mut actual16);
            assert_eq!(
                actual16, expected16,
                "{backend} {n}x{n} i16 TS fallback mismatch"
            );
        }

        // Extended precision has a wider normative range than these i16-range
        // SIMD kernels. Public backend entry points must select the scalar i32
        // implementation rather than silently clipping to +/-32768.
        for bit_depth in [10u8, 12] {
            let levels = levels(16, true);
            let max_abs = max_abs_level(&levels);
            let params = transform_skip_params(4, 0, bit_depth, true);

            let mut expected = [0i32; 16];
            let mut actual = [i32::MIN; 16];
            dequantize_transform_skip_scaled_into_scalar_i32(
                &levels,
                4,
                params,
                scaling,
                max_abs,
                &mut expected,
            );
            dequant_skip_scaled(&levels, 4, params, scaling, max_abs, &mut actual);
            assert_eq!(
                actual, expected,
                "{backend} extended scaled TS fallback mismatch: bd={bit_depth}"
            );
        }
    }

    #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
    #[test]
    fn transform_skip_sse41_matches_scalar_for_all_supported_modes() {
        if !std::is_x86_feature_detected!("sse4.1") {
            return;
        }
        validate_dequant_backend(
            "SSE4.1",
            crate::sse::dequantize_into_sse41,
            crate::sse::dequantize_into_sse41_16,
            crate::sse::dequantize_scaled_into_sse41,
            crate::sse::dequantize_scaled_into_sse41_16,
            crate::sse::dequantize_transform_skip_into_sse41,
            crate::sse::dequantize_transform_skip_into_sse41_16,
            crate::sse::dequantize_transform_skip_scaled_into_sse41,
            crate::sse::dequantize_transform_skip_scaled_into_sse41_16,
        );
    }

    #[cfg(all(feature = "avx", target_arch = "x86_64"))]
    #[test]
    fn transform_skip_avx2_matches_scalar_for_all_supported_modes() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        validate_dequant_backend(
            "AVX2",
            crate::avx::dequantize_into_avx2,
            crate::avx::dequantize_into_avx2_16,
            crate::avx::dequantize_scaled_into_avx2,
            crate::avx::dequantize_scaled_into_avx2_16,
            crate::avx::dequantize_transform_skip_into_avx2,
            crate::avx::dequantize_transform_skip_into_avx2_16,
            crate::avx::dequantize_transform_skip_scaled_into_avx2,
            crate::avx::dequantize_transform_skip_scaled_into_avx2_16,
        );
    }

    #[cfg(all(feature = "neon", target_arch = "aarch64"))]
    #[test]
    fn transform_skip_neon_matches_scalar_for_all_supported_modes() {
        validate_dequant_backend(
            "NEON",
            crate::neon::dequantize_into_neon,
            crate::neon::dequantize_into_neon16,
            crate::neon::dequantize_scaled_into_neon,
            crate::neon::dequantize_scaled_into_neon16,
            crate::neon::dequantize_transform_skip_into_neon,
            crate::neon::dequantize_transform_skip_into_neon16,
            crate::neon::dequantize_transform_skip_scaled_into_neon,
            crate::neon::dequantize_transform_skip_scaled_into_neon16,
        );
    }

    #[test]
    fn narrow_dequant_shifts_keep_products_in_range() {
        for max_factor in 1..=255 * 57i64 {
            for shift in -20..=16 {
                for max_abs in [0, 1, 2, 3, 63, 64, 255, 256, 4095, 32767, 32768, i32::MAX] {
                    let Some((pre, up)) = super::narrow_dequant_shifts(max_factor, shift, max_abs)
                    else {
                        continue;
                    };
                    assert!((0..=15).contains(&pre) && up >= 0);
                    assert_eq!(pre + up, 15 - shift);
                    assert!(max_factor << up <= i64::from(i16::MAX));
                    assert!(i64::from(max_abs) << pre <= i64::from(i16::MAX));
                }
            }
        }
        assert!(super::narrow_dequant_shifts(57, 5, -1).is_none());
        // A multiplier of 256: the aligned factor is 1 << 14, so levels get
        // nine bits of headroom less.
        assert!(super::narrow_dequant_shifts(1, -8, 64).is_none());
        assert_eq!(super::narrow_dequant_shifts(1, -8, 63), Some((9, 14)));
    }
}
