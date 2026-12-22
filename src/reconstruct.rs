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

use crate::plane::BlockMut;

/// Add the residual `res` to the prediction `pred`, both `n`×`n` in rows of
/// `n`, and write the clipped sum to `dst`: the part of the block that lies
/// in the picture, at most `n`×`n`.
pub(crate) type ReconstructFn = fn(&mut BlockMut<'_, u16>, &[u16], &[i32], usize, u8);
pub(crate) type ReconstructFn16 = fn(&mut BlockMut<'_, u16>, &[u16], &[i16], usize, u8);
pub(crate) type NarrowI32ToI16Fn = fn(&[i32], &mut [i16]);

static RECONSTRUCT_ADD_CLIP: std::sync::OnceLock<ReconstructFn> = std::sync::OnceLock::new();
static RECONSTRUCT_ADD_CLIP16: std::sync::OnceLock<ReconstructFn16> = std::sync::OnceLock::new();
static NARROW_I32_TO_I16: std::sync::OnceLock<NarrowI32ToI16Fn> = std::sync::OnceLock::new();

#[inline]
pub(crate) fn resolve_reconstruct_add_clip() -> ReconstructFn {
    *RECONSTRUCT_ADD_CLIP.get_or_init(|| {
        let mut _f: ReconstructFn = add_residual_into_scalar;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::add_residual_into_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::add_residual_into_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::add_residual_into_avx2;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_reconstruct_add_clip16() -> ReconstructFn16 {
    *RECONSTRUCT_ADD_CLIP16.get_or_init(|| {
        let mut _f: ReconstructFn16 = add_residual_into_scalar16;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::add_residual_into_neon16;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::add_residual_into_sse41_16;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::add_residual_into_avx2_16;
            }
        }

        _f
    })
}

#[inline]
pub(crate) fn resolve_narrow_i32_to_i16() -> NarrowI32ToI16Fn {
    *NARROW_I32_TO_I16.get_or_init(|| {
        let mut _f: NarrowI32ToI16Fn = narrow_i32_to_i16_scalar;

        #[cfg(all(feature = "neon", target_arch = "aarch64"))]
        {
            _f = crate::neon::narrow_i32_to_i16_neon;
        }

        #[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::narrow_i32_to_i16_sse41;
            }
        }

        #[cfg(all(feature = "avx", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::narrow_i32_to_i16_avx2;
            }
        }

        _f
    })
}

/// Saturating `i32` to `i16` conversion used by 8-bit transquant-bypass
/// reconstruction. Source and destination may differ in length; only their
/// common prefix is written.
pub(crate) fn narrow_i32_to_i16_scalar(src: &[i32], dst: &mut [i16]) {
    for (dst, &src) in dst.iter_mut().zip(src.iter()) {
        *dst = src.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

#[inline]
pub(crate) fn sample_max(bit_depth: u8) -> i32 {
    if bit_depth == 0 {
        0
    } else if bit_depth <= 15 {
        (1i32 << bit_depth) - 1
    } else {
        u16::MAX as i32
    }
}

/// Whether `dst` is the whole `n`×`n` block and the inputs hold it, so a
/// kernel may process full rows without clipping.
#[inline]
pub(crate) fn can_reconstruct_full_block<R>(
    dst: &BlockMut<'_, u16>,
    pred: &[u16],
    res: &[R],
    n: usize,
    bit_depth: u8,
) -> bool {
    let Some(n2) = n.checked_mul(n) else {
        return false;
    };
    dst.width() == n && dst.height() == n && bit_depth != 0 && pred.len() >= n2 && res.len() >= n2
}

pub(crate) fn add_residual_into_scalar(
    dst: &mut BlockMut<'_, u16>,
    pred: &[u16],
    res: &[i32],
    n: usize,
    bit_depth: u8,
) {
    add_residual_generic(dst, pred, res, n, bit_depth);
}

/// i16-residual scalar reconstruct (8-bit depth path).
pub(crate) fn add_residual_into_scalar16(
    dst: &mut BlockMut<'_, u16>,
    pred: &[u16],
    res: &[i16],
    n: usize,
    bit_depth: u8,
) {
    add_residual_generic(dst, pred, res, n, bit_depth);
}

/// Residual element: `i16` for 8-bit depth, `i32` for 10/12-bit.
pub(crate) trait Res: Copy {
    fn widen(self) -> i32;
}
impl Res for i32 {
    #[inline(always)]
    fn widen(self) -> i32 {
        self
    }
}
impl Res for i16 {
    #[inline(always)]
    fn widen(self) -> i32 {
        self as i32
    }
}

fn add_residual_generic<R: Res>(
    dst: &mut BlockMut<'_, u16>,
    pred: &[u16],
    res: &[R],
    n: usize,
    bit_depth: u8,
) {
    let Some(n2) = n.checked_mul(n) else {
        return;
    };
    if n == 0 || pred.len() < n2 || res.len() < n2 {
        return;
    }
    let cols = dst.width().min(n);
    let max = sample_max(bit_depth);
    let pred_rows = pred[..n2].chunks_exact(n);
    let res_rows = res[..n2].chunks_exact(n);
    for ((dst_row, pred_row), res_row) in dst.rows().zip(pred_rows).zip(res_rows) {
        let sums = pred_row[..cols].iter().zip(res_row[..cols].iter());
        for (dst, (&pred, &res)) in dst_row[..cols].iter_mut().zip(sums) {
            *dst = (pred as i32 + res.widen()).clamp(0, max) as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::narrow_i32_to_i16_scalar;
    use super::{
        BlockMut, add_residual_into_scalar, add_residual_into_scalar16,
        resolve_reconstruct_add_clip, resolve_reconstruct_add_clip16,
    };

    /// The kernels chosen for this machine write the same samples as the
    /// scalar ones, and nothing outside the block.
    #[test]
    fn residual_kernels_match_scalar_and_stay_in_the_block() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for n in [2usize, 4, 8, 16, 32] {
            for bit_depth in [8u8, 10, 12] {
                // The whole block, and one cut off by the picture edge.
                for (width, height) in [(n, n), (n - 1, n), (n, n - 1)] {
                    let max = (1u32 << bit_depth) - 1;
                    let pred: Vec<u16> = (0..n * n).map(|_| (next() as u32 & max) as u16).collect();
                    let res: Vec<i32> = (0..n * n)
                        .map(|_| (next() % (4 * max as u64 + 1)) as i32 - 2 * max as i32)
                        .collect();
                    let res16: Vec<i16> =
                        res.iter().map(|&r| r.clamp(-32768, 32767) as i16).collect();
                    let res_narrow: Vec<i32> = res16.iter().map(|&r| i32::from(r)).collect();
                    let stride = n + 3;
                    let blank = vec![0xaaaau16; stride * n];

                    let mut expected = blank.clone();
                    for y in 0..height {
                        for x in 0..width {
                            let sum = i32::from(pred[y * n + x]) + res[y * n + x];
                            expected[y * stride + x] = sum.clamp(0, max as i32) as u16;
                        }
                    }
                    let mut expected16 = blank.clone();
                    for y in 0..height {
                        for x in 0..width {
                            let sum = i32::from(pred[y * n + x]) + res_narrow[y * n + x];
                            expected16[y * stride + x] = sum.clamp(0, max as i32) as u16;
                        }
                    }

                    let what = format!("n {n}, depth {bit_depth}, block {width}x{height}");
                    let run = |kernel: super::ReconstructFn| {
                        let mut out = blank.clone();
                        let mut dst =
                            BlockMut::of_slice(&mut out, stride, (width, height)).unwrap();
                        kernel(&mut dst, &pred, &res, n, bit_depth);
                        out
                    };
                    let run16 = |kernel: super::ReconstructFn16| {
                        let mut out = blank.clone();
                        let mut dst =
                            BlockMut::of_slice(&mut out, stride, (width, height)).unwrap();
                        kernel(&mut dst, &pred, &res16, n, bit_depth);
                        out
                    };
                    assert_eq!(run(add_residual_into_scalar), expected, "scalar, {what}");
                    assert_eq!(
                        run16(add_residual_into_scalar16),
                        expected16,
                        "scalar16, {what}"
                    );
                    // The decoder gives a kernel whole blocks only.
                    if (width, height) == (n, n) {
                        assert_eq!(run(resolve_reconstruct_add_clip()), expected, "{what}");
                        assert_eq!(
                            run16(resolve_reconstruct_add_clip16()),
                            expected16,
                            "16, {what}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn narrow_i32_to_i16_saturates_and_preserves_order() {
        let src = [i32::MIN, -32769, -32768, -1, 0, 1, 32767, 32768, i32::MAX];
        let mut dst = [0i16; 9];
        narrow_i32_to_i16_scalar(&src, &mut dst);
        assert_eq!(
            dst,
            [
                i16::MIN,
                i16::MIN,
                i16::MIN,
                -1,
                0,
                1,
                i16::MAX,
                i16::MAX,
                i16::MAX,
            ]
        );
    }

    #[test]
    fn narrow_i32_to_i16_writes_only_common_prefix() {
        let src = [1, 2, 3, 4];
        let mut dst = [9i16; 2];
        narrow_i32_to_i16_scalar(&src, &mut dst);
        assert_eq!(dst, [1, 2]);
    }
}
