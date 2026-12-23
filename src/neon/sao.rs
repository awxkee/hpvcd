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

use crate::sao::{apply_sao_plane_banded_scalar, apply_sao_plane_scalar};

#[inline]
#[target_feature(enable = "neon")]
fn shr_u32_neon(v: uint32x4_t, shift: u8) -> uint32x4_t {
    let shift = shift.min(11) as i32;
    vshlq_u32(v, vdupq_n_s32(-shift))
}

#[inline]
#[target_feature(enable = "neon")]
fn band_offset4_neon(
    samples: int32x4_t,
    offsets: &[i32; 4],
    band_pos: int32x4_t,
    shift: u8,
    zero: int32x4_t,
    max: int32x4_t,
) -> (int32x4_t, uint32x4_t) {
    let band = vreinterpretq_s32_u32(shr_u32_neon(vreinterpretq_u32_s32(samples), shift));
    let rel = vsubq_s32(band, band_pos);
    let mut off = zero;

    let m0 = vceqq_s32(rel, vdupq_n_s32(0));
    off = vbslq_s32(m0, vdupq_n_s32(offsets[0]), off);
    let m1 = vceqq_s32(rel, vdupq_n_s32(1));
    off = vbslq_s32(m1, vdupq_n_s32(offsets[1]), off);
    let m2 = vceqq_s32(rel, vdupq_n_s32(2));
    off = vbslq_s32(m2, vdupq_n_s32(offsets[2]), off);
    let m3 = vceqq_s32(rel, vdupq_n_s32(3));
    off = vbslq_s32(m3, vdupq_n_s32(offsets[3]), off);

    let active = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
    let v = vaddq_s32(samples, off);
    (vminq_s32(vmaxq_s32(v, zero), max), active)
}

#[inline]
#[target_feature(enable = "neon")]
fn band_offset8_neon(
    dst: &[u16; 8],
    src: &[u16; 8],
    offsets: &[i32; 4],
    band_pos: int32x4_t,
    shift: u8,
    zero: int32x4_t,
    max: int32x4_t,
) -> uint16x8_t {
    let old = unsafe { vld1q_u16(dst.as_ptr()) };
    let s = unsafe { vld1q_u16(src.as_ptr()) };
    let lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s)));
    let hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s)));
    let (lo, mlo) = band_offset4_neon(lo, offsets, band_pos, shift, zero, max);
    let (hi, mhi) = band_offset4_neon(hi, offsets, band_pos, shift, zero, max);
    let out = vcombine_u16(
        vqmovn_u32(vreinterpretq_u32_s32(lo)),
        vqmovn_u32(vreinterpretq_u32_s32(hi)),
    );
    let mask = vcombine_u16(vmovn_u32(mlo), vmovn_u32(mhi));
    vbslq_u16(mask, out, old)
}

#[inline]
#[target_feature(enable = "neon")]
fn store_u16x8(dst: &mut [u16; 8], v: uint16x8_t) {
    unsafe { vst1q_u16(dst.as_mut_ptr(), v) };
}

#[inline]
#[target_feature(enable = "neon")]
fn band_offset_tail8_inplace_neon(
    dst: &mut [u16],
    offsets: &[i32; 4],
    band_pos: int32x4_t,
    shift: u8,
    zero: int32x4_t,
    max: int32x4_t,
) {
    debug_assert!(dst.len() <= 8);
    if dst.is_empty() {
        return;
    }

    let len = dst.len();
    let mut tmp = [0u16; 8];
    tmp[..len].copy_from_slice(dst);
    let out = band_offset8_neon(&tmp, &tmp, offsets, band_pos, shift, zero, max);
    store_u16x8(&mut tmp, out);
    dst.copy_from_slice(&tmp[..len]);
}

/// Apply one edge-offset class table to eight centres with both neighbours
/// available. A zero offset leaves the destination unchanged, as in the
/// scalar path, even when the destination differs from the source picture.
#[inline]
#[target_feature(enable = "neon")]
fn edge_offset8_neon(
    dst: &mut [u16; 8],
    samples: &[u16; 8],
    n1: &[u16; 8],
    n2: &[u16; 8],
    table: int8x16_t,
    max: uint16x8_t,
) {
    let s = unsafe { vld1q_u16(samples.as_ptr()) };
    let a = unsafe { vld1q_u16(n1.as_ptr()) };
    let b = unsafe { vld1q_u16(n2.as_ptr()) };
    let old = unsafe { vld1q_u16(dst.as_ptr()) };

    // Each true comparison is -1. Subtraction gives sign(s - neighbour)
    // without narrowing the samples or subtracting their actual values.
    let sa = vsubq_u16(vcgtq_u16(a, s), vcgtq_u16(s, a));
    let sb = vsubq_u16(vcgtq_u16(b, s), vcgtq_u16(s, b));
    let idx = vaddq_u16(vaddq_u16(sa, sb), vdupq_n_u16(2));
    let offset = vmovl_s8(vqtbl1_s8(table, vmovn_u16(idx)));
    let unchanged = vceqq_s16(offset, vdupq_n_s16(0));
    let out = vminq_u16(vsqaddq_u16(s, offset), max);
    store_u16x8(dst, vbslq_u16(unchanged, old, out));
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn apply_sao_edge_offset_banded_neon_impl(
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
    // A missing neighbour makes the center ineligible. Clip only at picture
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
    // With up to 12-bit samples, HEVC limits the offset magnitude to
    // (2^5 - 1) << 2 = 124, including range-extension scaling.
    if len < 8 || !(8..=12).contains(&bd) || !offsets.iter().all(|&v| i8::try_from(v).is_ok()) {
        return apply_sao_plane_banded_scalar(
            dst, src, w, h, band_y0, x0, y0, x_end, y_end, 2, offsets, 0, eo_class, bd,
        );
    }
    let [o0, o1, o2, o3] = offsets.map(|v| v as i8);
    let table = [o0, o1, 0, o2, o3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let table = unsafe { vld1q_s8(table.as_ptr()) };
    let max = vdupq_n_u16((1u16 << bd) - 1);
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

        let (dst8, tail) = row.as_chunks_mut::<8>();
        for (((d, s), n1), n2) in dst8
            .iter_mut()
            .zip(mid.as_chunks::<8>().0)
            .zip(a.as_chunks::<8>().0)
            .zip(b.as_chunks::<8>().0)
        {
            edge_offset8_neon(d, s, n1, n2, table, max);
        }
        if !tail.is_empty() {
            // Replaying the last full vector is exact. Source and neighbours
            // are immutable, and lanes with no offset preserve the old value.
            edge_offset8_neon(
                row.last_chunk_mut::<8>().unwrap(),
                mid.last_chunk::<8>().unwrap(),
                a.last_chunk::<8>().unwrap(),
                b.last_chunk::<8>().unwrap(),
                table,
                max,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn apply_sao_band_offset_neon_impl(
    dst: &mut [u16],
    src: &[u16],
    w: usize,
    x0: usize,
    y0: usize,
    x_end: usize,
    y_end: usize,
    offsets: &[i32; 4],
    band_pos: u8,
    bd: u8,
) {
    let max_val = ((1u32 << bd) - 1) as i32;
    let max = vdupq_n_s32(max_val);
    let zero = vdupq_n_s32(0);
    let band_pos_v = vdupq_n_s32(band_pos as i32);
    let shift = bd - 5;

    for y in y0..y_end {
        let row = y * w;
        let row_range = row + x0..row + x_end;
        let (Some(src_row), Some(dst_row)) = (src.get(row_range.clone()), dst.get_mut(row_range))
        else {
            continue;
        };
        let (src8, src_tail) = src_row.as_chunks::<8>();
        let (dst8, dst_tail) = dst_row.as_chunks_mut::<8>();

        for (src, dst) in src8.iter().zip(dst8.iter_mut()) {
            let out = band_offset8_neon(dst, src, offsets, band_pos_v, shift, zero, max);
            store_u16x8(dst, out);
        }

        for (s, dst) in src_tail.iter().copied().zip(dst_tail.iter_mut()) {
            let s = s as i32;
            let band = (s >> shift) as u8;
            let rel = band.wrapping_sub(band_pos);
            if rel < 4 {
                *dst = (s + offsets[rel as usize]).clamp(0, max_val) as u16;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn apply_sao_band_offset_inplace_neon_impl(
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
    let Some(max_val) = (1u32)
        .checked_shl(bd as u32)
        .map(|v| v.saturating_sub(1) as i32)
    else {
        return;
    };
    let max = vdupq_n_s32(max_val);
    let zero = vdupq_n_s32(0);
    let band_pos_v = vdupq_n_s32(band_pos as i32);
    let shift = bd.saturating_sub(5);

    for y in y0..y_end {
        let Some(dst_base) = y.checked_sub(band_y0).and_then(|v| v.checked_mul(w)) else {
            continue;
        };
        let dst_range = dst_base + x0..dst_base + x_end;
        let Some(dst_row) = dst_plane.get_mut(dst_range) else {
            continue;
        };

        let (dst8, dst_tail) = dst_row.as_chunks_mut::<8>();
        for dst in dst8.iter_mut() {
            let out = band_offset8_neon(&*dst, &*dst, offsets, band_pos_v, shift, zero, max);
            store_u16x8(dst, out);
        }
        band_offset_tail8_inplace_neon(dst_tail, offsets, band_pos_v, shift, zero, max);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_band_offset_inplace_neon(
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
        apply_sao_band_offset_inplace_neon_impl(
            dst, w, 0, x0, y0, x_end, y_end, offsets, band_pos, bd,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_band_offset_banded_inplace_neon(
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
        apply_sao_band_offset_inplace_neon_impl(
            dst_band, w, band_y0, x0, y0, x_end, y_end, offsets, band_pos, bd,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_plane_neon(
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
            1 => apply_sao_band_offset_neon_impl(
                dst, src, w, x0, y0, x_end, y_end, offsets, band_pos, bd,
            ),
            2 => apply_sao_edge_offset_banded_neon_impl(
                dst, src, w, h, 0, x0, y0, x_end, y_end, offsets, eo_class, bd,
            ),
            _ => apply_sao_plane_scalar(
                dst, src, w, h, x0, y0, x_end, y_end, type_idx, offsets, band_pos, eo_class, bd,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn apply_sao_band_offset_banded_neon_impl(
    dst_band: &mut [u16],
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
    let Some(max_val) = (1u32)
        .checked_shl(bd as u32)
        .map(|v| v.saturating_sub(1) as i32)
    else {
        return;
    };
    let max = vdupq_n_s32(max_val);
    let zero = vdupq_n_s32(0);
    let band_pos_v = vdupq_n_s32(band_pos as i32);
    let shift = bd.saturating_sub(5);

    for y in y0..y_end {
        let Some(dst_base) = y.checked_sub(band_y0).and_then(|v| v.checked_mul(w)) else {
            continue;
        };
        let Some(src_base) = y.checked_mul(w) else {
            continue;
        };
        let src_range = src_base + x0..src_base + x_end;
        let dst_range = dst_base + x0..dst_base + x_end;
        let (Some(src_row), Some(dst_row)) = (src_full.get(src_range), dst_band.get_mut(dst_range))
        else {
            continue;
        };

        let (src8, src_tail) = src_row.as_chunks::<8>();
        let (dst8, dst_tail) = dst_row.as_chunks_mut::<8>();

        for (src, dst) in src8.iter().zip(dst8.iter_mut()) {
            let out = band_offset8_neon(dst, src, offsets, band_pos_v, shift, zero, max);
            store_u16x8(dst, out);
        }

        for (s, dst) in src_tail.iter().copied().zip(dst_tail.iter_mut()) {
            let s = s as i32;
            let band = (s >> shift) as u8;
            let rel = band.wrapping_sub(band_pos);
            if rel < 4 {
                *dst = (s + offsets[rel as usize]).clamp(0, max_val) as u16;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sao_plane_banded_neon(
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
            1 => apply_sao_band_offset_banded_neon_impl(
                dst_band, src_full, w, band_y0, x0, y0, x_end, y_end, offsets, band_pos, bd,
            ),
            2 => apply_sao_edge_offset_banded_neon_impl(
                dst_band, src_full, w, h, band_y0, x0, y0, x_end, y_end, offsets, eo_class, bd,
            ),
            _ => apply_sao_plane_banded_scalar(
                dst_band, src_full, w, h, band_y0, x0, y0, x_end, y_end, type_idx, offsets,
                band_pos, eo_class, bd,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_offsets_match_scalar_at_picture_and_band_edges() {
        for bd in [8, 10, 12] {
            let max = (1u16 << bd) - 1;
            for (w, h) in [
                (1usize, 1usize),
                (8, 3),
                (10, 9),
                (13, 6),
                (17, 13),
                (33, 12),
                (64, 19),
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
                            apply_sao_plane_neon(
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
                            assert_eq!(actual, expected);
                            let mut band = vec![u16::MAX; (y_end - y0) * w];
                            apply_sao_plane_banded_neon(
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
