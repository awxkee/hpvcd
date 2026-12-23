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

use super::contexts::{ContextSet, CtxModel};
use super::engine::{BinDecoder, CabacDecoder, ContextRun};

pub(crate) const SCAN_DIAG: u8 = 0;
pub(crate) const SCAN_HORIZ: u8 = 1;
pub(crate) const SCAN_VERT: u8 = 2;

/// Up-right diagonal / horizontal / vertical scan over a W×W grid.
/// Returns (x, y) = (col, row) positions in scan order.
fn build_scan_order(w: usize, scan_idx: u8) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(w * w);
    match scan_idx {
        SCAN_HORIZ => {
            for y in 0..w {
                for x in 0..w {
                    out.push((x, y));
                }
            }
        }
        SCAN_VERT => {
            for x in 0..w {
                for y in 0..w {
                    out.push((x, y));
                }
            }
        }
        _ => {
            // up-right diagonal
            let (mut x, mut y) = (0i32, 0i32);
            loop {
                while y >= 0 {
                    if (x as usize) < w && (y as usize) < w {
                        out.push((x as usize, y as usize));
                    }
                    y -= 1;
                    x += 1;
                }
                y = x;
                x = 0;
                if out.len() >= w * w {
                    break;
                }
            }
        }
    }
    out
}

pub(crate) struct ResidualScanTable {
    order: Vec<(usize, usize)>,
    index: Vec<u8>,
    width: usize,
}

impl ResidualScanTable {
    #[inline(always)]
    fn order(&self) -> &[(usize, usize)] {
        &self.order
    }

    /// Index of position `(px, py)` within this scan order.
    #[inline(always)]
    fn index(&self, px: usize, py: usize) -> usize {
        if px < self.width && py < self.width {
            self.index[py * self.width + px] as usize
        } else {
            0
        }
    }
}

struct ResidualSigCtxTable {
    // Sub-block raster order, neighbor flags, then coefficient scan order.
    ctx: Vec<[[u8; 16]; 4]>,
}

impl ResidualSigCtxTable {
    #[inline]
    fn subblock(&self, sb_grid: usize, prev_csbf: u8) -> &[u8; 16] {
        &self.ctx[sb_grid][usize::from(prev_csbf)]
    }
}

pub(crate) struct ResidualScanTables {
    by_log2: Vec<Vec<ResidualScanTable>>,
    sig_ctx_by_log2: Vec<Vec<[ResidualSigCtxTable; 2]>>,
}

impl ResidualScanTables {
    #[inline(always)]
    fn table(&self, w: usize, scan_idx: u8) -> &ResidualScanTable {
        let lg = w.trailing_zeros() as usize;
        &self.by_log2[lg][scan_idx as usize]
    }

    #[inline(always)]
    fn sig_ctx_table(&self, log2_ts: u32, scan_idx: u8, is_luma: bool) -> &ResidualSigCtxTable {
        &self.sig_ctx_by_log2[log2_ts as usize][scan_idx as usize][is_luma as usize]
    }
}

fn build_scan_table(w: usize, scan_idx: u8) -> ResidualScanTable {
    let order = build_scan_order(w, scan_idx);
    let mut index = vec![0u8; w * w];
    for (i, &(x, y)) in order.iter().enumerate() {
        index[y * w + x] = i as u8;
    }
    ResidualScanTable {
        order,
        index,
        width: w,
    }
}

fn build_sig_ctx_table(log2_ts: u32, scan_idx: u8, is_luma: bool) -> ResidualSigCtxTable {
    let sb_width = 1usize << (log2_ts - 2);
    let order = build_scan_order(4, scan_idx);
    let ctx = (0..sb_width * sb_width)
        .map(|sb| {
            let x0 = (sb % sb_width) * 4;
            let y0 = (sb / sb_width) * 4;
            std::array::from_fn(|prev_csbf| {
                std::array::from_fn(|i| {
                    let (x, y) = order[i];
                    calc_sig_ctx(x0 + x, y0 + y, prev_csbf as u8, log2_ts, scan_idx, is_luma)
                        .min(43) as u8
                })
            })
        })
        .collect();
    ResidualSigCtxTable { ctx }
}

fn dummy_sig_ctx_table() -> ResidualSigCtxTable {
    ResidualSigCtxTable { ctx: Vec::new() }
}

/// Cached scan tables. Sub-block grids are at most 8×8 and the in-sub-block
/// scan is always 4×4, so every (width, scan_idx) pair is precomputed once.
///
/// Resolve this once through `ExecContext` and pass the returned reference into
/// residual coding. That keeps `OnceLock`'s atomic load out of the per-TU path.
pub(crate) fn resolve_residual_scan_tables() -> &'static ResidualScanTables {
    use std::sync::OnceLock;

    static TABLES: OnceLock<ResidualScanTables> = OnceLock::new();
    TABLES.get_or_init(|| ResidualScanTables {
        by_log2: (0..4)
            .map(|lg| {
                let w = 1usize << lg;
                (0..3).map(|s| build_scan_table(w, s as u8)).collect()
            })
            .collect(),
        sig_ctx_by_log2: (0..=5)
            .map(|lg| {
                (0..3)
                    .map(|s| {
                        std::array::from_fn(|luma| {
                            if lg >= 2 {
                                build_sig_ctx_table(lg as u32, s as u8, luma != 0)
                            } else {
                                dummy_sig_ctx_table()
                            }
                        })
                    })
                    .collect()
            })
            .collect(),
    })
}

/// sig_coeff_flag context (§9.3.4.2.5), all sizes.
fn calc_sig_ctx(
    xc: usize,
    yc: usize,
    prev_csbf: u8,
    log2_ts: u32,
    scan_idx: u8,
    is_luma: bool,
) -> usize {
    static MAP4: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 99];
    let sb_width = 1usize << (log2_ts - 2);
    let mut s: i32;
    if sb_width == 1 {
        s = MAP4[(yc << 2) + xc] as i32;
    } else if xc + yc == 0 {
        s = 0;
    } else {
        let (xp, yp) = (xc & 3, yc & 3);
        let (xs, ys) = (xc >> 2, yc >> 2);
        s = match prev_csbf {
            0 => {
                if xp + yp >= 3 {
                    0
                } else if xp + yp > 0 {
                    1
                } else {
                    2
                }
            }
            1 => {
                if yp == 0 {
                    2
                } else if yp == 1 {
                    1
                } else {
                    0
                }
            }
            2 => {
                if xp == 0 {
                    2
                } else if xp == 1 {
                    1
                } else {
                    0
                }
            }
            _ => 2,
        };
        if is_luma {
            if xs + ys > 0 {
                s += 3;
            }
            s += if sb_width == 2 {
                if scan_idx == SCAN_DIAG { 9 } else { 15 }
            } else {
                21
            };
        } else {
            s += if sb_width == 2 { 9 } else { 12 };
        }
    }
    if is_luma { s as usize } else { 27 + s as usize }
}

#[inline(always)]
fn decode_last_prefix(
    dec: &mut BinDecoder<'_>,
    ctx: &mut [CtxModel; 18],
    log2_ts: u32,
    is_luma: bool,
) -> u32 {
    let (ctx_offset, ctx_shift) = if is_luma {
        (3 * (log2_ts - 2) + ((log2_ts - 1) >> 2), (log2_ts + 1) >> 2)
    } else {
        (15, log2_ts - 2)
    };
    static GROUP_IDX: [u32; 32] = [
        0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9,
        9, 9,
    ];
    let size = 1u32 << log2_ts;
    let max_group = GROUP_IDX[(size - 1) as usize];
    let mut group = 0u32;
    while group < max_group {
        let ci = (ctx_offset + (group >> ctx_shift)) as usize;
        let b = dec.decode_bin(&mut ctx[ci]);
        if b == 0 {
            break;
        }
        group += 1;
    }
    group
}

#[inline(always)]
fn decode_egk_bypass(dec: &mut BinDecoder<'_>, k: u32) -> u32 {
    let mut prefix = 0u32;
    while prefix < 31 && dec.decode_bypass() != 0 {
        prefix += 1;
    }
    if prefix == 31 || prefix + k >= 32 {
        return 0;
    }
    let suffix = dec.decode_bypass_bits(prefix + k);
    (((1u32 << prefix) - 1) << k).wrapping_add(suffix)
}

#[inline(always)]
fn decode_limited_egk_bypass(dec: &mut BinDecoder<'_>, rice_param: u32, bit_depth: u8) -> u32 {
    let log2_transform_range = 15u32.max(u32::from(bit_depth) + 6);
    let max_prefix_extension = 28u32.saturating_sub(log2_transform_range);
    let mut extension = 0u32;
    while extension < max_prefix_extension && dec.decode_bypass() != 0 {
        extension += 1;
    }

    let escape_length = if extension == max_prefix_extension {
        // At the limit there is no terminating zero; a fixed transform-range
        // suffix follows the all-ones extension (§9.3.3.4).
        log2_transform_range
    } else {
        extension + rice_param
    };
    if extension >= 32 || rice_param >= 32 || escape_length > 32 {
        return 0;
    }
    let base = ((1u32 << extension) - 1)
        .checked_shl(rice_param)
        .unwrap_or(0);
    base.wrapping_add(dec.decode_bypass_bits(escape_length))
}

#[inline(always)]
fn decode_remaining(
    dec: &mut BinDecoder<'_>,
    rice: u32,
    extended_precision: bool,
    bit_depth: u8,
) -> u32 {
    // Nearly every code is short enough to come out of one bypass division.
    if !extended_precision && let Some(value) = dec.decode_short_remaining(rice) {
        return value;
    }
    let (after, value) = decode_long_remaining(*dec, rice, extended_precision, bit_depth);
    *dec = after;
    value
}

/// `coeff_abs_level_remaining` one bin at a time: long escape codes and the
/// limited EGk of extended_precision_processing_flag.
///
/// Out of line, so it takes the engine by value and returns it: a reference
/// would keep the caller's engine in memory (see [`BinDecoder`]).
#[cold]
#[inline(never)]
fn decode_long_remaining<'a>(
    mut bins: BinDecoder<'a>,
    rice: u32,
    extended_precision: bool,
    bit_depth: u8,
) -> (BinDecoder<'a>, u32) {
    let dec = &mut bins;
    // The TR prefix has at most four one-bins. Quotients 0..3 carry a fixed
    // Rice suffix; the all-ones prefix enters EG(k+1), or limited EG(k+1) when
    // extended_precision_processing_flag is enabled (§9.3.3.11).
    let mut quotient = 0u32;
    while quotient < 4 && dec.decode_bypass() != 0 {
        quotient += 1;
    }
    if quotient < 4 {
        let value = (quotient << rice).wrapping_add(dec.decode_bypass_bits(rice));
        return (bins, value);
    }

    let suffix = if extended_precision {
        decode_limited_egk_bypass(dec, rice + 1, bit_depth)
    } else {
        decode_egk_bypass(dec, rice + 1)
    };
    (bins, (4u32 << rice).wrapping_add(suffix))
}

static MIN_GROUP: [u32; 10] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24];

/// Decode residual coefficients for one TU. Returns row-major levels (n×n i32).
#[allow(clippy::too_many_arguments)]
/// RExt residual-coding controls (§7.4.3.2.2 flags exercised by SCC streams).
pub(crate) struct RextResidual {
    /// persistent_rice_adaptation_enabled_flag: init each sub-block's Rice
    /// parameter from ContextSet::stat_coeff (§9.3.3.13).
    pub(crate) persistent_rice: bool,
    /// transform_skip_context_enabled_flag: single dedicated sig-coeff context
    /// for transform-skip / transquant-bypass blocks (§9.3.4.2.5).
    pub(crate) transform_skip_context: bool,
    /// explicit_rdpcm_enabled_flag and whether this TU is in an inter
    /// (non-intra-predicted) CU, gating the explicit_rdpcm syntax (§7.3.8.11).
    pub(crate) explicit_rdpcm: bool,
    /// The implicit-RDPCM SPS flag is enabled and this intra TU uses horizontal
    /// or vertical prediction. It becomes active only when transform skip is set.
    pub(crate) implicit_rdpcm: bool,
    /// cabac_bypass_alignment_enabled_flag: align the arithmetic range before
    /// coefficient signs/remaining levels whenever escapeDataPresent is true.
    pub(crate) bypass_alignment: bool,
    /// extended_precision_processing_flag selects limited EGk for coefficient
    /// remaining escape suffixes. `bit_depth` is the active component depth.
    pub(crate) extended_precision: bool,
    pub(crate) bit_depth: u8,
    pub(crate) is_inter: bool,
}

/// Explicit RDPCM outcome for the TU: None, or Some(dir) with 0=horizontal,
/// 1=vertical residual DPCM.
pub(crate) type RdpcmDir = Option<u8>;

/// Parsed residual levels of one transform block (up to 32×32, row-major),
/// reused for every block.
///
/// [`residual_coding`] only writes levels inside coded 4×4 groups, so the
/// scratch remembers which groups the previous block wrote and clears just
/// those for the next one instead of the whole block.
pub(crate) struct CoeffScratch {
    levels: Box<[i32; 1024]>,
    /// log2 size of the block the levels belong to.
    log2_size: u32,
    /// Groups of that block that may hold nonzero levels: bit `gx + gy * (size / 4)`.
    coded_groups: u64,
}

impl CoeffScratch {
    /// `levels` must be all zero.
    pub(crate) fn new(levels: Box<[i32; 1024]>) -> Self {
        Self {
            levels,
            log2_size: 2,
            coded_groups: 0,
        }
    }

    /// Zero the levels of the previous block and start one of `1 << log2_size`
    /// samples a side.
    #[inline]
    fn begin_block(&mut self, log2_size: u32) {
        let n = 1usize << self.log2_size;
        let groups = n / 4;
        let mut coded = std::mem::take(&mut self.coded_groups);
        self.log2_size = log2_size;
        if coded.count_ones() as usize * 4 > groups * groups {
            self.levels[..n * n].fill(0);
            return;
        }
        while coded != 0 {
            let group = coded.trailing_zeros() as usize;
            coded &= coded - 1;
            let base = (group / groups) * 4 * n + (group % groups) * 4;
            for row in 0..4 {
                self.levels[base + row * n..][..4].fill(0);
            }
        }
    }

    /// Append the levels of the current block's coded groups to `out`: sixteen
    /// per group in raster order, groups in ascending bit order. Together with
    /// the group mask [`residual_coding`] returned this is the whole block, and
    /// [`CoeffScratch::import_groups`] rebuilds it in another scratch.
    #[inline]
    pub(crate) fn export_groups(&self, out: &mut Vec<i32>) {
        let n = 1usize << self.log2_size;
        if n == 4 {
            if self.coded_groups != 0 {
                out.extend_from_slice(&self.levels[..16]);
            }
            return;
        }
        let groups = n / 4;
        let mut coded = self.coded_groups;
        out.reserve(coded.count_ones() as usize * 16);
        while coded != 0 {
            let group = coded.trailing_zeros() as usize;
            coded &= coded - 1;
            let base = (group / groups) * 4 * n + (group % groups) * 4;
            for row in 0..4 {
                out.extend_from_slice(&self.levels[base + row * n..][..4]);
            }
        }
    }

    /// Start a block of `1 << log2_size` samples a side holding the groups
    /// that [`CoeffScratch::export_groups`] wrote for `coded_groups`. Returns
    /// how many levels of `src` the block used.
    #[inline]
    pub(crate) fn import_groups(
        &mut self,
        log2_size: u32,
        coded_groups: u64,
        src: &[i32],
    ) -> usize {
        self.begin_block(log2_size);
        self.coded_groups = coded_groups;
        let n = 1usize << log2_size;
        let groups = n / 4;
        let used = coded_groups.count_ones() as usize * 16;
        let mut src = &src[..used];
        let mut coded = coded_groups;
        while coded != 0 {
            let group = coded.trailing_zeros() as usize;
            coded &= coded - 1;
            let base = (group / groups) * 4 * n + (group % groups) * 4;
            for row in 0..4 {
                let (levels, rest) = src.split_at(4);
                self.levels[base + row * n..][..4].copy_from_slice(levels);
                src = rest;
            }
        }
        used
    }
}

impl std::ops::Deref for CoeffScratch {
    type Target = [i32];

    #[inline]
    fn deref(&self) -> &[i32] {
        &self.levels[..]
    }
}

/// Decode `residual_coding()` (§7.3.8.11) for one transform block into
/// `scratch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_coding(
    dec: &mut CabacDecoder<'_>,
    ctx: &mut ContextSet,
    scan_tables: &ResidualScanTables,
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip_ctx: Option<usize>, // Some(ctx_idx) if transform_skip allowed (TU≤4)
    transquant_bypass: bool,
    rext: &RextResidual,
    scratch: &mut CoeffScratch,
) -> (bool, usize, u64, i32, RdpcmDir) {
    #[cfg(all(
        feature = "sse",
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "lzcnt")
    ))]
    if std::is_x86_feature_detected!("lzcnt") {
        // SAFETY: the processor has LZCNT.
        return unsafe {
            residual_coding_lzcnt(
                dec,
                ctx,
                scan_tables,
                log2_ts,
                is_luma,
                scan_idx,
                sign_data_hiding,
                transform_skip_ctx,
                transquant_bypass,
                rext,
                scratch,
            )
        };
    }
    residual_coding_detached(
        dec,
        ctx,
        scan_tables,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        transform_skip_ctx,
        transquant_bypass,
        rext,
        scratch,
    )
}

/// [`residual_coding`] compiled with LZCNT.
///
/// The x86 baseline counts leading zeros with BSR, which is several times
/// slower than LZCNT on AMD processors, and a block counts them for every
/// context-coded bin and every `coeff_abs_level_remaining`. On an EPYC 7R13
/// this version decodes high-bitrate intra pictures 6% faster.
#[cfg(all(
    feature = "sse",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "lzcnt")
))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "lzcnt")]
fn residual_coding_lzcnt(
    dec: &mut CabacDecoder<'_>,
    ctx: &mut ContextSet,
    scan_tables: &ResidualScanTables,
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip_ctx: Option<usize>,
    transquant_bypass: bool,
    rext: &RextResidual,
    scratch: &mut CoeffScratch,
) -> (bool, usize, u64, i32, RdpcmDir) {
    residual_coding_detached(
        dec,
        ctx,
        scan_tables,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        transform_skip_ctx,
        transquant_bypass,
        rext,
        scratch,
    )
}

/// [`residual_coding`], inlined into each version of it.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn residual_coding_detached(
    dec: &mut CabacDecoder<'_>,
    ctx: &mut ContextSet,
    scan_tables: &ResidualScanTables,
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip_ctx: Option<usize>,
    transquant_bypass: bool,
    rext: &RextResidual,
    scratch: &mut CoeffScratch,
) -> (bool, usize, u64, i32, RdpcmDir) {
    // The engine is detached for the whole block, so that its registers stay
    // out of memory between bins (see [`BinDecoder`]).
    let mut bins = dec.detach();
    let block = residual_coding_bins(
        &mut bins,
        ctx,
        scan_tables,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        transform_skip_ctx,
        transquant_bypass,
        rext,
        scratch,
    );
    let at = bins.position();
    dec.resume(at);
    block
}

/// Bit j denotes the j-th significant coefficient in decoding order.
/// Return the first greater1 position and the positions with a remaining
/// level (§7.3.8.11). The first greater1 needs a remainder only if greater2
/// is set. After the first eight coefficients every level has a remainder.
#[inline(always)]
fn coeff_level_masks(greater1: u16, greater2: bool) -> (u16, u16) {
    let first = greater1 & greater1.wrapping_neg();
    let remaining = if greater2 { greater1 } else { greater1 ^ first };
    (first, remaining | 0xff00)
}

/// [`residual_coding`] on a detached engine. Inlined into it, so that the
/// engine is a local of the one function that decodes the block's bins.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn residual_coding_bins(
    dec: &mut BinDecoder<'_>,
    ctx: &mut ContextSet,
    scan_tables: &ResidualScanTables,
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip_ctx: Option<usize>, // Some(ctx_idx) if transform_skip allowed (TU≤4)
    transquant_bypass: bool,
    rext: &RextResidual,
    scratch: &mut CoeffScratch,
) -> (bool, usize, u64, i32, RdpcmDir) {
    let n = 1usize << log2_ts;
    scratch.begin_block(log2_ts);
    let CoeffScratch {
        levels: coeffs,
        coded_groups: written_groups,
        ..
    } = scratch;
    let coeffs = &mut coeffs[..n * n];
    let mut max_x = 0usize;
    let mut max_abs_level = 0i32;

    // transform_skip_flag
    let mut transform_skip = false;
    if let Some(_ci) = transform_skip_ctx
        && !transquant_bypass
    {
        let idx = if is_luma { 0 } else { 1 };
        transform_skip = dec.decode_bin(&mut ctx.transform_skip_flag[idx]) != 0;
    }

    // explicit_rdpcm_flag / dir (§7.3.8.11): inter TUs with transform skip or
    // transquant bypass, when the SPS enables explicit RDPCM.
    let mut rdpcm: RdpcmDir = None;
    if rext.explicit_rdpcm && rext.is_inter && (transform_skip || transquant_bypass) {
        let ci = if is_luma { 0 } else { 1 };
        if dec.decode_bin(&mut ctx.explicit_rdpcm_flag[ci]) != 0 {
            let dir = dec.decode_bin(&mut ctx.explicit_rdpcm_dir[ci]);
            rdpcm = Some(dir);
        }
    }

    // last_sig_coeff position
    let xp = decode_last_prefix(dec, &mut ctx.last_sig_coeff_x_prefix, log2_ts, is_luma);
    let yp = decode_last_prefix(dec, &mut ctx.last_sig_coeff_y_prefix, log2_ts, is_luma);
    let read_suffix = |dec: &mut BinDecoder<'_>, g: u32| -> u32 {
        let bits = g.saturating_sub(2) / 2;
        dec.decode_bypass_bits(bits)
    };
    let xs = read_suffix(dec, xp);
    let ys = read_suffix(dec, yp);
    let mut last_x = (MIN_GROUP[xp as usize] + xs) as usize;
    let mut last_y = (MIN_GROUP[yp as usize] + ys) as usize;
    if scan_idx == SCAN_VERT {
        std::mem::swap(&mut last_x, &mut last_y);
    }
    // Scan tables
    let sb_w = (n / 4).max(1);
    let pos_table = scan_tables.table(4, scan_idx); // within 4×4 sub-block
    let pos_scan = pos_table.order();
    let sig_ctx_table = scan_tables.sig_ctx_table(log2_ts, scan_idx, is_luma);
    // §9.3.4.2.5 uses one dedicated sig-coeff context for TS/TQB blocks
    // when transform_skip_context_enabled_flag is set.
    let forced_sig_ctx = if rext.transform_skip_context && (transform_skip || transquant_bypass) {
        Some(if is_luma { &[42u8; 16] } else { &[43u8; 16] })
    } else {
        None
    };

    // When intra coefficients fit in the first group, its position is
    // independent of the scan and no group grid lookup is needed.
    let single_group = !rext.is_inter && (last_x | last_y) < 4;
    let sb_scan: &[(usize, usize)] = if single_group {
        &[(0, 0)]
    } else {
        let sb_table = scan_tables.table(sb_w, scan_idx);
        let last_sb = sb_table.index(last_x >> 2, last_y >> 2);
        &sb_table.order()[..=last_sb]
    };
    let last_sb = sb_scan.len() - 1;
    let last_in_sb = pos_table.index(last_x & 3, last_y & 3);

    // Coded-sub-block flags fit in one u64 (the grid is at most 8×8).
    let mut csbf = 0u64;
    let mut c1_carry = 1i32; // greater1 ctx carried across sub-blocks
    let mut first_subblock = true;

    for (i, &(sbx, sby)) in sb_scan.iter().enumerate().rev() {
        let sb_grid = sbx + sby * sb_w;
        let right = if sbx + 1 < sb_w {
            ((csbf >> (sb_grid + 1)) & 1) as u8
        } else {
            0
        };
        let below = if sby + 1 < sb_w {
            ((csbf >> (sb_grid + sb_w)) & 1) as u8
        } else {
            0
        };
        let prev_csbf = (right & 1) | ((below & 1) << 1);

        // coded_sub_block_flag
        let infer_dc = i < last_sb && i > 0;
        let coded = if infer_dc {
            let ctx_inc = ((right | below) & 1) as usize;
            let cg = if is_luma { ctx_inc } else { 2 + ctx_inc };
            dec.decode_bin(&mut ctx.coded_sub_block_flag[cg]) != 0
        } else {
            i == 0 || i == last_sb
        };
        csbf |= (coded as u64) << sb_grid;
        if !coded {
            continue;
        }
        *written_groups = csbf;

        // Decode flags from high to low so each bit ends up at its scan
        // position. The last coefficient is already known to be significant.
        let (flag_count, mut sig_mask) = if i == last_sb {
            (last_in_sb, 1u16)
        } else {
            (16, 0u16)
        };
        if flag_count != 0 {
            let sig_ctx =
                forced_sig_ctx.unwrap_or_else(|| sig_ctx_table.subblock(sb_grid, prev_csbf));
            if flag_count > 1 {
                // Positions next to each other in the scan mostly share a
                // context. It is held as a run until the scan moves on to
                // another one, so that bins of one context do not wait on
                // each other through the context set.
                let mut current = usize::from(sig_ctx[flag_count - 1]);
                let mut run = ContextRun::of(ctx.sig_coeff_flag[current]);
                for &ci in sig_ctx[1..flag_count].iter().rev() {
                    let ci = usize::from(ci);
                    if ci != current {
                        ctx.sig_coeff_flag[current] = run.model();
                        current = ci;
                        run = ContextRun::of(ctx.sig_coeff_flag[current]);
                    }
                    let significant = dec.decode_run_bin(&mut run);
                    sig_mask = (sig_mask << 1) | u16::from(significant);
                }
                ctx.sig_coeff_flag[current] = run.model();
            }
            let dc_significant = (infer_dc && sig_mask == 0)
                || dec.decode_bin(&mut ctx.sig_coeff_flag[usize::from(sig_ctx[0])]) != 0;
            sig_mask = (sig_mask << 1) | u16::from(dc_significant);
        }
        if sig_mask == 0 {
            continue;
        }
        let sig_len = sig_mask.count_ones() as usize;
        let last_sig_pos = u16::BITS - 1 - sig_mask.leading_zeros();
        let first_sig_pos = sig_mask.trailing_zeros();
        // ── greater1 ──
        let mut ctx_set: i32 = if i == 0 || !is_luma { 0 } else { 2 };
        if !first_subblock && c1_carry == 0 {
            ctx_set += 1;
        }
        first_subblock = false;
        let chroma_off = if is_luma { 0 } else { 16 };
        let mut gr1_mask = 0u16;
        let n_gr1 = sig_len.min(8);
        // greater1Ctx (§9.3.4.2.6) is 1, 2, 3, 3, ... up to the first set flag
        // and 0 from then on, so that flag's position alone decides the
        // context of every other flag. Up to it, the context of a flag does
        // not wait for the flag before it.
        let g1_base = (ctx_set * 4) as usize + chroma_off;
        let g1_ctx = &mut ctx.coeff_abs_level_greater1[g1_base..g1_base + 4];
        let mut c1 = 1usize;
        let mut decoded = 0usize;
        while decoded < n_gr1 {
            let greater1 = dec.decode_bin(&mut g1_ctx[c1]) != 0;
            decoded += 1;
            if greater1 {
                gr1_mask = 1 << (decoded - 1);
                c1 = 0;
                break;
            }
            c1 = (c1 + 1).min(3);
        }
        // The flags after it are a run of context 0.
        if decoded < n_gr1 {
            let mut run = ContextRun::of(g1_ctx[0]);
            for j in decoded..n_gr1 {
                gr1_mask |= u16::from(dec.decode_run_bin(&mut run)) << j;
            }
            g1_ctx[0] = run.model();
        }
        c1_carry = c1 as i32;
        // ── greater2 (only on first greater1 coeff) ──
        let gr2 = if gr1_mask != 0 {
            let ci = ctx_set as usize + if is_luma { 0 } else { 4 };
            dec.decode_bin(&mut ctx.coeff_abs_level_greater2[ci]) != 0
        } else {
            false
        };

        // Align before the signs if any coefficient has a remaining level.
        let (first_gr1, mut remaining) = coeff_level_masks(gr1_mask, gr2);
        if rext.bypass_alignment && (sig_len > 8 || remaining & 0xff != 0) {
            dec.align_bypass();
        }

        // ── sign hiding decision ──
        // Sign-data hiding is disabled for every residual-DPCM block. With
        // explicit RDPCM this depends on the decoded flag; with implicit RDPCM
        // it depends on transform skip plus the horizontal/vertical intra mode.
        // Leaving it enabled consumes one fewer bypass sign and silently shifts
        // the arithmetic offset before coeff_abs_level_remaining.
        let rdpcm_active = rdpcm.is_some() || (transform_skip && rext.implicit_rdpcm);
        let sign_hidden = sign_data_hiding
            && last_sig_pos - first_sig_pos > 3
            && !transquant_bypass
            && !rdpcm_active;

        // The hidden sign is always the final (lowest-scan-position) entry, so
        // all coded signs form one contiguous bypass run. Consume them in
        // stream order from the top bit. Hiding requires two distinct
        // significant positions, so there is always at least one coded sign.
        let sign_count = sig_len as u32 - u32::from(sign_hidden);
        debug_assert!((1..=16).contains(&sign_count));
        let mut signs = dec.decode_bypass_run(sign_count) << (u32::BITS - sign_count);
        // ── coeff_abs_level_remaining + assemble ──
        // §9.3.3.13: with persistent Rice adaptation the sub-block's initial
        // Rice parameter comes from StatCoeff[sbType], and the first coded
        // remaining value in the sub-block updates that statistic.
        let sb_type = (2 * usize::from(is_luma)) + usize::from(transform_skip || transquant_bypass);
        let mut rice = if rext.persistent_rice {
            u32::from(ctx.stat_coeff[sb_type] >> 2)
        } else {
            0
        };
        let mut first_rem_in_sb = true;
        let mut abs_parity = 0i32;
        let coeff_base = 4 * (sby * n + sbx);
        for j in 0..sig_len {
            let pos = u16::BITS - 1 - sig_mask.leading_zeros();
            sig_mask ^= 1 << pos;
            let g1 = ((gr1_mask >> j) & 1) as i32;
            let mut level = 1 + g1;
            if remaining & 1 != 0 {
                // At the first greater1 position the remaining flag
                // already implies greater2.
                level += ((first_gr1 >> j) & 1) as i32;
                let rem = decode_remaining(dec, rice, rext.extended_precision, rext.bit_depth);
                if rext.persistent_rice && first_rem_in_sb {
                    first_rem_in_sb = false;
                    let stat = &mut ctx.stat_coeff[sb_type];
                    if rem >= (3u32 << (*stat >> 2)) {
                        *stat += 1;
                    } else if 2 * rem < (1u32 << (*stat >> 2)) && *stat > 0 {
                        *stat -= 1;
                    }
                }
                // Rice parameter adaptation happens only when a remaining value
                // is actually decoded (§9.3.3.2). Persistent-rice removes the
                // cap of 4.
                level += rem as i32;
                if level > (3 << rice) {
                    rice = if rext.persistent_rice {
                        rice + 1
                    } else {
                        (rice + 1).min(4)
                    };
                }
            }
            remaining >>= 1;
            max_abs_level = max_abs_level.max(level);

            let (px, py) = pos_scan[pos as usize];
            let coeff_index = coeff_base + py * n + px;
            let xc = 4 * sbx + px;
            let negative = (signs as i32) < 0;
            signs <<= 1;
            coeffs[coeff_index] = if negative { -level } else { level };
            max_x = max_x.max(xc);
            abs_parity ^= level & 1;
        }

        // Resolve hidden sign by parity.
        if sign_hidden {
            let (px, py) = pos_scan[first_sig_pos as usize];
            let coeff_index = coeff_base + py * n + px;
            let coeff = &mut coeffs[coeff_index];
            *coeff = if abs_parity != 0 {
                -coeff.abs()
            } else {
                coeff.abs()
            };
        }
    }

    (transform_skip, max_x, csbf, max_abs_level, rdpcm)
}

#[cfg(test)]
mod tests {
    use super::{CoeffScratch, coeff_level_masks};

    #[test]
    fn remaining_mask_matches_base_level_thresholds() {
        for greater1 in 0u16..=255 {
            for greater2 in [false, true] {
                if greater1 == 0 && greater2 {
                    continue;
                }
                let (first, remaining) = coeff_level_masks(greater1, greater2);
                for j in 0..16 {
                    let has_gr2 = j == greater1.trailing_zeros();
                    let base = 1 + ((greater1 >> j) & 1) + u16::from(has_gr2 && greater2);
                    let threshold = if j >= 8 {
                        1
                    } else if has_gr2 {
                        3
                    } else {
                        2
                    };
                    assert_eq!(first & (1 << j) != 0, has_gr2);
                    assert_eq!(remaining & (1 << j) != 0, base == threshold);
                }
            }
        }
    }

    /// However the previous block was marked, the next one starts all zero.
    #[test]
    fn coeff_scratch_clears_what_the_previous_block_wrote() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut scratch = CoeffScratch::new(Box::new([0; 1024]));
        for round in 0..2000 {
            let log2_size = 2 + (next() % 4) as u32;
            let n = 1usize << log2_size;
            let groups = n / 4;
            scratch.begin_block(log2_size);
            assert!(scratch.iter().all(|&level| level == 0), "round {round}");

            // Write like residual_coding: only inside groups marked coded,
            // from none of them to all of them.
            let density = next() % 5;
            for group in 0..groups * groups {
                if next() % 4 >= density {
                    continue;
                }
                scratch.coded_groups |= 1 << group;
                let base = (group / groups) * 4 * n + (group % groups) * 4;
                for pos in 0..16 {
                    scratch.levels[base + (pos / 4) * n + pos % 4] = next() as i32 | 1;
                }
            }
        }
    }

    #[test]
    fn exported_groups_rebuild_the_block_in_another_scratch() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut source = CoeffScratch::new(Box::new([0; 1024]));
        let mut copy = CoeffScratch::new(Box::new([0; 1024]));
        let mut wire = Vec::new();
        for round in 0..2000 {
            let log2_size = 2 + (next() % 4) as u32;
            let n = 1usize << log2_size;
            let groups = n / 4;
            source.begin_block(log2_size);
            let density = next() % 5;
            for group in 0..groups * groups {
                if next() % 4 >= density {
                    continue;
                }
                source.coded_groups |= 1 << group;
                let base = (group / groups) * 4 * n + (group % groups) * 4;
                for pos in 0..16 {
                    // Zero levels inside a coded group are the common case.
                    let level = if next() % 3 == 0 { 0 } else { next() as i32 };
                    source.levels[base + (pos / 4) * n + pos % 4] = level;
                }
            }

            // Several blocks share one buffer, as they do in a batch.
            let start = wire.len();
            source.export_groups(&mut wire);
            let coded_groups = source.coded_groups;
            assert_eq!(wire.len() - start, coded_groups.count_ones() as usize * 16);
            let used = copy.import_groups(log2_size, coded_groups, &wire[start..]);
            assert_eq!(used, wire.len() - start, "round {round}");
            assert_eq!(&copy[..], &source[..], "round {round}");
            if wire.len() > 4096 {
                wire.clear();
            }
        }
    }
}
