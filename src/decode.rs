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
use crate::cabac::CabacDecoder;
use crate::cabac::{ContextSet, IntraModeContexts};
use crate::cabac::{SCAN_DIAG, SCAN_HORIZ, SCAN_VERT, residual_coding};
use crate::config::{Pps, ScalingList, Sps};
use crate::error::DecodeError;
use crate::exec::ExecContext;
use crate::fast_divide::FastDivU32;
use crate::fmt::BitDepth;
use crate::inter::{MotionInfo, RefFramePlanes};
use crate::intra;
use crate::plane::{BlockMut, Plane};
use crate::transform;
use crate::yuv::YuvPlanes;
use std::sync::Arc;

mod parallel_slices;
mod parallel_tiles;
mod segment_wavefront;
mod split;

pub(crate) use parallel_slices::{SliceSegment, may_decode_segments_in_parallel};

const MODE_PLANAR: u8 = 0;
const MODE_DC: u8 = 1;

/// Minimum total CTB count before the WPP wavefront is worth its fixed costs.
/// Below this the serial per-row decode is faster (spawn/coordination overhead
/// and the diagonal ramp dominate). ~64 CTBs ≈ a 512×512 picture at 64×64 CTBs.
const WAVEFRONT_MIN_CTBS: usize = 64;

/// Avoid waking workers for small pictures, where filter dispatch can cost
/// more than running the same kernels over a single band.
const PARALLEL_FILTER_MIN_LUMA_SAMPLES: usize = 256 * 1024;

fn box_array<T: Clone, const N: usize>(value: T) -> Box<[T; N]> {
    vec![value; N]
        .into_boxed_slice()
        .try_into()
        .ok()
        .expect("boxed slice length matches the array length")
}

#[inline(always)]
fn sort3_u8(mut v: [u8; 3]) -> [u8; 3] {
    if v[1] < v[0] {
        v.swap(0, 1);
    }
    if v[2] < v[1] {
        v.swap(1, 2);
    }
    if v[1] < v[0] {
        v.swap(0, 1);
    }
    v
}

#[derive(Clone, Copy, Default)]
struct SaoCtb {
    type_idx: [u8; 3], // 0=off,1=band,2=edge
    offsets: [[i32; 4]; 3],
    band_pos: [u8; 3],
    eo_class: [u8; 3],
}

#[inline]
fn sao_offset_abs_max(bit_depth: u8) -> i32 {
    (1i32 << (bit_depth.min(10) - 5)) - 1
}

#[inline]
fn sao_offset_scale_is_valid(bit_depth: u8, log2_scale: u32) -> bool {
    log2_scale <= u32::from(bit_depth.saturating_sub(10))
}

#[inline]
fn scale_sao_offsets(offsets: &mut [i32; 4], log2_scale: u32) {
    for offset in offsets {
        *offset <<= log2_scale;
    }
}

/// Per-slice deblocking parameters, captured for each independent slice so the
/// single post-picture deblocking pass can apply the correct values per edge
/// (§7.4.7.1, §8.7.2). Slice indices start at 1; owner 0 aliases slice 1
/// until a second independent slice makes explicit ownership necessary.
#[derive(Clone, Copy, Default)]
pub(crate) struct SliceDeblock {
    pub(crate) disabled: bool,
    pub(crate) beta_offset_div2: i32,
    pub(crate) tc_offset_div2: i32,
}

pub(crate) struct FullDecoder<'cab> {
    cab: CabacDecoder<'cab>,
    ctx: ContextSet,
    ictx: IntraModeContexts,
    /// Palette-mode contexts and the persistent predictor table (reset per slice
    /// / tile / WPP row).
    pctx: crate::cabac::PaletteContexts,
    palette_predictor: crate::palette::PalettePredictor,
    sps: Sps,
    pps: Pps,
    exec: ExecContext,

    // Reconstruction planes (coded dimensions, CTB-aligned).
    y: crate::plane::Plane<u16>,
    cb: crate::plane::Plane<u16>,
    cr: crate::plane::Plane<u16>,
    w: usize,  // coded luma width
    h: usize,  // coded luma height
    cw: usize, // chroma width
    ch: usize, // chroma height
    sub_w: usize,
    sub_h: usize,
    sub_w_div: FastDivU32,
    sub_h_div: FastDivU32,
    bd: u8,
    bd_c: u8,

    log2_ctb: u32,
    log2_min_cb: u32,
    log2_min_tb: u32,
    log2_max_tb: u32,
    max_trafo_depth_intra: u32,

    // Per-4×4-luma intra mode and "decoded" availability.
    mode_y: crate::plane::Plane<u8>,
    decoded: crate::plane::Plane<bool>, // per 4×4 luma block
    tqb: crate::plane::Plane<bool>,     // per 4×4 luma block: cu_transquant_bypass_flag (lossless)
    pcm: crate::plane::Plane<bool>,     // per 4×4 luma block: pcm_flag (I_PCM CU)
    /// Per-4×4-luma deblock edge flags. `edge_v[g]` is set when a TU/PU/CU
    /// vertical boundary lies on the left side of the 4×4 block at `g`;
    /// `edge_h[g]` likewise for a horizontal boundary on its top side. Only
    /// edges on the 8×8 sample grid are ever filtered (§8.7.2).
    edge_v: crate::plane::Plane<bool>,
    edge_h: crate::plane::Plane<bool>,
    /// Per-4×4-luma boundary-strength for the left (`bs_v`) and top (`bs_h`)
    /// edge of each block. For an all-intra picture this is 2 at a real
    /// TU/PU/CU boundary and 0 elsewhere (§8.7.2.4).
    bs_v: crate::plane::Plane<u8>,
    bs_h: crate::plane::Plane<u8>,
    /// Per-4×4: the block's TU carries nonzero *luma* coefficients (§8.7.2.4
    /// coefficient condition, luma cbf only — mirrors de265 tu_info NONZERO).
    nz_coeff: crate::plane::Plane<bool>,
    /// Per-4×4: a transform-block boundary runs along this cell's left/top edge.
    /// Distinct from `edge_v`/`edge_h`, which also carry prediction edges: the
    /// coefficient BS-1 condition applies only at transform edges.
    tu_edge_v: crate::plane::Plane<bool>,
    tu_edge_h: crate::plane::Plane<bool>,
    /// Per-4×4 prediction-unit boundary flags. Inter PU edges that are not also
    /// TU edges still get a boundary-strength evaluation (§8.7.2.4); marking them
    /// separately lets `finalize_coeff_bs` cover PU-only edges.
    pu_edge_v: crate::plane::Plane<bool>,
    pu_edge_h: crate::plane::Plane<bool>,
    /// Per-4×4-luma slice index, used to gate cross-slice filtering when
    /// `loop_filter_across_slices` is disabled.
    slice_idx: crate::plane::Plane<u16>,
    /// Current slice index being decoded (incremented per independent segment).
    cur_slice_idx: u16,
    /// While the slices of the picture are decoded in parallel: the CTBs of
    /// the slice this decoder is on, as a range of tile-scan addresses. Its
    /// decoding stops at the end of the range, and a block is in the current
    /// slice if its CTB is in the range; the owner map is not consulted then,
    /// as the decoders of other slices are writing it.
    own_ctbs: Option<(usize, usize)>,
    /// slice_loop_filter_across_slices_enabled_flag per slice index. Index 0 is
    /// unused (slice indices start at 1); grows as slices are decoded so a
    /// boundary can consult the flag of the slice that owns it (§8.7.1).
    slice_lf_across: Vec<bool>,
    /// Per-slice-index deblocking parameters (disabled flag, beta/tC offsets,
    /// Cb/Cr QP offsets). Deblocking runs once over the whole picture after all
    /// slices are decoded, but each edge must use the parameters of the slice
    /// that owns the q-side sample (§8.7.2), not a single global copy. Indexed
    /// by slice_idx like `slice_lf_across`; index 0 is unused.
    slice_deblock: Vec<SliceDeblock>,
    cu_tqb: bool, // current CU's cu_transquant_bypass_flag
    /// For the current intra CU, whether each coded intra_chroma_pred_mode
    /// syntax value was 4 (derived mode). ACT syntax is TU-local and its
    /// presence condition depends on these raw syntax values, not on the
    /// resolved directional mode.
    cu_chroma_dm: [bool; 4],
    /// Whether the current intra CU uses PART_NxN. Needed by the exact
    /// tu_residual_act_flag presence condition in transform_unit().
    cu_intra_nxn: bool,
    /// Current intra CU's chroma prediction modes. One per PU: index 0 for
    /// 2Nx2N (or 4:2:0/4:2:2 NxN, where a single mode covers the CU), indices
    /// 0..3 for a 4:4:4 NxN CU whose four PUs each code their own
    /// intra_chroma_pred_mode (§7.3.8.5, ChromaArrayType==3).
    cu_chroma_modes: [u8; 4],
    /// Origin and PU size of the current intra CU, for selecting the chroma
    /// mode of a TU by position within the CU.
    cu_intra_x0: usize,
    cu_intra_y0: usize,
    cu_intra_pu: usize,
    /// Explicit RDPCM direction parsed for the TU being reconstructed
    /// (§7.3.8.11); consumed by the residual materialization below.
    cur_tu_rdpcm: Option<u8>,
    grid_w: usize, // ceil(w/4), one entry for every covered 4×4 luma grid cell
    #[allow(dead_code)]
    grid_h: usize, // ceil(h/4)
    ct_depth: crate::plane::Plane<u8>, // per 4×4, coding-tree depth (for split_cu_flag ctx)

    // QP tracking
    slice_qp: i32,
    qp_y_prev: i32,
    qp_y_map: crate::plane::Plane<i16>, // per 4×4 luma (QpY ∈ -QpBdOffsetY..=51, fits i16)
    cu_qp_delta_val: i32,
    is_cu_qp_delta_coded: bool,
    /// cu_chroma_qp_offset state (range-extension): whether coded for the current
    /// quantization group, and the resolved (cb, cr) offsets applied.
    is_cu_chroma_qp_offset_coded: bool,
    cu_chroma_qp_offset_cb: i32,
    cu_chroma_qp_offset_cr: i32,
    /// Slice-level gate for chroma_qp_offset() syntax. PPS list presence only
    /// makes this flag available in the slice header; it does not enable CU bins.
    cu_chroma_qp_offset_enabled: bool,
    log2_qg: u32,
    /// Minimum CU size at which the range-extension chroma-QP-offset state
    /// is reset. This depth is independent from the luma delta-QP group size.
    log2_chroma_qp_offset: u32,
    cur_qp: i32,

    sao: crate::plane::Plane<SaoCtb>,
    ctb_cols: usize,
    ctb_rows: usize,
    sao_luma: bool,
    sao_chroma: bool,

    /// Resolved in-picture tile geometry (§6.5.1). `None` when the PPS does not
    /// enable tiles (plain raster scan, single implicit tile).
    tiles: Option<Arc<crate::tiles::TileGrid>>,

    // Slice-level chroma QP offsets, added to the PPS offsets during chroma QP
    // derivation (§8.6.1).
    slice_cb_qp_offset: i32,
    slice_cr_qp_offset: i32,
    /// slice_act_y/cb/cr_qp_offset (§7.4.7.1), used only under ACT.
    slice_act_y_qp_offset: i32,
    slice_act_cb_qp_offset: i32,
    slice_act_cr_qp_offset: i32,

    // Effective per-slice deblocking state (PPS values unless the slice header
    // overrode them).
    deblocking_disabled: bool,
    beta_offset_div2: i32,
    tc_offset_div2: i32,

    sign_hiding: bool,

    /// The WPP entropy state of the last CTB row this decoder saved one for.
    /// A row starts from the state of the row just above it and a decoder
    /// takes its rows in order, so one is all that is ever looked up.
    wpp_snap: Option<WppSnapshot>,

    /// Luma samples of the tile that holds the CTB currently being decoded
    /// (everything when tiles are disabled). Used to reject neighbors that lie
    /// in a different tile (§6.4.1: a neighbor in a different tile is
    /// unavailable).
    cur_tile: crate::tiles::TileArea,

    /// Pre-allocated scratch memory reused every TU to avoid per-block
    /// heap allocations on the hot path (~4–6 allocs per TU eliminated).
    scratch: intra::IntraScratch,
    /// Dequantised coefficient scratch (max 32×32 = 1024 values). RExt extended
    /// precision can require up to ±2^(BitDepth+6), so storage remains i32.
    deq_scratch: Box<[i32; 1024]>,
    /// Inverse-transform output scratch (max 32×32 = 1024 i32 values)
    res_scratch: Box<[i32; 1024]>,
    /// Luma residual retained across Cb/Cr decoding when RExt
    /// cross-component residual prediction is active.
    cross_comp_luma: Box<[i32; 1024]>,
    /// i16 dequant/residual scratch, used on the 8-bit-depth path (half the width).
    deq_scratch16: Box<[i16; 1024]>,
    res_scratch16: Box<[i16; 1024]>,
    /// Parsed residual levels scratch (max 32×32), reused across TUs.
    coeff_scratch: crate::cabac::CoeffScratch,
    /// Set while this decoder only parses and another one reconstructs what
    /// it records (see [`split`]).
    deferred: Option<Box<split::Deferred>>,
    /// What the slice segments of this picture reconstructed on a second
    /// thread hand on to the next such segment. Anything that writes the
    /// `decoded` or `slice_idx` maps other than this decoder's CTB decoding
    /// must call [`Self::split_maps_outdated`].
    split_retained: Option<Box<split::Retained>>,
    /// Deblocking schedules and on-demand PCM/TQB snapshots.
    deblock_scratch: crate::deblock::DeblockScratch,
    /// Cached strong_intra_smoothing (avoids env-var lookup per TU)
    strong_smoothing: bool,

    /// Current slice type (0=B, 1=P, 2=I).
    slice_type: u8,
    /// A P/B slice has started and the inter-only maps are allocated.
    may_have_inter: bool,
    /// cabac_init_flag for the current slice (swaps P/B context init tables).
    cabac_init: bool,
    /// Explicit weighted-prediction table for the current slice, when weighted
    /// prediction is enabled by the PPS for this slice type (§7.4.7.3).
    pred_weights: Option<crate::inter::PredWeightTable>,
    /// Per-4×4-luma motion field for the current picture.
    motion: crate::plane::Plane<MotionInfo>,
    /// Reference picture lists for the current slice (planes + POC).
    ref_list0: Vec<crate::dpb::RefEntry>,
    ref_list1: Vec<crate::dpb::RefEntry>,
    /// POC of the current picture.
    cur_poc: i32,
    /// Slice-level inter parameters captured from the header.
    mvd_l1_zero: bool,
    temporal_mvp: bool,
    max_num_merge_cand: usize,
    /// use_integer_mv_flag for the current independent slice. Current-picture
    /// references are integer regardless of this flag.
    use_integer_mv: bool,
    /// True while decoding an inter CU: the residual reconstruction must not
    /// re-run intra prediction (the MC prediction is already in the planes).
    cur_cu_inter: bool,
    /// curr_pic_ref: IBC is enabled for this picture (SPS+PPS both set). When
    /// true, an intra picture also decodes cu_skip/pred_mode and may carry IBC
    /// coding units referencing the current, partially-reconstructed picture.
    _curr_pic_ref_active: bool,
    /// Whether the most recently decoded PU used merge mode (for the 2Nx2N
    /// merge rqt_root_cbf inference, §7.3.8.5).
    last_pu_merge: bool,
    /// Per-4×4-luma cu_skip_flag for the skip-flag context increment (§9.3.4.2.2).
    cu_skip_map: Vec<bool>,
    /// Collocated picture selection for temporal MVP (from the slice header).
    collocated_from_l0: bool,
    collocated_ref_idx: usize,
    /// Shared decoded pictures looked up by POC from the slice's reference lists.
    ref_frames: Vec<Arc<RefFramePlanes>>,
    /// Motion-compensation scratch reused for L0/L1 intermediates and separable
    /// interpolation temporaries. Capacity grows to the largest PU seen and then
    /// stays hot for subsequent inter blocks.
    mc_pred0: Vec<i16>,
    mc_pred1: Vec<i16>,
    mc_tmp: Vec<i32>,
}

impl FullDecoder<'static> {
    /// Maximum allowed dimension per axis and pixel count.
    pub(crate) const MAX_DIM: usize = 16_384;
    pub(crate) const MAX_PIXELS: usize = 64 * 1024 * 1024; // 64 MP

    pub(crate) fn new(
        cabac: &[u8],
        sps: Sps,
        pps: Pps,
        hdr: &SliceHeader,
    ) -> Result<Self, DecodeError> {
        Self::new_with_exec(cabac, sps, pps, hdr, ExecContext::new())
    }

    pub(crate) fn new_with_exec(
        cabac: &[u8],
        sps: Sps,
        pps: Pps,
        hdr: &SliceHeader,
        exec: ExecContext,
    ) -> Result<Self, DecodeError> {
        let hdr_slice_qp = hdr.slice_qp;
        let sao_luma = hdr.sao_luma;
        let sao_chroma = hdr.sao_chroma;
        // Reject dimensions that would cause enormous allocations.
        let w = sps.width as usize;
        let h = sps.height as usize;
        if w == 0
            || h == 0
            || w > Self::MAX_DIM
            || h > Self::MAX_DIM
            || w.saturating_mul(h) > Self::MAX_PIXELS
        {
            return Err(DecodeError::Bitstream(format!(
                "image dimensions {}×{} exceed maximum",
                w, h
            )));
        }
        // The pixel/output paths are implemented for 8/10/12-bit streams only.
        // Reject malformed SPS values before they reach shifts like `1 << (bd - 1)`.
        sps.bit_depth()?;
        match sps.bit_depth_chroma {
            8..=12 => {}
            n => return Err(DecodeError::UnsupportedBitDepth(n)),
        }
        if !sao_offset_scale_is_valid(sps.bit_depth_luma, pps.log2_sao_offset_scale_luma) {
            return Err(DecodeError::Bitstream(format!(
                "log2_sao_offset_scale_luma {} exceeds bit-depth limit {}",
                pps.log2_sao_offset_scale_luma,
                sps.bit_depth_luma.saturating_sub(10)
            )));
        }
        if !sao_offset_scale_is_valid(sps.bit_depth_chroma, pps.log2_sao_offset_scale_chroma) {
            return Err(DecodeError::Bitstream(format!(
                "log2_sao_offset_scale_chroma {} exceeds bit-depth limit {}",
                pps.log2_sao_offset_scale_chroma,
                sps.bit_depth_chroma.saturating_sub(10)
            )));
        }

        let slice_qp = clamp_qpy(hdr_slice_qp, sps.bit_depth_luma);

        let cab =
            CabacDecoder::new(cabac).map_err(|_| DecodeError::Bitstream("cabac init".into()))?;
        let log2_ctb = sps.log2_ctb;
        let ctb = 1usize << log2_ctb;
        let sub_w = sps.chroma.sub_w();
        let sub_h = sps.chroma.sub_h();
        let cw = if sps.chroma.is_monochrome() {
            0
        } else {
            w.div_ceil(sub_w)
        };
        let ch = if sps.chroma.is_monochrome() {
            0
        } else {
            h.div_ceil(sub_h)
        };
        let grid_w = w.div_ceil(4);
        let grid_h = h.div_ceil(4);
        // CABAC init type (§9.3.2.2): I=0; P=1 or 2 (swapped by cabac_init_flag);
        // B=2 or 1. cabac_init_flag toggles P<->B tables.
        let init_type = match hdr.slice_type {
            crate::inter::SLICE_I => 0u8,
            crate::inter::SLICE_P => {
                if hdr.cabac_init {
                    2
                } else {
                    1
                }
            }
            _ => {
                if hdr.cabac_init {
                    1
                } else {
                    2
                }
            }
        };
        let qp = ContextSet::init(init_type, slice_qp.clamp(0, 51) as u8);
        let ictx = IntraModeContexts::init(init_type, slice_qp.clamp(0, 51) as u8);
        let ctb_cols = w.div_ceil(ctb);
        let ctb_rows = h.div_ceil(ctb);
        let tiles = crate::tiles::TileGrid::from_pps(&pps, ctb_cols, ctb_rows).map(Arc::new);
        let log2_qg = sps.log2_ctb.saturating_sub(pps.diff_cu_qp_delta_depth);
        let log2_chroma_qp_offset = sps
            .log2_ctb
            .saturating_sub(pps.diff_cu_chroma_qp_offset_depth);
        let mut decoder = FullDecoder {
            cab,
            ctx: qp,
            ictx,
            pctx: crate::cabac::PaletteContexts::init(slice_qp.clamp(0, 51) as u8),
            palette_predictor: initial_palette_predictor(&sps, &pps),
            exec,
            bd: sps.bit_depth_luma,
            bd_c: sps.bit_depth_chroma,
            log2_ctb,
            log2_min_cb: sps.log2_min_cb,
            log2_min_tb: sps.log2_min_tb,
            log2_max_tb: sps.log2_max_tb,
            max_trafo_depth_intra: sps.max_transform_hierarchy_intra,
            y: crate::plane::Plane::owned(try_vec![0; w * h, "decoded luma plane"]),
            cb: crate::plane::Plane::owned(try_vec![0; cw * ch, "decoded Cb plane"]),
            cr: crate::plane::Plane::owned(try_vec![0; cw * ch, "decoded Cr plane"]),
            w,
            h,
            cw,
            ch,
            sub_w,
            sub_h,
            sub_w_div: FastDivU32::new(sub_w as u32),
            sub_h_div: FastDivU32::new(sub_h as u32),
            mode_y: crate::plane::Plane::owned(
                try_vec![MODE_DC; grid_w * grid_h, "intra mode map"],
            ),
            decoded: crate::plane::Plane::owned(
                try_vec![false; grid_w * grid_h, "decoder block map"],
            ),
            tqb: crate::plane::Plane::owned(try_vec![false; grid_w * grid_h, "decoder block map"]),
            pcm: crate::plane::Plane::owned(try_vec![false; grid_w * grid_h, "decoder block map"]),
            edge_v: crate::plane::Plane::owned(
                try_vec![false; grid_w * grid_h, "decoder block map"],
            ),
            edge_h: crate::plane::Plane::owned(
                try_vec![false; grid_w * grid_h, "decoder block map"],
            ),
            bs_v: crate::plane::Plane::owned(
                try_vec![0u8; grid_w * grid_h, "deblock strength map"],
            ),
            bs_h: crate::plane::Plane::owned(
                try_vec![0u8; grid_w * grid_h, "deblock strength map"],
            ),
            nz_coeff: Plane::default(),
            tu_edge_v: Plane::default(),
            tu_edge_h: Plane::default(),
            pu_edge_v: Plane::default(),
            pu_edge_h: Plane::default(),
            slice_idx: crate::plane::Plane::owned(
                try_vec![0u16; grid_w * grid_h, "slice ownership map"],
            ),
            cur_slice_idx: 1,
            own_ctbs: None,
            // Index 0 unused; index 1 is the first (independent) slice.
            slice_lf_across: vec![
                hdr.slice_loop_filter_across_slices,
                hdr.slice_loop_filter_across_slices,
            ],
            // Owner 0 is the implicit representation of slice 1 until a
            // second slice appears, so both entries must resolve to slice 1's
            // effective deblocking parameters.
            slice_deblock: vec![
                SliceDeblock {
                    disabled: hdr.deblocking_disabled,
                    beta_offset_div2: hdr.beta_offset_div2,
                    tc_offset_div2: hdr.tc_offset_div2,
                },
                SliceDeblock {
                    disabled: hdr.deblocking_disabled,
                    beta_offset_div2: hdr.beta_offset_div2,
                    tc_offset_div2: hdr.tc_offset_div2,
                },
            ],
            cu_tqb: false,
            cu_chroma_dm: [false; 4],
            cu_intra_nxn: false,
            cu_chroma_modes: [MODE_DC; 4],
            cu_intra_x0: 0,
            cu_intra_y0: 0,
            cu_intra_pu: 64,
            cur_tu_rdpcm: None,
            ct_depth: crate::plane::Plane::owned(try_vec![0; grid_w * grid_h, "coding depth map"]),
            grid_w,
            grid_h,
            slice_qp,
            qp_y_prev: slice_qp,
            qp_y_map: crate::plane::Plane::owned(
                try_vec![slice_qp as i16; grid_w * grid_h, "QP map"],
            ),
            cu_qp_delta_val: 0,
            is_cu_qp_delta_coded: false,
            is_cu_chroma_qp_offset_coded: false,
            cu_chroma_qp_offset_cb: 0,
            cu_chroma_qp_offset_cr: 0,
            cu_chroma_qp_offset_enabled: hdr.cu_chroma_qp_offset_enabled,
            log2_qg,
            log2_chroma_qp_offset,
            cur_qp: slice_qp,
            sao: crate::plane::Plane::owned(
                try_vec![SaoCtb::default(); ctb_cols * ctb_rows, "SAO CTB map"],
            ),
            ctb_cols,
            ctb_rows,
            sao_luma,
            sao_chroma,
            tiles,
            slice_cb_qp_offset: hdr.cb_qp_offset,
            slice_cr_qp_offset: hdr.cr_qp_offset,
            slice_act_y_qp_offset: hdr.act_y_qp_offset,
            slice_act_cb_qp_offset: hdr.act_cb_qp_offset,
            slice_act_cr_qp_offset: hdr.act_cr_qp_offset,
            deblocking_disabled: hdr.deblocking_disabled,
            beta_offset_div2: hdr.beta_offset_div2,
            tc_offset_div2: hdr.tc_offset_div2,
            sign_hiding: pps.sign_data_hiding_enabled,
            wpp_snap: None,
            scratch: intra::IntraScratch::new(),
            deq_scratch: box_array(0),
            res_scratch: box_array(0),
            cross_comp_luma: box_array(0),
            deq_scratch16: box_array(0),
            res_scratch16: box_array(0),
            coeff_scratch: crate::cabac::CoeffScratch::new(box_array(0)),
            deferred: None,
            split_retained: None,
            deblock_scratch: crate::deblock::DeblockScratch::new((h, ch), log2_ctb, sub_h),
            cur_tile: crate::tiles::TileArea::WHOLE_PICTURE,
            strong_smoothing: true,
            slice_type: hdr.slice_type,
            may_have_inter: false,
            cabac_init: hdr.cabac_init,
            pred_weights: hdr.pred_weights.clone(),
            motion: Plane::default(),
            ref_list0: Vec::new(),
            ref_list1: Vec::new(),
            cur_poc: 0,
            mvd_l1_zero: hdr.mvd_l1_zero,
            temporal_mvp: hdr.temporal_mvp,
            max_num_merge_cand: hdr.max_num_merge_cand.clamp(1, 5),
            use_integer_mv: hdr.use_integer_mv,
            cur_cu_inter: false,
            _curr_pic_ref_active: sps.curr_pic_ref_enabled && pps.curr_pic_ref_enabled,
            last_pu_merge: false,
            cu_skip_map: Vec::new(),
            collocated_from_l0: hdr.collocated_from_l0,
            collocated_ref_idx: hdr.collocated_ref_idx,
            ref_frames: Vec::new(),
            mc_pred0: Vec::new(),
            mc_pred1: Vec::new(),
            mc_tmp: Vec::new(),
            sps,
            pps,
        };
        if hdr.slice_type != crate::inter::SLICE_I {
            decoder.ensure_inter_maps()?;
        }
        Ok(decoder)
    }
}

/// Whether two inter blocks require boundary strength 1 from their reference
/// pictures / motion vectors (§8.7.2.4).
///
/// Keep unused reference lists as `None` rather than a sentinel POC: negative
/// POCs are valid, so `-1` cannot safely stand for "no reference".
#[inline]
fn inter_motion_differs(p: &MotionInfo, q: &MotionInfo) -> bool {
    let reference = |m: &MotionInfo, list: usize| m.pred_used(list).then_some(m.ref_poc[list]);
    let p_ref = [reference(p, 0), reference(p, 1)];
    let q_ref = [reference(q, 0), reference(q, 1)];

    let direct = p_ref[0] == q_ref[0] && p_ref[1] == q_ref[1];
    let crossed = p_ref[0] == q_ref[1] && p_ref[1] == q_ref[0];
    if !direct && !crossed {
        return true;
    }

    let motion = |m: &MotionInfo, list: usize| {
        if m.pred_used(list) {
            m.mv[list]
        } else {
            crate::inter::Mv::default()
        }
    };
    let p_mv = [motion(p, 0), motion(p, 1)];
    let q_mv = [motion(q, 0), motion(q, 1)];
    let far = |a: crate::inter::Mv, b: crate::inter::Mv| {
        (a.x as i32 - b.x as i32).abs() >= 4 || (a.y as i32 - b.y as i32).abs() >= 4
    };

    if p_ref[0] != p_ref[1] {
        if direct {
            far(p_mv[0], q_mv[0]) || far(p_mv[1], q_mv[1])
        } else {
            far(p_mv[0], q_mv[1]) || far(p_mv[1], q_mv[0])
        }
    } else {
        (far(p_mv[0], q_mv[0]) || far(p_mv[1], q_mv[1]))
            && (far(p_mv[0], q_mv[1]) || far(p_mv[1], q_mv[0]))
    }
}

/// The entropy state a CTB row leaves for the row below it under WPP: the
/// context models and the palette predictor as they stood after the second CTB
/// of `row`.
struct WppSnapshot {
    row: usize,
    ctx: ContextSet,
    ictx: IntraModeContexts,
    palette: crate::palette::PalettePredictor,
    pctx: crate::cabac::PaletteContexts,
}

/// The cells that a pixel-aligned rectangle covers on a 4×4 metadata map of
/// `grid_w`×`grid_h` cells, as one index range for each row of the map.
fn grid_rect_rows(
    grid_w: usize,
    grid_h: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    let mut gx0 = (x0 / 4).min(grid_w);
    let gy0 = (y0 / 4).min(grid_h);
    let gx1 = x0.saturating_add(width).div_ceil(4).min(grid_w);
    let mut gy1 = y0.saturating_add(height).div_ceil(4).min(grid_h);
    if width == 0 || height == 0 || gx0 >= gx1 {
        (gx0, gy1) = (gx1, gy0);
    }
    (gy0..gy1).map(move |gy| gy * grid_w + gx0..gy * grid_w + gx1)
}

/// Fill a pixel-aligned rectangle on one of the decoder's 4×4 metadata maps.
/// Callers use disjoint CU/PU/TU rectangles, allowing each row to become one
/// bounds check plus `slice::fill` instead of one checked lookup per cell.
/// Only the cells of the rectangle are borrowed: the rest of a row may belong
/// to blocks another thread is decoding.
#[allow(clippy::too_many_arguments)]
fn fill_grid_rect<T: Copy>(
    map: &mut Plane<T>,
    grid_w: usize,
    grid_h: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    value: T,
) {
    for cells in grid_rect_rows(grid_w, grid_h, x0, y0, width, height) {
        if cells.end <= map.len() {
            map[cells].fill(value);
        }
    }
}

/// Fill slice ownership for a pixel-aligned rectangle on the decoder's 4x4
/// metadata grid. Slice boundaries are CTB-aligned, but the helper also serves
/// CU/PU bookkeeping and therefore accepts any 4-sample-aligned rectangle.
#[allow(clippy::too_many_arguments)]
fn fill_slice_owner_rect(
    owners: &mut Plane<u16>,
    grid_w: usize,
    grid_h: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    owner: u16,
) {
    fill_grid_rect(owners, grid_w, grid_h, x0, y0, width, height, owner);
}

/// Convert the implicit owner-0 representation used by the single-slice fast
/// path into the explicit owner-1 representation needed once another independent
/// slice appears. Only already-decoded cells belong to the first slice.
fn promote_first_slice_owners(decoded: &[bool], owners: &mut [u16]) {
    debug_assert_eq!(decoded.len(), owners.len());
    for (&is_decoded, owner) in decoded.iter().zip(owners.iter_mut()) {
        if is_decoded && *owner == 0 {
            *owner = 1;
        }
    }
}

impl<'cab> FullDecoder<'cab> {
    pub(crate) fn decode_segment(
        &mut self,
        cabac: &[u8],
        hdr: &SliceHeader,
        sub_starts: &[usize],
        pool: Option<&crate::threadpool::ThreadPool>,
    ) -> Result<(), DecodeError> {
        self.cab.reset_with(cabac)?;
        if !hdr.dependent_slice_segment {
            // Independent segment: reset entropy contexts and every piece of
            // slice-owned state. Dependent segments intentionally retain these
            // values from their parent independent segment; only the QP
            // predictor resets at the segment's first quantization group
            // (handled by the QG logic).
            //
            // The single-slice fast path avoids writing owner 1 into every 4x4
            // cell. Once a second independent slice appears, promote already
            // decoded cells before assigning owner 2 so all per-slice tables
            // use the same non-zero indexing convention.
            if self.cur_slice_idx == 1 {
                promote_first_slice_owners(self.decoded.whole(), self.slice_idx.whole_mut());
                self.split_owner_map_outdated();
            }
            self.cur_slice_idx = self.cur_slice_idx.wrapping_add(1);
            self.record_slice_filter_parameters(hdr);
            self.enter_independent_slice(hdr)?;
        }
        let starts = (!sub_starts.is_empty()).then_some(sub_starts);
        self.decode_slice_ctx_with(hdr.slice_segment_address, starts, pool)
    }

    /// Record, under the current slice's index, what the loop filters need to
    /// know of the slice.
    fn record_slice_filter_parameters(&mut self, hdr: &SliceHeader) {
        // The loop_filter_across_slices flag, so boundary filtering can
        // consult the owning slice (§8.7.1).
        let idx = self.cur_slice_idx as usize;
        if self.slice_lf_across.len() <= idx {
            self.slice_lf_across
                .resize(idx + 1, hdr.slice_loop_filter_across_slices);
        }
        self.slice_lf_across[idx] = hdr.slice_loop_filter_across_slices;
        let this_deblock = SliceDeblock {
            disabled: hdr.deblocking_disabled,
            beta_offset_div2: hdr.beta_offset_div2,
            tc_offset_div2: hdr.tc_offset_div2,
        };
        if self.slice_deblock.len() <= idx {
            self.slice_deblock.resize(idx + 1, this_deblock);
        }
        self.slice_deblock[idx] = this_deblock;
    }

    /// Reset the entropy contexts and all state a slice owns for the slice
    /// that the independent segment of `hdr` begins.
    fn enter_independent_slice(&mut self, hdr: &SliceHeader) -> Result<(), DecodeError> {
        self.slice_type = hdr.slice_type;
        if hdr.slice_type != crate::inter::SLICE_I {
            self.ensure_inter_maps()?;
        }
        self.cabac_init = hdr.cabac_init;
        self.pred_weights = hdr.pred_weights.clone();
        self.mvd_l1_zero = hdr.mvd_l1_zero;
        self.temporal_mvp = hdr.temporal_mvp;
        self.max_num_merge_cand = hdr.max_num_merge_cand.clamp(1, 5);
        self.use_integer_mv = hdr.use_integer_mv;
        self.collocated_from_l0 = hdr.collocated_from_l0;
        self.collocated_ref_idx = hdr.collocated_ref_idx;
        self.last_pu_merge = false;
        self.cur_cu_inter = false;

        // WPP entropy synchronization is scoped to one independent slice.
        // A snapshot produced by a previous tile-slice must never seed a row
        // in this slice merely because its absolute picture row aliases.
        self.wpp_snap = None;
        let slice_qp = clamp_qpy(hdr.slice_qp, self.bd);
        self.slice_qp = slice_qp;
        self.qp_y_prev = slice_qp;
        self.cur_qp = slice_qp;
        self.cu_qp_delta_val = 0;
        self.is_cu_qp_delta_coded = false;
        self.is_cu_chroma_qp_offset_coded = false;
        self.cu_chroma_qp_offset_cb = 0;
        self.cu_chroma_qp_offset_cr = 0;
        self.sao_luma = hdr.sao_luma;
        self.sao_chroma = hdr.sao_chroma;
        self.slice_cb_qp_offset = hdr.cb_qp_offset;
        self.slice_cr_qp_offset = hdr.cr_qp_offset;
        self.cu_chroma_qp_offset_enabled = hdr.cu_chroma_qp_offset_enabled;
        self.slice_act_y_qp_offset = hdr.act_y_qp_offset;
        self.slice_act_cb_qp_offset = hdr.act_cb_qp_offset;
        self.slice_act_cr_qp_offset = hdr.act_cr_qp_offset;
        self.deblocking_disabled = hdr.deblocking_disabled;
        self.beta_offset_div2 = hdr.beta_offset_div2;
        self.tc_offset_div2 = hdr.tc_offset_div2;
        let qp = slice_qp.clamp(0, 51) as u8;
        // CABAC init type (§9.3.2.2): I=0; P=1/2 and B=2/1, swapped by
        // cabac_init_flag. Using the I-slice tables for every slice leaves
        // the inter contexts mis-initialized and eventually desyncs CABAC.
        let init_type = match hdr.slice_type {
            crate::inter::SLICE_I => 0u8,
            crate::inter::SLICE_P => {
                if hdr.cabac_init {
                    2
                } else {
                    1
                }
            }
            _ => {
                if hdr.cabac_init {
                    1
                } else {
                    2
                }
            }
        };
        self.ctx = ContextSet::init(init_type, qp);
        self.ictx = IntraModeContexts::init(init_type, qp);
        self.pctx = crate::cabac::PaletteContexts::init(qp);
        let num_comps = if self.sps.chroma_idc == 0 { 1 } else { 3 };
        let init = if self.pps.palette_predictor_initializer_present {
            self.pps.palette_predictor_initializers.clone()
        } else {
            self.sps.palette_predictor_initializers.clone()
        };
        self.palette_predictor.reset_from(&init, num_comps);
        Ok(())
    }

    /// Decode one CTB at grid position `(rx, ry)`: parse SAO params, run the
    /// coding quadtree (parse + reconstruct), take the WPP context snapshot after
    /// CTB column 1, and read `end_of_slice_segment_flag`. Returns `true` if the
    /// slice segment terminated at this CTB. Shared by the serial `decode_slice`
    /// and the parallel wavefront so both parse every CTB identically.
    #[inline]
    fn decode_one_ctb(&mut self, rx: usize, ry: usize, wpp: bool) -> bool {
        self.decode_one_ctb_inner(rx, ry, wpp, true)
    }

    /// Keep the entropy state as it stands, after the second CTB of row `ry`
    /// (of its tile), for the row below to start from (§9.3.2.2).
    fn store_wpp_snapshot(&mut self, ry: usize) {
        let snapshot = self.wpp_snap.get_or_insert_with(|| WppSnapshot {
            row: ry,
            ctx: self.ctx.clone(),
            ictx: self.ictx,
            palette: crate::palette::PalettePredictor::default(),
            pctx: self.pctx,
        });
        snapshot.row = ry;
        snapshot.ctx.clone_from(&self.ctx);
        snapshot.ictx = self.ictx;
        // The palette predictor is part of the state a row hands on.
        snapshot.palette.clone_from(&self.palette_predictor);
        snapshot.pctx = self.pctx;
    }

    /// Start from the entropy state kept for row `above`, if this decoder
    /// kept one since its slice began (§9.3.2.5); otherwise change nothing.
    fn sync_from_wpp_snapshot(&mut self, above: usize) {
        if let Some(snapshot) = self.wpp_snap.as_ref().filter(|s| s.row == above) {
            self.ctx.clone_from(&snapshot.ctx);
            self.ictx = snapshot.ictx;
            self.palette_predictor.clone_from(&snapshot.palette);
            self.pctx = snapshot.pctx;
        }
    }

    /// As [`decode_one_ctb`], but `store_snap` controls whether the post-CTB-1
    /// context snapshot is kept in `wpp_snap`. The serial path needs it (rows
    /// share one decoder); the wavefront path sets `false` and captures the
    /// snapshot directly from `self.ctx`/`self.ictx`.
    #[inline]
    fn decode_one_ctb_inner(&mut self, rx: usize, ry: usize, wpp: bool, store_snap: bool) -> bool {
        let ctb = 1usize << self.log2_ctb;
        // Slice membership is known at CTB granularity before any CU syntax is
        // decoded. Record it now, rather than waiting until each CU completes.
        //
        // This matters for later independent slices: intra NxN modes are derived
        // PU-by-PU before the enclosing CU is marked decoded. The first slice's
        // owner-0 fast path masked that ordering, but slice 2+ rejected an
        // earlier PU in the same CU as "different slice", producing a wrong MPM
        // and eventually a different coefficient scan/CABAC path. CTB-level
        // pre-tagging is safe because slice-segment boundaries are CTB-aligned;
        // availability checks that require reconstruction still consult
        // `decoded` separately.
        self.set_slice_idx(rx * ctb, ry * ctb, ctb);

        // Record the current CTB's tile so intra availability can reject
        // neighbors that fall in a different tile (§6.4.1).
        self.enter_tile_of_ctb(rx, ry);
        self.begin_deferred_ctb(rx * ctb, ry * ctb);
        if self.sps.sao_enabled {
            self.parse_sao(rx, ry);
        }
        // New CTB → QG reset handled inside coding_unit via QG tracking.
        self.coding_quadtree(rx * ctb, ry * ctb, self.log2_ctb, 0);
        self.end_deferred_ctb();

        // WPP: save context snapshot after the 2nd CTB of each row.
        if store_snap && wpp && rx == 1 {
            self.store_wpp_snapshot(ry);
        }

        self.cab.decode_terminate() != 0
    }

    /// Attempt a parallel WPP-wavefront decode of a single independent slice
    /// segment covering the whole picture. Returns `Ok(true)` if the wavefront
    /// ran (and the picture is fully reconstructed up to the loop filters);
    /// `Ok(false)` if the stream is ineligible and the caller should fall back to
    /// the serial [`decode_slice`]. `Err` only on a genuine bitstream error.
    ///
    /// Requires an intra picture with WPP enabled, multiple CTB rows, and
    /// a multi-threaded pool. The segment must start at CTB 0 and have
    /// exactly `ctb_rows - 1` entry points.
    pub(crate) fn try_decode_wavefront(
        &mut self,
        rbsp: &[u8],
        nal_bytes: &[u8],
        hdr: &SliceHeader,
        pool: &crate::threadpool::ThreadPool,
    ) -> Result<bool, DecodeError> {
        if self.may_have_inter
            || !self.pps.entropy_coding_sync_enabled
            || self.tiles.is_some()
            || hdr.slice_segment_address != 0
            || self.ctb_rows <= 1
            || pool.threads() <= 1
            || hdr.entry_points.is_empty()
        {
            return Ok(false);
        }
        if !self.wavefront_pays(pool) {
            return Ok(false);
        }
        // The offset map is only needed after accepting the geometry for
        // wavefront decoding.
        let offsets = crate::bitreader::RbspOffsetMap::from_nal(nal_bytes);
        let rows = match crate::wpp::row_substreams(
            &offsets,
            hdr.cabac_offset,
            &hdr.entry_points,
            rbsp.len(),
            self.ctb_rows,
        ) {
            Some(r) => r,
            None => return Ok(false),
        };
        let rows: Vec<crate::wpp::WavefrontRow<'_>> = rows
            .iter()
            .enumerate()
            .map(|(ry, sub)| crate::wpp::WavefrontRow {
                cabac: &rbsp[sub.start..sub.end],
                follows_row_above: ry > 0,
                // Every row has an entry point here.
                checks_end_of_substream: false,
            })
            .collect();
        // The row decoders mark their blocks in this decoder's maps.
        self.split_maps_outdated();
        crate::wpp::run_wavefront(self, &rows, pool, &|_, _| Ok(()))?;
        Ok(true)
    }

    /// Replace the entropy coding state, as a wavefront row does with the
    /// state the row above had after its second CTB.
    pub(crate) fn set_entropy_state(
        &mut self,
        ctx: ContextSet,
        ictx: IntraModeContexts,
        pctx: crate::cabac::PaletteContexts,
        palette_predictor: crate::palette::PalettePredictor,
    ) {
        self.ctx = ctx;
        self.ictx = ictx;
        self.pctx = pctx;
        self.palette_predictor = palette_predictor;
    }

    /// Whether a picture of this many CTBs has enough of them, in enough
    /// rows, for a wavefront on `pool` to beat its fixed costs.
    fn wavefront_pays(&self, pool: &crate::threadpool::ThreadPool) -> bool {
        // Below a minimum amount of work the wavefront's fixed costs (runner
        // spawn, per-row decoder construction, atomic coordination) outweigh the
        // serial decode, and the diagonal ramp-up leaves most cores idle anyway.
        // Require enough CTB rows to fill the pool plus a couple of diagonals,
        // and a non-trivial total CTB count. Tuned conservatively; small stills
        // fall through to the serial path.
        let total_ctbs = self.ctb_cols * self.ctb_rows;
        let enough_rows = self.ctb_rows >= pool.threads().max(2) + 2;
        total_ctbs >= WAVEFRONT_MIN_CTBS && enough_rows
    }

    /// Number of CTB rows (public accessor for the wavefront driver).
    pub(crate) fn ctb_rows_pub(&self) -> usize {
        self.ctb_rows
    }

    /// I-slice initial entropy contexts for seeding wavefront row 0.
    pub(crate) fn init_contexts_pub(
        &self,
    ) -> (
        ContextSet,
        IntraModeContexts,
        crate::cabac::PaletteContexts,
        crate::palette::PalettePredictor,
    ) {
        let qp = self.slice_qp.clamp(0, 51) as u8;
        // CABAC init type (§9.3.2.2): I=0; P=1/2 and B=2/1, swapped by
        // cabac_init_flag. Must match the serial start-of-slice init so the
        // wavefront row 0 seeds identical contexts.
        let init_type = match self.slice_type {
            crate::inter::SLICE_I => 0u8,
            crate::inter::SLICE_P => {
                if self.cabac_init {
                    2
                } else {
                    1
                }
            }
            _ => {
                if self.cabac_init {
                    1
                } else {
                    2
                }
            }
        };
        (
            ContextSet::init(init_type, qp),
            IntraModeContexts::init(init_type, qp),
            crate::cabac::PaletteContexts::init(qp),
            initial_palette_predictor(&self.sps, &self.pps),
        )
    }

    /// Build a [`RowFactory`] capturing raw aliasing pointers to this decoder's
    /// shared picture buffers plus all immutable config. The factory is `Send +
    /// Sync` and each wavefront worker uses it to construct its per-row decoder.
    ///
    /// SAFETY: the returned factory holds `*mut` into `self`'s buffers. The
    /// caller (the wavefront driver) must keep `self` alive for the whole scope
    /// and must not access `self`'s planes through `self` while row views built
    /// from the factory are alive. The 2-CTB lag keeps concurrent row writes
    /// disjoint.
    pub(crate) fn row_factory(&mut self) -> RowFactory {
        debug_assert!(!self.may_have_inter && self.slice_type == crate::inter::SLICE_I);
        RowFactory {
            y: (self.y.as_mut_ptr(), self.y.len()),
            cb: (self.cb.as_mut_ptr(), self.cb.len()),
            cr: (self.cr.as_mut_ptr(), self.cr.len()),
            mode_y: (self.mode_y.as_mut_ptr(), self.mode_y.len()),
            decoded: (self.decoded.as_mut_ptr(), self.decoded.len()),
            tqb: (self.tqb.as_mut_ptr(), self.tqb.len()),
            pcm: (self.pcm.as_mut_ptr(), self.pcm.len()),
            edge_v: (self.edge_v.as_mut_ptr(), self.edge_v.len()),
            edge_h: (self.edge_h.as_mut_ptr(), self.edge_h.len()),
            bs_v: (self.bs_v.as_mut_ptr(), self.bs_v.len()),
            bs_h: (self.bs_h.as_mut_ptr(), self.bs_h.len()),
            slice_idx: (self.slice_idx.as_mut_ptr(), self.slice_idx.len()),
            ct_depth: (self.ct_depth.as_mut_ptr(), self.ct_depth.len()),
            qp_y_map: (self.qp_y_map.as_mut_ptr(), self.qp_y_map.len()),
            sao: (self.sao.as_mut_ptr(), self.sao.len()),
            sps: self.sps.clone(),
            pps: self.pps.clone(),
            exec: self.exec.clone(),
            w: self.w,
            h: self.h,
            cw: self.cw,
            ch: self.ch,
            sub_w: self.sub_w,
            sub_h: self.sub_h,
            sub_w_div: self.sub_w_div,
            sub_h_div: self.sub_h_div,
            bd: self.bd,
            bd_c: self.bd_c,
            log2_ctb: self.log2_ctb,
            log2_min_cb: self.log2_min_cb,
            log2_min_tb: self.log2_min_tb,
            log2_max_tb: self.log2_max_tb,
            max_trafo_depth_intra: self.max_trafo_depth_intra,
            grid_w: self.grid_w,
            grid_h: self.grid_h,
            slice_qp: self.slice_qp,
            log2_qg: self.log2_qg,
            log2_chroma_qp_offset: self.log2_chroma_qp_offset,
            ctb_cols: self.ctb_cols,
            ctb_rows: self.ctb_rows,
            sao_luma: self.sao_luma,
            sao_chroma: self.sao_chroma,
            slice_cb_qp_offset: self.slice_cb_qp_offset,
            slice_cr_qp_offset: self.slice_cr_qp_offset,
            cu_chroma_qp_offset_enabled: self.cu_chroma_qp_offset_enabled,
            slice_act_y_qp_offset: self.slice_act_y_qp_offset,
            slice_act_cb_qp_offset: self.slice_act_cb_qp_offset,
            slice_act_cr_qp_offset: self.slice_act_cr_qp_offset,
            deblocking_disabled: self.deblocking_disabled,
            beta_offset_div2: self.beta_offset_div2,
            tc_offset_div2: self.tc_offset_div2,
            sign_hiding: self.sign_hiding,
            strong_smoothing: self.strong_smoothing,
            motion: (self.motion.as_mut_ptr(), self.motion.len()),
            slice_type: self.slice_type,
            cabac_init: self.cabac_init,
            cur_poc: self.cur_poc,
            mvd_l1_zero: self.mvd_l1_zero,
            temporal_mvp: self.temporal_mvp,
            max_num_merge_cand: self.max_num_merge_cand,
            use_integer_mv: self.use_integer_mv,
            collocated_from_l0: self.collocated_from_l0,
            collocated_ref_idx: self.collocated_ref_idx,
            ref_list0: self.ref_list0.clone(),
            ref_list1: self.ref_list1.clone(),
            ref_frames: self.ref_frames.clone(),
            pred_weights: self.pred_weights.clone(),
        }
    }

    /// Decode a single CTB row `ry` (all columns) for the wavefront.
    ///
    /// Gating: column `c` is processed only once the row above has completed
    /// column `c + 2` (the 2-CTB lag), enforced via `above_progress`. After
    /// finishing CTB column 1 this row publishes its CABAC context snapshot into
    /// `snapshot_out` so the row below can seed its engine. `progress` publishes
    /// this row's completed-column count. Stops at the row's terminate bin.
    ///
    /// The engine and contexts (`self.cab`, `self.ctx`, `self.ictx`) must already
    /// be seeded by the caller: row 0 from I-slice init, row `r>0` from row
    /// `r-1`'s published snapshot.
    ///
    /// With `checks_end_of_substream`, a row that does not end its slice
    /// segment must be followed by `end_of_subset_one_bit`, as it must be for
    /// the serial decoder to go on to the next row without an entry point.
    ///
    /// The row decodes no further CTB once `failed` holds the error of any
    /// row of the wavefront, and then returns `Ok`.
    pub(crate) fn decode_wavefront_row(
        &mut self,
        ry: usize,
        progress: &crate::threadpool::ProgressGate,
        above_progress: Option<&crate::threadpool::ProgressGate>,
        snapshot_out: &std::sync::OnceLock<(
            ContextSet,
            IntraModeContexts,
            crate::cabac::PaletteContexts,
            crate::palette::PalettePredictor,
        )>,
        checks_end_of_substream: bool,
        failed: &std::sync::OnceLock<DecodeError>,
    ) -> Result<(), DecodeError> {
        let cols = self.ctb_cols;
        let mut ended_segment = false;
        for rx in 0..cols {
            // Wavefront gate: wait until the row above is ≥ 2 CTBs ahead.
            if let Some(above) = above_progress {
                above.wait_at_least(rx + 2);
            }
            // A row that fails or is given up releases the rows waiting on
            // it, which would then decode from what it left undone. The
            // picture is lost in any case, so every row stops here.
            if failed.get().is_some() {
                return Ok(());
            }
            let terminated = self.decode_one_ctb_inner(rx, ry, true, false);

            // Publish the post-CTB-1 snapshot for the row below, straight from
            // the live contexts (no per-row snapshot array needed).
            if rx == 1 {
                let _ = snapshot_out.set((
                    self.ctx.clone(),
                    self.ictx,
                    self.pctx,
                    self.palette_predictor.clone(),
                ));
            }

            // Publish progress *after* the CTB is fully reconstructed so a waiter
            // observing `rx+1` can safely read our columns ≤ rx.
            progress.publish(rx + 1);
            if terminated {
                ended_segment = true;
                break;
            }
        }
        // If the row terminated before CTB 1 (a 1-CTB-wide picture is excluded by
        // eligibility, but a mid-row end_of_slice could still occur on malformed
        // streams), make sure the row below gets *some* snapshot to avoid a hang.
        if snapshot_out.get().is_none() {
            let _ = snapshot_out.set((
                self.ctx.clone(),
                self.ictx,
                self.pctx,
                self.palette_predictor.clone(),
            ));
        }
        // Ensure the row below can always advance past our last column.
        progress.publish(cols + 2);
        if checks_end_of_substream
            && !ended_segment
            && ry + 1 < self.ctb_rows
            && self.cab.decode_terminate() != 1
        {
            return Err(DecodeError::Bitstream(
                "WPP end_of_sub_stream_one_bit must be 1".into(),
            ));
        }
        Ok(())
    }

    /// As [`decode_slice`], but with the entry points of the slice segment
    /// available so the decoder can seek to each tile's or CTB row's
    /// sub-stream. `sub_starts[i]` is the byte offset of sub-stream `i` within
    /// the CABAC payload the engine currently holds (the one given to
    /// [`FullDecoder::new`] or [`FullDecoder::decode_segment`]).
    fn decode_slice_ctx(
        &mut self,
        start_ctb: usize,
        sub_starts: Option<&[usize]>,
    ) -> Result<(), DecodeError> {
        if self.tiles.is_some() {
            return self.decode_slice_tiled(start_ctb, sub_starts);
        }
        self.decode_slice_raster(start_ctb, sub_starts)
    }

    /// Tile-scan CTB decode. Advances through tile-scan addresses `ts`, mapping
    /// each to its raster `(rx, ry)`. At each tile's first CTB the CABAC engine
    /// is repositioned to that tile's entry-point sub-stream (when entry points
    /// are available) and the contexts + QP predictor are re-initialized.
    fn decode_slice_tiled(
        &mut self,
        start_ctb: usize,
        sub_starts: Option<&[usize]>,
    ) -> Result<(), DecodeError> {
        let grid = self.tiles.clone().unwrap();
        let total = self.ctb_cols * self.ctb_rows;
        let empty: &[usize] = &[];
        self.decode_tile_scan(
            &grid,
            start_ctb.min(total),
            total,
            0,
            sub_starts.unwrap_or(empty),
        );
        Ok(())
    }

    /// Decode CTBs in tile scan from raster address `start_ctb` up to tile-scan
    /// address `end_ts`, or to the end of the slice segment if that comes
    /// first; returns whether it did. The engine is positioned at sub-stream
    /// `first_substream` of `sub_starts`, the one `start_ctb` lies in.
    fn decode_tile_scan(
        &mut self,
        grid: &crate::tiles::TileGrid,
        start_ctb: usize,
        end_ts: usize,
        first_substream: usize,
        sub_starts: &[usize],
    ) -> bool {
        let start_ts = grid.rs_to_ts(start_ctb);
        let wpp = self.pps.entropy_coding_sync_enabled;

        // `sub_starts[i]` is the RBSP offset (relative to the CABAC payload) of
        // sub-stream `i`; index 0 is 0. With WPP disabled there is one sub-stream
        // per tile; with WPP enabled there is one per CTB row *within* each tile
        // (§7.3.8.1), both laid out in tile-scan order. Precomputed by the caller
        // through the NAL→RBSP map so emulation-prevention bytes are handled.

        // Counter of how many sub-streams we've entered so far (indexes
        // `sub_starts`). The slice segment begins in sub-stream 0.
        let mut substream = first_substream;

        // Seek the arithmetic engine to sub-stream `substream`, falling back to a
        // byte-aligned re-init of the contiguous stream when no entry point is
        // available.
        let seek = |dec: &mut Self, substream: usize| {
            let mut seeked = false;
            if let Some(&off) = sub_starts.get(substream)
                && dec.cab.seek(off).is_ok()
            {
                seeked = true;
            }
            if !seeked {
                dec.cab.reinit_engine();
            }
        };

        // A slice segment that begins at a tile boundary re-initializes the CABAC
        // contexts at that tile start (§9.3.2.2). The arithmetic engine is already
        // positioned at the segment's sub-stream 0 by the caller. An independent
        // segment was reset by `decode_segment`, but a *dependent* segment whose
        // first CTB is a tile start would otherwise inherit the previous segment's
        // contexts — the tiled analogue of the WPP dependent-segment reset. The
        // main loop's `new_substream` gate excludes this first CTB (`ts !=
        // start_ts`), so handle it here.
        if grid.is_tile_start_rs(start_ctb) {
            self.reinit_slice_contexts();
            self.qp_y_prev = self.slice_qp;
        }

        // A decoder confined to one slice stops where the next slice begins.
        let end_ts = self.own_ctbs.map_or(end_ts, |(_, end)| end_ts.min(end));
        let mut ts = start_ts;
        while ts < end_ts {
            let rs = grid.ts_to_rs(ts);
            let rx = rs % self.ctb_cols;
            let ry = rs / self.ctb_cols;

            let tile_start = grid.is_tile_start_rs(rs);
            let tile_col0 = grid.tile_col_start(rx);
            let tile_row0 = grid.tile_row_start(ry);
            // First CTB of a CTB row within the current tile (but not the tile's
            // own first CTB, which `tile_start` covers).
            let tile_row_start = rx == tile_col0 && ry > tile_row0;

            // A new sub-stream begins at every tile start and, with WPP, at every
            // CTB-row boundary inside a tile. Matching HM's TDecSlice: the CABAC
            // contexts are re-initialized at each sub-stream, then — at the first
            // column *of the tile* — restored from the model saved after the
            // second CTB of the row above, but only when that row-above's
            // upper-right CTB lies in the same tile (and slice).
            let new_substream = (ts != start_ts && tile_start) || (wpp && tile_row_start);
            if new_substream {
                substream += 1;
                seek(self, substream);
                self.reinit_slice_contexts();
                if wpp && rx == tile_col0 && ry > tile_row0 {
                    // Upper-right CTB of the row above: (rx+1, ry-1). WPP sync
                    // uses its stored model only when that CTB is in the same
                    // tile and slice as the current one (HM CUIsFromSameSliceAndTile).
                    let ctb = 1usize << self.log2_ctb;
                    let ur_ok = rx + 1 < self.ctb_cols
                        && grid.tile_id_at(rx + 1, ry - 1) == grid.tile_id_at(rx, ry)
                        && self.same_slice((rx + 1) * ctb, (ry - 1) * ctb);
                    if ur_ok {
                        self.sync_from_wpp_snapshot(ry - 1);
                    }
                }
                self.qp_y_prev = self.slice_qp;
            }

            let terminated = self.decode_one_ctb(rx, ry, false);

            // WPP model store: after the second CTB *of the tile row* (tile
            // column 1), keyed by absolute row so the next row can restore it.
            if wpp && rx == tile_col0 + 1 {
                self.store_wpp_snapshot(ry);
            }

            if terminated {
                return true;
            }
            ts += 1;
        }
        false
    }

    /// Re-initialize the CABAC context models and intra-mode contexts for the
    /// current slice type and QP (used at tile starts and WPP row resets).
    fn reinit_slice_contexts(&mut self) {
        let qp = self.slice_qp.clamp(0, 51) as u8;
        let init_type = match self.slice_type {
            crate::inter::SLICE_I => 0u8,
            crate::inter::SLICE_P => {
                if self.cabac_init {
                    2
                } else {
                    1
                }
            }
            _ => {
                if self.cabac_init {
                    1
                } else {
                    2
                }
            }
        };
        self.ctx = ContextSet::init(init_type, qp);
        self.ictx = IntraModeContexts::init(init_type, qp);
        self.pctx = crate::cabac::PaletteContexts::init(qp);
        // Palette predictor reset (§9.3.2.3): re-seed from SPS/PPS initialisers at
        // every tile start / WPP row reset.
        let num_comps = if self.sps.chroma_idc == 0 { 1 } else { 3 };
        let init = if self.pps.palette_predictor_initializer_present {
            self.pps.palette_predictor_initializers.clone()
        } else {
            self.sps.palette_predictor_initializers.clone()
        };
        self.palette_predictor.reset_from(&init, num_comps);
    }

    fn decode_slice_raster(
        &mut self,
        start_ctb: usize,
        sub_starts: Option<&[usize]>,
    ) -> Result<(), DecodeError> {
        let ctb = 1usize << self.log2_ctb;
        let wpp = self.pps.entropy_coding_sync_enabled;
        let cols = self.ctb_cols;
        let total = cols * self.ctb_rows;
        let start_ctb = start_ctb.min(total);

        let start_ry = start_ctb.checked_div(cols).unwrap_or(0);
        let start_rx0 = if cols == 0 { 0 } else { start_ctb % cols };

        // `sub_starts[i]` is the RBSP offset (relative to the CABAC payload) of
        // WPP sub-stream `i` within this slice segment; index 0 is 0. A WPP slice
        // segment that spans more than one CTB row always carries the matching
        // entry points, so when they are present we position the arithmetic
        // engine exactly at each row's sub-stream. This is robust against a
        // desynced end_of_sub_stream, which the previous byte-alignment approach
        // could not recover from once a single CTB parsed the wrong bin count.
        let empty: &[usize] = &[];
        let sub_starts: &[usize] = sub_starts.unwrap_or(empty);
        let have_entries = wpp && !sub_starts.is_empty();

        // Seek the arithmetic engine to the start of sub-stream `substream`.
        // Returns whether the reposition succeeded.
        let seek = |dec: &mut Self, substream: usize| -> bool {
            sub_starts
                .get(substream)
                .is_some_and(|&off| dec.cab.seek(off).is_ok())
        };

        // Sub-stream 0 is where the slice segment's CABAC payload starts (already
        // positioned by the caller); each later CTB row is the next sub-stream.
        let mut substream = 0usize;

        // A decoder confined to one slice stops where the next slice begins.
        let end_ctb = self.own_ctbs.map_or(total, |(_, end)| end.min(total));

        for ry in start_ry..self.ctb_rows {
            // Only the first row of this segment starts at its column offset;
            // subsequent rows start at column 0.
            let rx_start = if ry == start_ry { start_rx0 } else { 0 };

            // The first column of every CTB row after the segment's first begins a
            // new WPP sub-stream: seek/realign the arithmetic engine to it.
            if wpp && ry > start_ry {
                substream += 1;
                if !(have_entries && seek(self, substream)) {
                    // No usable entry point: fall back to the byte-aligned engine
                    // reinit set up by the previous row's end_of_sub_stream.
                    self.cab.reinit_engine();
                }
            }

            // At the first CTB of every CTB row (ry > 0): §9.3.2.2 re-initializes
            // the context models afresh, then §9.3.2.5 *overrides* them with the
            // model saved after the 2nd CTB of the row above when that CTB exists
            // and belongs to the same slice. Doing the fresh init here (rather than
            // only in the sub-stream block above) also covers a *dependent* slice
            // segment that begins at a row boundary: with a same-slice sync source
            // it inherits the row above; without one (e.g. a 1-CTB-wide picture,
            // where no upper-right CTB exists) it correctly restarts from the
            // fresh init instead of the previous segment's final state.
            if wpp && ry > 0 && rx_start == 0 {
                self.reinit_slice_contexts();
                self.qp_y_prev = self.slice_qp;
                let ur_ok = cols > 1 && self.same_slice(ctb, (ry - 1) * ctb);
                if ur_ok {
                    self.sync_from_wpp_snapshot(ry - 1);
                }
            }

            let mut terminated = false;
            for rx in rx_start..cols {
                if ry * cols + rx >= end_ctb {
                    terminated = true;
                    break;
                }
                let end = self.decode_one_ctb(rx, ry, wpp);
                if end {
                    // end_of_slice_segment_flag: this slice segment is complete.
                    terminated = true;
                    break;
                }
            }

            if terminated {
                break;
            }

            // Without entry points the sub-streams are decoded contiguously: after
            // the last CTB of each non-final row consume end_of_sub_stream_one_bit
            // (= 1) and the byte-alignment padding before the next row.
            if wpp && !have_entries && ry < self.ctb_rows - 1 {
                let eoss = self.cab.decode_terminate();
                if eoss != 1 {
                    return Err(DecodeError::Bitstream(
                        "WPP end_of_sub_stream_one_bit must be 1".into(),
                    ));
                }
                self.cab.byte_align();
                // Engine reinit happens at the top of the next loop iteration.
            }
        }
        Ok(())
    }

    /// As [`Self::finish`], but with independent pools for deblocking and SAO so
    /// a caller can keep either filter serial. Parallel deblocking preserves the
    /// serial path's per-slice parameters and PCM/TQB substitution rules.
    pub(crate) fn finish_with(
        &mut self,
        deblock_pool: Option<&crate::threadpool::ThreadPool>,
        sao_pool: Option<&crate::threadpool::ThreadPool>,
    ) -> Result<YuvPlanes, DecodeError> {
        // In-loop filters run in HEVC order: deblocking first, then SAO. They
        // are independently gated: deblocking runs unless it is disabled (PPS or
        // a slice-level override), while SAO runs only when the SPS enables it.
        // Deblocking runs if *any* slice in the picture enables it; each edge
        // then consults the parameters of the slice that owns its q-side sample
        // (§8.7.2), rather than a single global copy overwritten by the last
        // slice. `slice_deblock[1..]` holds the per-slice records; index 0 is a
        // placeholder. The single-slice fast path keeps the original behavior.
        let any_deblock = if self.slice_deblock.len() > 1 {
            self.slice_deblock[1..].iter().any(|d| !d.disabled)
        } else {
            !self.deblocking_disabled
        };
        let parallel_filters =
            self.ctb_rows > 1 && self.w * self.h >= PARALLEL_FILTER_MIN_LUMA_SAMPLES;
        if any_deblock {
            self.finalize_coeff_bs();
            self.apply_deblocking(deblock_pool.filter(|p| parallel_filters && p.threads() > 1))?;
        }
        if self.sps.sao_enabled {
            // Parallel SAO only when a pool is supplied (single-item path where
            // SAO is the only parallelism available). In the grid path each tile
            // already runs on a pool worker, so `None` keeps SAO serial there to
            // avoid oversubscription. The parallel EO kernels don't consult
            // slice/tile/PCM boundary maps, so a boundary-restricted picture
            // (§8.7.3.2) always takes the serial gated path.
            let restricted = self.sao_boundary_restricted();
            match sao_pool {
                Some(p) if parallel_filters && p.threads() > 1 && !restricted => {
                    self.apply_sao_parallel(p)?
                }
                _ => self.apply_sao()?,
            }
        }
        Ok(YuvPlanes {
            y: self.y.take_vec(),
            cb: self.cb.take_vec(),
            cr: self.cr.take_vec(),
            width: self.w,
            height: self.h,
            chroma: self.sps.chroma,
            bit_depth: self.sps.bit_depth().unwrap_or(BitDepth::Eight),
        })
    }

    /// Finish a still-picture decode in the sample type exposed by the HEIC
    /// YUV API. The prediction/filter pipeline remains `u16`; 8-bit output
    /// is narrowed exactly once while ownership leaves the decoder.
    pub(crate) fn finish_native_with(
        &mut self,
        deblock_pool: Option<&crate::threadpool::ThreadPool>,
        sao_pool: Option<&crate::threadpool::ThreadPool>,
    ) -> Result<crate::yuv::NativeYuvPlanes, DecodeError> {
        self.finish_with(deblock_pool, sao_pool)?.into_native()
    }

    fn parse_sao(&mut self, rx: usize, ry: usize) {
        let idx = ry * self.ctb_cols + rx;
        if !self.sao_luma && !self.sao_chroma {
            return;
        }
        // §7.3.8.3: merge flags are only coded when the neighboring CTB is
        // available — same tile and same slice. At a tile/slice boundary the
        // flag is absent, so reading it would desync CABAC.
        let left_avail = rx > 0 && self.ctb_merge_avail(rx, ry, rx - 1, ry);
        let up_avail = ry > 0 && self.ctb_merge_avail(rx, ry, rx, ry - 1);
        let mut merge_left = false;
        let mut merge_up = false;
        if left_avail {
            merge_left = self.cab.decode_bin(&mut self.ctx.sao_merge_flag) != 0;
        }
        if !merge_left && up_avail {
            merge_up = self.cab.decode_bin(&mut self.ctx.sao_merge_flag) != 0;
        }
        if merge_left {
            self.sao[idx] = self.sao[idx - 1];
            return;
        }
        if merge_up {
            self.sao[idx] = self.sao[idx - self.ctb_cols];
            return;
        }

        let mut s = SaoCtb::default();
        let ncomp = if self.sps.chroma.is_monochrome() {
            1
        } else {
            3
        };
        for c in 0..ncomp {
            let enabled = if c == 0 {
                self.sao_luma
            } else {
                self.sao_chroma
            };
            if !enabled {
                continue;
            }
            // sao_type_idx
            let type_idx = if c == 2 {
                s.type_idx[1] // Cr reuses Cb's type
            } else {
                let bin0 = self.cab.decode_bin(&mut self.ctx.sao_type_idx);

                if bin0 == 0 {
                    0
                } else if self.cab.decode_bypass() == 0 {
                    1
                } else {
                    2
                }
            };
            s.type_idx[c] = type_idx;
            if type_idx == 0 {
                continue;
            }
            let (bit_depth, log2_offset_scale) = if c == 0 {
                (self.bd, self.pps.log2_sao_offset_scale_luma)
            } else {
                (self.bd_c, self.pps.log2_sao_offset_scale_chroma)
            };
            let cmax = sao_offset_abs_max(bit_depth);
            // 4 offset magnitudes (TR, bypass, cMax). The syntax magnitude
            // limit is component-specific; RExt then scales the signed values
            // into the component's reconstructed-sample domain.
            let mut absv = [0i32; 4];
            for v in absv.iter_mut() {
                let mut m = 0;
                while m < cmax && self.cab.decode_bypass() != 0 {
                    m += 1;
                }
                *v = m;
            }
            if type_idx == 1 {
                // band: signs for nonzero, then band position
                for dst in absv.iter_mut() {
                    if *dst != 0 && self.cab.decode_bypass() != 0 {
                        *dst = -*dst;
                    }
                }
                let mut bp = 0u8;
                for _ in 0..5 {
                    bp = (bp << 1) | self.cab.decode_bypass();
                }
                s.band_pos[c] = bp;
            } else {
                // edge: offsets are +,+,-,- by convention; eo_class
                absv[2] = -absv[2];
                absv[3] = -absv[3];
                if c != 2 {
                    let mut eo = 0u8;
                    for _ in 0..2 {
                        eo = (eo << 1) | self.cab.decode_bypass();
                    }
                    s.eo_class[c] = eo;
                } else {
                    s.eo_class[2] = s.eo_class[1];
                }
            }
            scale_sao_offsets(&mut absv, log2_offset_scale);
            s.offsets[c] = absv;
        }
        self.sao[idx] = s;
    }

    fn apply_deblocking(
        &mut self,
        pool: Option<&crate::threadpool::ThreadPool>,
    ) -> Result<(), DecodeError> {
        // Move planes out first so the immutable borrows in `ctx` (qp_y_map,
        // tqb) don't conflict with taking `&mut self.y/cb/cr`.
        let y = self.y.take_vec();
        let cb = self.cb.take_vec();
        let cr = self.cr.take_vec();
        let ctx = crate::deblock::DeblockCtx {
            exec: self.exec.clone(),
            w: self.w,
            h: self.h,
            cw: self.cw,
            ch: self.ch,
            gw: self.grid_w,
            gh: self.grid_h,
            sub_w: self.sub_w,
            sub_h: self.sub_h,
            bd: self.bd,
            bd_c: self.bd_c,
            chroma_idc: self.sps.chroma_idc,
            cb_qp_offset: self.pps.cb_qp_offset,
            cr_qp_offset: self.pps.cr_qp_offset,
            beta_offset: self.beta_offset_div2 * 2,
            tc_offset: self.tc_offset_div2 * 2,
            deblocking_disabled: self.deblocking_disabled,
            default_qp: self.slice_qp as i16,
            log2_ctb: self.log2_ctb,
            qp_y_map: self.qp_y_map.whole(),
            tqb: if self.pps.transquant_bypass_enabled {
                self.tqb.whole()
            } else {
                &[]
            },
            edge_v: self.edge_v.whole(),
            edge_h: self.edge_h.whole(),
            bs_v: self.bs_v.whole(),
            bs_h: self.bs_h.whole(),
            pcm: self.pcm.whole(),
            slice_idx: if self.slice_lf_across.len() > 2 {
                self.slice_idx.whole()
            } else {
                &[]
            },
            slice_deblock: &self.slice_deblock,
            slice_lf_across: &self.slice_lf_across,
            pcm_loop_filter_disabled: self.sps.pcm_loop_filter_disabled,
            loop_filter_across_slices: self.pps.loop_filter_across_slices,
            tile_grid: match &self.tiles {
                Some(g) if !g.loop_filter_across_tiles => Some(g),
                _ => None,
            },
        };
        let out =
            crate::deblock::apply_deblocking(pool, &ctx, &mut self.deblock_scratch, y, cb, cr)?;
        self.y = crate::plane::Plane::owned(out.y);
        self.cb = crate::plane::Plane::owned(out.cb);
        self.cr = crate::plane::Plane::owned(out.cr);
        Ok(())
    }

    #[inline]
    fn slice_idx_at(&self, px: usize, py: usize) -> u16 {
        if px >= self.w || py >= self.h {
            return 0;
        }
        self.grid_idx(px, py)
            .and_then(|g| self.slice_idx.get(g))
            .copied()
            .unwrap_or(0)
    }

    /// Parallel SAO: flatten per-CTB params and dispatch CTB-row bands across
    /// the pool. Bit-identical to [`Self::apply_sao`]; see
    /// [`crate::sao::apply_sao_parallel`].
    fn apply_sao_parallel(
        &mut self,
        pool: &crate::threadpool::ThreadPool,
    ) -> Result<(), DecodeError> {
        let mut params = try_vec![
            crate::sao::SaoCtbParams::default();
            self.sao.len(),
            "parallel SAO parameter map"
        ];
        for (dst, src) in params.iter_mut().zip(self.sao.whole().iter()) {
            *dst = crate::sao::SaoCtbParams {
                type_idx: src.type_idx,
                offsets: src.offsets,
                band_pos: src.band_pos,
                eo_class: src.eo_class,
            };
        }
        let ctx = crate::sao::SaoPlanesCtx {
            exec: self.exec.clone(),
            params: &params,
            ctb_cols: self.ctb_cols,
            ctb_rows: self.ctb_rows,
            log2_ctb: self.log2_ctb,
            w: self.w,
            h: self.h,
            cw: self.cw,
            ch: self.ch,
            sub_w: self.sub_w,
            sub_h: self.sub_h,
            bd: self.bd,
            bd_c: self.bd_c,
            sao_luma: self.sao_luma,
            sao_chroma: self.sao_chroma,
        };
        let y = self.y.take_vec();
        let cb = self.cb.take_vec();
        let cr = self.cr.take_vec();
        let (y, cb, cr) = crate::sao::apply_sao_parallel(pool, &ctx, y, cb, cr)?;
        self.y = crate::plane::Plane::owned(y);
        self.cb = crate::plane::Plane::owned(cb);
        self.cr = crate::plane::Plane::owned(cr);
        Ok(())
    }

    fn sao_usage(&self) -> ([bool; 3], [bool; 3]) {
        let mut active = [false; 3];
        let mut needs_src = [false; 3];
        for sao in self.sao.whole().iter() {
            if self.sao_luma {
                active[0] |= sao.type_idx[0] != 0;
                needs_src[0] |= sao.type_idx[0] == 2;
            }
            if self.sao_chroma && self.cw != 0 && self.ch != 0 {
                active[1] |= sao.type_idx[1] != 0;
                active[2] |= sao.type_idx[2] != 0;
                needs_src[1] |= sao.type_idx[1] == 2;
                needs_src[2] |= sao.type_idx[2] == 2;
            }
        }
        (active, needs_src)
    }

    fn has_loop_filter_exempt_blocks(&self) -> bool {
        // Only a PPS that enables transquant bypass can mark any TQB blocks.
        (self.pps.transquant_bypass_enabled && self.tqb.whole().iter().any(|&b| b))
            || (self.sps.pcm_loop_filter_disabled && self.pcm.whole().iter().any(|&b| b))
    }

    /// Whether SAO edge-offset must honour slice/tile/PCM/TQB boundary
    /// availability (§8.7.3.2). False for the common single-slice, no-tile,
    /// no-PCM picture, where the fast SIMD/scalar EO path is exact.
    fn sao_boundary_restricted(&self) -> bool {
        // Entry 0 is reserved, and dependent segments share their parent's
        // entry. With only one independent slice, no neighbor can cross a
        // slice boundary regardless of the filtering flags.
        if self.slice_lf_across.len() > 2
            && (!self.pps.loop_filter_across_slices || self.slice_lf_across.iter().any(|&f| !f))
        {
            return true;
        }
        if let Some(g) = &self.tiles
            && !g.loop_filter_across_tiles
        {
            return true;
        }
        self.has_loop_filter_exempt_blocks()
    }

    /// Build the boundary map view used by the gated SAO edge-offset path.
    fn sao_boundary(&self) -> crate::sao::SaoBoundary<'_> {
        crate::sao::SaoBoundary {
            gw: self.grid_w,
            log2_ctb: self.log2_ctb,
            sub_w: self.sub_w,
            sub_h: self.sub_h,
            slice_idx: self.slice_idx.whole(),
            tqb: self.tqb.whole(),
            pcm: self.pcm.whole(),
            loop_filter_across_slices: self.pps.loop_filter_across_slices
                && self.slice_lf_across.iter().all(|&f| f),
            loop_filter_across_tiles: self
                .tiles
                .as_ref()
                .is_none_or(|g| g.loop_filter_across_tiles),
            pcm_loop_filter_disabled: self.sps.pcm_loop_filter_disabled,
            tile_grid: self.tiles.as_deref(),
        }
    }

    fn apply_sao(&mut self) -> Result<(), DecodeError> {
        let ctb = 1usize << self.log2_ctb;
        let (active, needs_src) = self.sao_usage();
        if !active.iter().any(|&x| x) {
            return Ok(());
        }

        // Only EO needs an untouched source snapshot. BO is pointwise and can
        // run in place, avoiding full-plane clones for common BO-only pictures.
        let orig_y = if needs_src[0] {
            let mut snapshot = try_vec![0u16; self.y.len(), "SAO luma snapshot"];
            snapshot.copy_from_slice(self.y.whole());
            Some(snapshot)
        } else {
            None
        };
        let orig_cb = if needs_src[1] {
            let mut snapshot = try_vec![0u16; self.cb.len(), "SAO Cb snapshot"];
            snapshot.copy_from_slice(self.cb.whole());
            Some(snapshot)
        } else {
            None
        };
        let orig_cr = if needs_src[2] {
            let mut snapshot = try_vec![0u16; self.cr.len(), "SAO Cr snapshot"];
            snapshot.copy_from_slice(self.cr.whole());
            Some(snapshot)
        } else {
            None
        };

        let restricted = self.sao_boundary_restricted();
        // Take the planes out so the boundary map borrows (slice_idx/tqb/pcm/
        // tiles) don't conflict with the &mut plane writes on the gated path.
        let mut y = self.y.take_vec();
        let mut cb = self.cb.take_vec();
        let mut cr = self.cr.take_vec();
        let bnd = self.sao_boundary();
        let (w, h, cw, ch) = (self.w, self.h, self.cw, self.ch);
        let (bd, bd_c) = (self.bd, self.bd_c);
        let (sub_w, sub_h) = (self.sub_w, self.sub_h);
        let (gw, gh) = (self.grid_w, self.grid_h);
        let exec = self.exec.clone();

        // §8.7.3.1: transquant-bypass CUs, and I_PCM CUs when
        // pcm_loop_filter_disabled, are exempt from SAO. Snapshot the exempt
        // sample values before filtering and substitute them back afterwards;
        // the gated edge-offset kernel already leaves an exempt centre untouched,
        // but the pointwise band-offset kernel does not, so the revert makes both
        // uniform. Only built when a CU is actually exempt.
        let sao_suppress = self.has_loop_filter_exempt_blocks();
        let (sao_supp, sao_snap_y, sao_snap_cb, sao_snap_cr) = if sao_suppress {
            let supp: Vec<bool> = (0..gw * gh)
                .map(|g| {
                    self.tqb.get(g).copied().unwrap_or(false)
                        || (self.sps.pcm_loop_filter_disabled
                            && self.pcm.get(g).copied().unwrap_or(false))
                })
                .collect();
            (supp, y.clone(), cb.clone(), cr.clone())
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        for ry in 0..self.ctb_rows {
            for rx in 0..self.ctb_cols {
                let idx = ry * self.ctb_cols + rx;
                let sao = self.sao[idx];
                let x0 = rx * ctb;
                let y0 = ry * ctb;

                // Luma
                if self.sao_luma && sao.type_idx[0] != 0 {
                    let x_end = (x0 + ctb).min(w);
                    let y_end = (y0 + ctb).min(h);
                    match sao.type_idx[0] {
                        1 => (exec.sao_band_offset_inplace)(
                            &mut y[..],
                            w,
                            x0,
                            y0,
                            x_end,
                            y_end,
                            &sao.offsets[0],
                            sao.band_pos[0],
                            bd,
                        ),
                        2 => {
                            let src = orig_y.as_deref().expect("SAO EO requires luma snapshot");
                            if restricted {
                                crate::sao::apply_sao_edge_offset_gated(
                                    &mut y[..],
                                    src,
                                    w,
                                    h,
                                    x0,
                                    y0,
                                    x_end,
                                    y_end,
                                    &sao.offsets[0],
                                    sao.eo_class[0],
                                    bd,
                                    &|cx, cy, nx, ny| bnd.luma_neighbor_ok(cx, cy, nx, ny),
                                );
                            } else {
                                (exec.sao_plane)(
                                    &mut y[..],
                                    src,
                                    w,
                                    h,
                                    x0,
                                    y0,
                                    x_end,
                                    y_end,
                                    2,
                                    &sao.offsets[0],
                                    sao.band_pos[0],
                                    sao.eo_class[0],
                                    bd,
                                );
                            }
                        }
                        _ => {}
                    }
                }
                // Chroma (Cb, Cr share eo_class)
                if self.sao_chroma {
                    let cx0 = x0 / sub_w;
                    let cy0 = y0 / sub_h;
                    let cx_end = ((x0 + ctb) / sub_w).min(cw);
                    let cy_end = ((y0 + ctb) / sub_h).min(ch);

                    for (plane_i, (buf, src_opt)) in
                        [(&mut cb, orig_cb.as_deref()), (&mut cr, orig_cr.as_deref())]
                            .into_iter()
                            .enumerate()
                    {
                        let ci = 1 + plane_i;
                        match sao.type_idx[ci] {
                            1 => (exec.sao_band_offset_inplace)(
                                &mut buf[..],
                                cw,
                                cx0,
                                cy0,
                                cx_end,
                                cy_end,
                                &sao.offsets[ci],
                                sao.band_pos[ci],
                                bd_c,
                            ),
                            2 => {
                                let src = src_opt.expect("SAO EO requires chroma snapshot");
                                if restricted {
                                    crate::sao::apply_sao_edge_offset_gated(
                                        &mut buf[..],
                                        src,
                                        cw,
                                        ch,
                                        cx0,
                                        cy0,
                                        cx_end,
                                        cy_end,
                                        &sao.offsets[ci],
                                        sao.eo_class[ci],
                                        bd_c,
                                        &|ccx, ccy, ncx, ncy| {
                                            bnd.chroma_neighbor_ok(ccx, ccy, ncx, ncy)
                                        },
                                    );
                                } else {
                                    (exec.sao_plane)(
                                        &mut buf[..],
                                        src,
                                        cw,
                                        ch,
                                        cx0,
                                        cy0,
                                        cx_end,
                                        cy_end,
                                        2,
                                        &sao.offsets[ci],
                                        sao.band_pos[ci],
                                        sao.eo_class[ci],
                                        bd_c,
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if sao_suppress {
            for gy in 0..gh {
                for gx in 0..gw {
                    if !sao_supp[gy * gw + gx] {
                        continue;
                    }
                    for dy in 0..4 {
                        let ly = gy * 4 + dy;
                        if ly >= h {
                            break;
                        }
                        for dx in 0..4 {
                            let lx = gx * 4 + dx;
                            if lx >= w {
                                break;
                            }
                            y[ly * w + lx] = sao_snap_y[ly * w + lx];
                        }
                    }
                }
            }
            // Chroma: an exempt luma CU covers the co-located chroma samples.
            for cy in 0..ch {
                let ly = cy * sub_h;
                for cx in 0..cw {
                    let lx = cx * sub_w;
                    if sao_supp
                        .get((ly / 4) * gw + (lx / 4))
                        .copied()
                        .unwrap_or(false)
                    {
                        cb[cy * cw + cx] = sao_snap_cb[cy * cw + cx];
                        cr[cy * cw + cx] = sao_snap_cr[cy * cw + cx];
                    }
                }
            }
        }
        self.y = crate::plane::Plane::owned(y);
        self.cb = crate::plane::Plane::owned(cb);
        self.cr = crate::plane::Plane::owned(cr);
        Ok(())
    }

    fn coding_quadtree(&mut self, x0: usize, y0: usize, log2_cb: u32, depth: u8) {
        let cb_size = 1usize << log2_cb;
        let in_pic = x0 + cb_size <= self.w && y0 + cb_size <= self.h;
        let can_split = log2_cb > self.log2_min_cb;
        let split = if in_pic && can_split {
            // read split_cu_flag with neighbor-depth context
            let ctx_inc = self.split_cu_ctx(x0, y0, depth);
            self.cab.decode_bin(&mut self.ctx.split_cu_flag[ctx_inc]) != 0
        } else {
            can_split && !in_pic
        };

        // H.265 §7.3.8.4 resets the two CU-level QP syntax states at
        // independent coding-quadtree depths, before descending into children.
        // Treating chroma-QP offsets as if they shared diff_cu_qp_delta_depth
        // keeps a stale flag across groups and skips a CABAC syntax element.
        if self.pps.cu_qp_delta_enabled && log2_cb >= self.log2_qg {
            self.is_cu_qp_delta_coded = false;
            self.cu_qp_delta_val = 0;
        }
        if self.cu_chroma_qp_offset_enabled && log2_cb >= self.log2_chroma_qp_offset {
            self.is_cu_chroma_qp_offset_coded = false;
            self.cu_chroma_qp_offset_cb = 0;
            self.cu_chroma_qp_offset_cr = 0;
        }

        if split {
            let half = cb_size / 2;
            let d = depth + 1;
            self.coding_quadtree(x0, y0, log2_cb - 1, d);
            if x0 + half < self.w {
                self.coding_quadtree(x0 + half, y0, log2_cb - 1, d);
            }
            if y0 + half < self.h {
                self.coding_quadtree(x0, y0 + half, log2_cb - 1, d);
            }
            if x0 + half < self.w && y0 + half < self.h {
                self.coding_quadtree(x0 + half, y0 + half, log2_cb - 1, d);
            }
        } else {
            self.set_ct_depth(x0, y0, cb_size, depth);
            self.coding_unit(x0, y0, log2_cb);
        }
    }

    fn split_cu_ctx(&self, x0: usize, y0: usize, depth: u8) -> usize {
        let mut inc = 0;
        if x0 >= 4
            && self.same_tile(x0 - 1, y0)
            && self.same_slice(x0 - 1, y0)
            && let Some(g) = self.grid_idx(x0 - 1, y0)
            && self.decoded[g]
            && self.ct_depth[g] as usize > depth as usize
        {
            inc += 1;
        }
        if y0 >= 4
            && self.same_tile(x0, y0 - 1)
            && self.same_slice(x0, y0 - 1)
            && let Some(g) = self.grid_idx(x0, y0 - 1)
            && self.decoded[g]
            && self.ct_depth[g] as usize > depth as usize
        {
            inc += 1;
        }
        inc
    }

    fn set_ct_depth(&mut self, x0: usize, y0: usize, size: usize, depth: u8) {
        // Coding-tree leaves do not overlap. When the top-left cell already has
        // the requested value, the complete fresh leaf still contains the
        // initialization value, so avoid touching the metadata rows at all.
        if self
            .grid_idx(x0, y0)
            .is_some_and(|g| self.ct_depth[g] == depth)
        {
            return;
        }
        fill_grid_rect(
            &mut self.ct_depth,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            size,
            size,
            depth,
        );
    }

    fn coding_unit(&mut self, x0: usize, y0: usize, log2_cb: u32) {
        // Initialize the luma QP predictor at the top-left CU of a QP group.
        // The coded-state resets themselves happen at their normative, and
        // potentially different, coding-quadtree depths in coding_quadtree().
        let qg_mask = !((1usize << self.log2_qg) - 1);
        let xqg = x0 & qg_mask;
        let yqg = y0 & qg_mask;
        if x0 == xqg && y0 == yqg {
            self.cur_qp = clamp_qpy(self.predict_qp(xqg, yqg), self.bd);
        }

        // cu_transquant_bypass_flag (HEVC §7.3.8.5) is the first CU syntax
        // element. It precedes cu_skip_flag / pred_mode_flag even for inter and
        // SCC current-picture-reference CUs. Decoding it after those flags shifts
        // the CABAC engine before either the residual or palette syntax is reached.
        self.cu_tqb = if self.pps.transquant_bypass_enabled {
            self.cab.decode_bin(&mut self.ctx.cu_transquant_bypass_flag) != 0
        } else {
            false
        };
        if self.cu_tqb {
            let cb = 1usize << log2_cb;
            self.set_tqb(x0, y0, cb);
        }

        // cu_skip_flag and pred_mode_flag are present only in P/B slices.
        // SCC current-picture referencing changes the reference lists used by an
        // inter CU; it does not add these syntax elements to an I slice.
        if self.slice_type != crate::inter::SLICE_I {
            let skip = self.decode_cu_skip_flag(x0, y0);
            if skip {
                self.decode_inter_cu(x0, y0, log2_cb, true);
                return;
            }
            let pred_mode_intra = self.cab.decode_bin(&mut self.ctx.pred_mode_flag) != 0;
            if !pred_mode_intra {
                self.decode_inter_cu(x0, y0, log2_cb, false);
                return;
            }
        }

        // palette_mode_flag (§7.3.8.5, SCC): an intra CU coded as a palette
        // block. Present when palette_mode_enabled_flag is set and
        // log2CbSize <= MaxTbLog2SizeY (§7.3.8.5), i.e. the CU is no larger than
        // the maximum transform block.
        if self.sps.palette_mode_enabled
            && log2_cb <= self.sps.log2_max_tb
            && self.cab.decode_bin(&mut self.ictx.palette_mode_flag) != 0
        {
            self.decode_palette_cu(x0, y0, log2_cb);
            return;
        }

        let cb_size = 1usize << log2_cb;
        // For an intra CU at MinCbLog2SizeY, part_mode precedes pcm_flag.
        // PART_NxN excludes PCM; larger intra CUs infer PART_2Nx2N.
        let nxn = if log2_cb == self.log2_min_cb {
            self.cab.decode_bin(&mut self.ctx.part_mode[0]) == 0
        } else {
            false
        };

        // pcm_flag (§7.3.8.5) is present only for PART_2Nx2N after part_mode.
        if !nxn
            && self.sps.pcm_enabled
            && log2_cb >= self.sps.log2_min_pcm_cb
            && log2_cb <= self.sps.log2_max_pcm_cb
            && self.cab.decode_terminate() != 0
        {
            self.decode_pcm_cu(x0, y0, log2_cb);
            return;
        }

        let pu_size = cb_size >> usize::from(nxn);
        let mut luma_modes = [MODE_DC; 4];
        if nxn {
            // HEVC signals all four prev flags before any mode values.
            let prev_flags: [bool; 4] = std::array::from_fn(|_| {
                self.cab
                    .decode_bin(&mut self.ictx.prev_intra_luma_pred_flag)
                    != 0
            });
            for (i, (mode, prev_flag)) in luma_modes.iter_mut().zip(prev_flags).enumerate() {
                let pux = x0 + (i & 1) * pu_size;
                let puy = y0 + (i >> 1) * pu_size;
                *mode = self.decode_luma_pu_mode(pux, puy, pu_size, prev_flag);
            }
        } else {
            let prev_flag = self
                .cab
                .decode_bin(&mut self.ictx.prev_intra_luma_pred_flag)
                != 0;
            luma_modes[0] = self.decode_luma_pu_mode(x0, y0, pu_size, prev_flag);
        }

        // intra_chroma_pred_mode (§7.3.8.5): one per CU, except ChromaArrayType
        // == 3 (4:4:4) with NxN partitioning, which codes one per PU — each
        // derived against its own PU's luma mode.
        let n_chroma = if self.sps.chroma_idc == 3 && nxn {
            4
        } else {
            1
        };
        let mut chroma_modes = [MODE_DC; 4];
        let mut chroma_dm = [false; 4];
        if !self.sps.chroma.is_monochrome() {
            for i in 0..n_chroma {
                let (mode, derived_mode) = self.decode_chroma_mode(luma_modes[i]);
                chroma_modes[i] = mode;
                chroma_dm[i] = derived_mode;
            }
            if n_chroma == 1 {
                chroma_modes = [chroma_modes[0]; 4];
                chroma_dm = [chroma_dm[0]; 4];
            }
        }
        let chroma_mode = chroma_modes[0];
        self.cu_chroma_modes = chroma_modes;
        self.cu_chroma_dm = chroma_dm;
        self.cu_intra_nxn = nxn;
        self.cu_intra_x0 = x0;
        self.cu_intra_y0 = y0;
        self.cu_intra_pu = pu_size.max(1);

        // transform_tree
        let intra_split = nxn;
        let max_depth = self.max_trafo_depth_intra + intra_split as u32;
        self.transform_tree(
            x0,
            y0,
            x0,
            y0,
            log2_cb,
            0,
            0,
            &luma_modes,
            chroma_mode,
            intra_split,
            max_depth,
            [false; 2],
            [false; 2],
        );

        // The CU's outer boundary is already marked by its constituent TUs'
        // left/top edges, so only the NxN internal PU split lines need adding.
        if nxn {
            let half = cb_size / 2;
            self.mark_block_edges(x0 + half, y0, half, 2); // internal vertical PU edge
            self.mark_block_edges(x0, y0 + half, half, 2); // internal horizontal PU edge
        }
        let cur_qp = clamp_qpy(self.cur_qp, self.bd);
        self.qp_y_prev = cur_qp;
        self.cur_qp = cur_qp;
        self.set_qp(x0, y0, cb_size, cur_qp);
    }

    /// Decode an I_PCM coding unit (§7.3.8.5 pcm_sample, §8.4.5.2 reconstruction).
    /// The arithmetic engine has just returned 1 for `pcm_flag`; the bitstream is
    /// byte-aligned, raw fixed-length luma then chroma samples are read, scaled
    /// up to the coded bit depth, and written directly into the planes. The
    /// arithmetic engine is re-initialized afterward.
    fn decode_pcm_cu(&mut self, x0: usize, y0: usize, log2_cb: u32) {
        let n = 1usize << log2_cb;
        // Align the raw bit pointer (pcm_alignment_zero_bit padding) — same
        // terminate→align sequence as a WPP/tile sub-stream boundary.
        self.cab.byte_align();

        if !self.defer_pcm_samples(x0, y0, log2_cb) {
            self.read_pcm_samples_into_planes(x0, y0, n);
        }

        // Raw fixed-length reads refill the reservoir in whole-byte batches.
        // Return any prefetched, unconsumed bytes before clearing it; otherwise
        // reinitialisation skips CABAC bytes following the PCM block. The PCM
        // sample count is byte-aligned by construction.
        self.cab.reinit_after_pcm();

        // Bookkeeping: I_PCM CUs are intra (mode irrelevant for prediction but
        // needed for neighbor availability), lossless-like for the deblocking
        // filter when pcm_loop_filter_disabled, and always "decoded".
        self.set_mode(x0, y0, n, MODE_DC);
        self.set_pcm(x0, y0, n);
        self.mark_decoded(x0, y0, n);
        self.mark_block_edges(x0, y0, n, 2);
        // PCM CUs carry no delta QP; QpY stays at the predicted value.
        let cur_qp = clamp_qpy(self.cur_qp, self.bd);
        self.qp_y_prev = cur_qp;
        self.cur_qp = cur_qp;
        self.set_qp(x0, y0, n, cur_qp);
    }

    /// Read the samples of an I_PCM coding unit straight into the planes.
    fn read_pcm_samples_into_planes(&mut self, x0: usize, y0: usize, n: usize) {
        // Luma samples: n×n, each pcm_bit_depth_luma bits, scaled to bd.
        let pbd_y = (self.sps.pcm_bit_depth_luma as u32).min(self.bd as u32);
        let shift_y = self.bd as u32 - pbd_y;
        let w = self.w;
        for yy in 0..n {
            let py = y0 + yy;
            if py >= self.h {
                // Still must consume the bits to stay in sync.
                for _ in 0..n {
                    self.cab.read_pcm_bits(pbd_y);
                }
                continue;
            }
            for xx in 0..n {
                let s = self.cab.read_pcm_bits(pbd_y);
                let px = x0 + xx;
                if px < w {
                    self.y[py * w + px] = (s << shift_y) as u16;
                }
            }
        }

        // Chroma samples (skipped for monochrome).
        if !self.sps.chroma.is_monochrome() {
            let cn_w = n / self.sub_w;
            let cn_h = n / self.sub_h;
            let cx0 = x0 / self.sub_w;
            let cy0 = y0 / self.sub_h;
            let pbd_c = (self.sps.pcm_bit_depth_chroma as u32).min(self.bd_c as u32);
            let shift_c = self.bd_c as u32 - pbd_c;
            let cw = self.cw;
            for (is_cr, plane_is_cr) in [false, true].into_iter().enumerate() {
                let _ = is_cr;
                for yy in 0..cn_h {
                    let py = cy0 + yy;
                    let in_pic = py < self.ch;
                    for xx in 0..cn_w {
                        let s = self.cab.read_pcm_bits(pbd_c);
                        if !in_pic {
                            continue;
                        }
                        let px = cx0 + xx;
                        if px < cw {
                            let v = (s << shift_c) as u16;
                            if plane_is_cr {
                                self.cr[py * cw + px] = v;
                            } else {
                                self.cb[py * cw + px] = v;
                            }
                        }
                    }
                }
            }
        }
    }

    fn set_pcm(&mut self, x0: usize, y0: usize, size: usize) {
        fill_grid_rect(
            &mut self.pcm,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            size,
            size,
            true,
        );
    }

    /// Mark the left (vertical) and top (horizontal) boundaries of the block
    /// `[x0,x0+size) × [y0,y0+size)` as deblock filter edges with the given
    /// boundary strength. Only edges on the 8-sample grid are ever *filtered*
    /// (checked at filter time), but every TU/PU/CU boundary is recorded so the
    /// filter can distinguish real block edges from transform-interior 8-grid
    /// lines. For an all-intra picture `bs` is 2 (§8.7.2.4 rule: a boundary with
    /// an intra block on either side has Bs = 2).
    /// Mark the left/top boundaries that fall on the deblocking grid.
    /// Mirrors de265's `markTransformBlockBoundary` leaf case: every TU leaf
    /// (and, for CUs without a transform tree, the CB itself) contributes its
    /// left and top edge as a transform edge.
    fn mark_tu_edges(&mut self, x0: usize, y0: usize, size: usize) {
        let gw = self.grid_w;
        if x0 > 0 && x0 < self.w && x0.is_multiple_of(8) {
            let gx = x0 / 4;
            let y_end = (y0 + size).min(self.h);
            let mut g = (y0 / 4) * gw + gx;
            let mut yy = y0;
            while yy < y_end {
                self.tu_edge_v[g] = true;
                g += gw;
                yy += 4;
            }
        }
        if y0 > 0 && y0 < self.h && y0.is_multiple_of(8) {
            let x_end = (x0 + size).min(self.w);
            let mut g = (y0 / 4) * gw + x0 / 4;
            let mut xx = x0;
            while xx < x_end {
                self.tu_edge_h[g] = true;
                g += 1;
                xx += 4;
            }
        }
    }

    /// Mark an internal prediction-unit vertical boundary (left edge of a PU
    /// that starts inside its CU) so `finalize_coeff_bs` evaluates its inter
    /// boundary strength even if it is not a transform edge.
    fn mark_pu_edge_v(&mut self, x0: usize, y0: usize, height: usize) {
        if x0 == 0 || x0 >= self.w || !x0.is_multiple_of(8) {
            return;
        }
        let gw = self.grid_w;
        let gx = x0 / 4;
        let y_end = (y0 + height).min(self.h);
        let mut g = (y0 / 4) * gw + gx;
        let mut yy = y0;
        while yy < y_end {
            // A decoder of intra slices only has no such map.
            if let Some(edge) = self.pu_edge_v.get_mut(g) {
                *edge = true;
            }
            g += gw;
            yy += 4;
        }
    }

    /// Mark an internal prediction-unit horizontal boundary (top edge of a PU
    /// that starts inside its CU).
    fn mark_pu_edge_h(&mut self, x0: usize, y0: usize, width: usize) {
        if y0 == 0 || y0 >= self.h || !y0.is_multiple_of(8) {
            return;
        }
        let gw = self.grid_w;
        let x_end = (x0 + width).min(self.w);
        let mut g = (y0 / 4) * gw + x0 / 4;
        let mut xx = x0;
        while xx < x_end {
            if let Some(edge) = self.pu_edge_h.get_mut(g) {
                *edge = true;
            }
            g += 1;
            xx += 4;
        }
    }

    /// Record that the transform block at (x0,y0) carries nonzero luma
    /// coefficients, over its whole 4×4-grid footprint.
    fn set_nz_coeff(&mut self, x0: usize, y0: usize, size: usize) {
        fill_grid_rect(
            &mut self.nz_coeff,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            size,
            size,
            true,
        );
    }

    /// Final deblock BS derivation (§8.7.2.4), run once per picture before the
    /// filter, mirroring de265's `derive_boundaryStrength`:
    /// - either side of an edge intra-predicted → BS 2 (this catches edges where
    ///   the intra block is the P side, which per-TU marking cannot see);
    /// - else, a transform edge with nonzero luma coefficients on either side →
    ///   BS 1.
    fn finalize_coeff_bs(&mut self) {
        // In an all-intra picture every TU/PU boundary was assigned BS=2 as it
        // was decoded. The post-picture inter/coefficient derivation would only
        // rescan the complete metadata grid without changing anything.
        if !self.may_have_inter || self.motion.whole().iter().all(|mi| mi.is_intra) {
            return;
        }
        let gw = self.grid_w;
        let gh = self.grid_h;
        let motion = self.motion.whole().get(..gw * gh);
        let nz_coeff = self.nz_coeff.whole();

        // Only the 8-sample grid is filtered. A vertical edge uses every
        // 4-sample row, but only even columns in the metadata grid. A
        // horizontal edge uses every column, but only even rows.
        let directions = [
            (
                (0..gh).step_by(1),
                (2..gw).step_by(2),
                1,
                self.tu_edge_v.whole(),
                self.pu_edge_v.whole(),
                self.bs_v.whole_mut(),
                self.edge_v.whole_mut(),
            ),
            (
                (2..gh).step_by(2),
                (0..gw).step_by(1),
                gw,
                self.tu_edge_h.whole(),
                self.pu_edge_h.whole(),
                self.bs_h.whole_mut(),
                self.edge_h.whole_mut(),
            ),
        ];
        for (rows, cols, neighbor_step, tu_edge, pu_edge, bs, edge) in directions {
            for row in rows {
                let base = row * gw;
                for col in cols.clone() {
                    let q = base + col;
                    if bs[q] >= 2 || !(tu_edge[q] || pu_edge[q]) {
                        continue;
                    }
                    let p = q - neighbor_step;
                    let motion_pair = motion.map(|m| (&m[p], &m[q]));
                    if motion_pair.is_some_and(|(p, q)| p.is_intra || q.is_intra) {
                        bs[q] = 2;
                        edge[q] = true;
                    } else if bs[q] == 0
                        && ((tu_edge[q] && (nz_coeff[p] || nz_coeff[q]))
                            || motion_pair.is_some_and(|(p, q)| inter_motion_differs(p, q)))
                    {
                        bs[q] = 1;
                        edge[q] = true;
                    }
                }
            }
        }
    }

    fn mark_block_edges(&mut self, x0: usize, y0: usize, size: usize, bs: u8) {
        let gw = self.grid_w;
        // Left vertical edge: the column of 4×4 cells at x0, for each row. The
        // grid column is fixed (x0/4), so step the row index directly instead of
        // recomputing `grid_idx` (bounds + mul) every iteration.
        if x0 > 0 && x0 < self.w && x0.is_multiple_of(8) {
            let gx = x0 / 4;
            let y_end = (y0 + size).min(self.h);
            let mut g = (y0 / 4) * gw + gx;
            let mut yy = y0;
            while yy < y_end {
                self.edge_v[g] = true;
                if bs > self.bs_v[g] {
                    self.bs_v[g] = bs;
                }
                g += gw;
                yy += 4;
            }
        }
        // Top horizontal edge: the grid row is fixed (y0/4), step columns.
        if y0 > 0 && y0 < self.h && y0.is_multiple_of(8) {
            let x_end = (x0 + size).min(self.w);
            let base = (y0 / 4) * gw;
            let mut g = base + x0 / 4;
            let mut xx = x0;
            while xx < x_end {
                self.edge_h[g] = true;
                if bs > self.bs_h[g] {
                    self.bs_h[g] = bs;
                }
                g += 1;
                xx += 4;
            }
        }
    }

    /// Record the slice index over a block (for prediction/context
    /// availability and cross-slice loop-filter gating).
    fn set_slice_idx(&mut self, x0: usize, y0: usize, size: usize) {
        // Single independent slice: the array stays uniformly 0, so any pair of
        // cells compares equal (same slice). Ownership writes are pure overhead
        // in the common case, so skip them until a second slice appears.
        if self.cur_slice_idx <= 1 {
            return;
        }
        fill_slice_owner_rect(
            &mut self.slice_idx,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            size,
            size,
            self.cur_slice_idx,
        );
    }

    #[inline]
    fn grid_idx(&self, x: usize, y: usize) -> Option<usize> {
        if x >= self.w || y >= self.h {
            return None;
        }
        let idx = (y / 4).checked_mul(self.grid_w)?.checked_add(x / 4)?;
        (idx < self.decoded.len()).then_some(idx)
    }

    fn predict_qp(&self, xqg: usize, yqg: usize) -> i32 {
        let ctb = 1usize << self.log2_ctb;
        let ctb_x = (xqg / ctb) * ctb;
        let ctb_y = (yqg / ctb) * ctb;

        // WPP (HEVC §8.6.1): the first QG of a CTB row resets qPY_PRED to
        // SliceQpY. With tiles the row is tile-relative (HM), so the reset is at
        // the first QG of the row within the tile.
        let row_start_col = match &self.tiles {
            Some(g) => g.tile_col_start(xqg / ctb) * ctb,
            None => 0,
        };
        let first_in_ctb_row = xqg == row_start_col && (yqg & (ctb - 1)) == 0;
        if self.pps.entropy_coding_sync_enabled && first_in_ctb_row {
            return self.slice_qp;
        }

        // qPY_A: left neighbor, must be in same CTB
        let qp_a = if xqg >= 1 && (xqg - 1) >= ctb_x {
            self.grid_idx(xqg - 1, yqg)
                .and_then(|g| self.qp_y_map.get(g))
                .copied()
                .map(i32::from)
                .unwrap_or(self.qp_y_prev)
        } else {
            self.qp_y_prev
        };
        // qPY_B: above neighbor, must be in same CTB
        let qp_b = if yqg >= 1 && (yqg - 1) >= ctb_y {
            self.grid_idx(xqg, yqg - 1)
                .and_then(|g| self.qp_y_map.get(g))
                .copied()
                .map(i32::from)
                .unwrap_or(self.qp_y_prev)
        } else {
            self.qp_y_prev
        };
        debug_assert!((qpy_min(self.bd)..=51).contains(&qp_a));
        debug_assert!((qpy_min(self.bd)..=51).contains(&qp_b));
        (qp_a + qp_b + 1) >> 1
    }

    fn set_qp(&mut self, x0: usize, y0: usize, size: usize, qp: i32) {
        let qp = clamp_qpy(qp, self.bd) as i16;
        // Each CU owns a fresh, non-overlapping grid rectangle. Most still-image
        // streams keep SliceQpY unchanged, matching the map initialization, so
        // this removes a complete per-CU write pass from the common path.
        if self
            .grid_idx(x0, y0)
            .is_some_and(|g| self.qp_y_map[g] == qp)
        {
            return;
        }
        fill_grid_rect(
            &mut self.qp_y_map,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            size,
            size,
            qp,
        );
    }

    fn set_mode(&mut self, x0: usize, y0: usize, size: usize, mode: u8) {
        // PU rectangles are disjoint. DC is also the map's initialization value,
        // so a very common mode needs no metadata write at all.
        if self
            .grid_idx(x0, y0)
            .is_some_and(|g| self.mode_y[g] == mode)
        {
            return;
        }
        fill_grid_rect(
            &mut self.mode_y,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            size,
            size,
            mode,
        );
    }

    fn mark_decoded_rect(&mut self, x0: usize, y0: usize, width: usize, height: usize) {
        // Slice ownership is pre-tagged once for the complete CTB before any CU
        // syntax is parsed. Rewriting it for every reconstructed TU/PU duplicated
        // a large part of the hot metadata traffic.
        fill_grid_rect(
            &mut self.decoded,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            width,
            height,
            true,
        );
    }

    #[inline]
    fn mark_decoded(&mut self, x0: usize, y0: usize, size: usize) {
        self.mark_decoded_rect(x0, y0, size, size);
    }

    fn set_tqb(&mut self, x0: usize, y0: usize, size: usize) {
        fill_grid_rect(
            &mut self.tqb,
            self.grid_w,
            self.grid_h,
            x0,
            y0,
            size,
            size,
            true,
        );
    }

    #[inline]
    fn decode_luma_pu_mode(&mut self, x0: usize, y0: usize, size: usize, prev: bool) -> u8 {
        let val = if prev {
            // mpm_idx is truncated unary with a maximum of two.
            if self.cab.decode_bypass() != 0 {
                1 + self.cab.decode_bypass()
            } else {
                0
            }
        } else {
            self.cab.decode_bypass_bits(5) as u8
        };
        let mode = self.derive_luma_mode(x0, y0, prev, val);
        self.set_mode(x0, y0, size, mode);
        mode
    }

    fn derive_luma_mode(&self, x0: usize, y0: usize, prev: bool, val: u8) -> u8 {
        let cand_a = self.neighbor_mode(x0 as i32 - 1, y0 as i32);
        // An above neighbor in another CTB row always contributes DC.
        let cand_b = if y0 & ((1 << self.log2_ctb) - 1) == 0 {
            MODE_DC
        } else {
            self.neighbor_mode(x0 as i32, y0 as i32 - 1)
        };
        let mpm = mpm_list(cand_a, cand_b);
        if prev {
            mpm[val as usize]
        } else {
            let sorted = sort3_u8(mpm);
            let mut mode = val;
            for &m in sorted.iter() {
                if mode >= m {
                    mode += 1;
                }
            }
            mode
        }
    }

    fn neighbor_mode(&self, x: i32, y: i32) -> u8 {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h {
            return MODE_DC;
        }
        // §8.4.2: a neighbor in a different tile is unavailable and contributes
        // candIntraPredMode = DC. The z-scan/decoded availability of the left and
        // above neighbors is already guaranteed by raster decode order.
        // An earlier prediction unit of this CU can supply a mode before
        // its samples have been reconstructed.
        if !self.same_tile(x as usize, y as usize) {
            return MODE_DC;
        }
        if !self.same_slice(x as usize, y as usize) {
            return MODE_DC;
        }
        if !self.constrained_intra_ok(x as usize, y as usize) {
            return MODE_DC;
        }
        self.grid_idx(x as usize, y as usize)
            .and_then(|g| self.mode_y.get(g))
            .copied()
            .unwrap_or(MODE_DC)
    }

    fn decode_chroma_mode(&mut self, luma_mode: u8) -> (u8, bool) {
        let bin0 = self.cab.decode_bin(&mut self.ictx.intra_chroma_pred_mode);
        let is_derived_mode = bin0 == 0; // syntax value intra_chroma_pred_mode == 4
        let derived = if is_derived_mode {
            luma_mode // DM
        } else {
            let idx = self.cab.decode_bypass_bits(2) as usize;
            let cand = [0u8, 26, 10, 1][idx];
            if cand == luma_mode { 34 } else { cand }
        };
        // HEVC §8.4.3 / Table 8-3: for ChromaArrayType==2 (4:2:2) the derived chroma
        // intra mode is remapped (the asymmetric sampling rotates the angle). This
        // mode drives both the angular prediction and the mode-dependent coefficient
        // scan, so it must match the encoder exactly.
        let mode = if self.sps.chroma_idc == 2 {
            MODE_422_MAP[derived as usize]
        } else {
            derived
        };
        (mode, is_derived_mode)
    }
}

/// HEVC Table 8-3: derived-chroma-mode remap for 4:2:2 (ChromaArrayType==2).
static MODE_422_MAP: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 23, 24, 24, 25, 25,
    26, 27, 27, 28, 28, 29, 29, 30, 31,
];

/// MPM candidate list (§8.4.2).
fn mpm_list(cand_a: u8, cand_b: u8) -> [u8; 3] {
    if cand_a == cand_b {
        if cand_a < 2 {
            [MODE_PLANAR, MODE_DC, 26]
        } else {
            [
                cand_a,
                2 + ((cand_a as i32 + 29) % 32) as u8,
                2 + ((cand_a as i32 - 2 + 1) % 32) as u8,
            ]
        }
    } else {
        let m0 = cand_a;
        let m1 = cand_b;
        let m2 = if m0 != MODE_PLANAR && m1 != MODE_PLANAR {
            MODE_PLANAR
        } else if m0 != MODE_DC && m1 != MODE_DC {
            MODE_DC
        } else {
            26
        };
        [m0, m1, m2]
    }
}

impl<'cab> FullDecoder<'cab> {
    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        x0: usize,
        y0: usize,
        xbase: usize,
        ybase: usize,
        log2_ts: u32,
        depth: u8,
        blk_idx: u8,
        luma_modes: &[u8; 4],
        chroma_mode: u8,
        intra_split: bool,
        max_depth: u32,
        parent_cbf_cb: [bool; 2],
        parent_cbf_cr: [bool; 2],
    ) {
        let split_allowed = log2_ts <= self.log2_max_tb
            && log2_ts > self.log2_min_tb
            && (depth as u32) < max_depth
            && !(intra_split && depth == 0);
        let split = if split_allowed {
            self.cab
                .decode_bin(&mut self.ctx.split_transform_flag[(5 - log2_ts) as usize])
                != 0
        } else {
            log2_ts > self.log2_max_tb || (intra_split && depth == 0)
        };

        // chroma cbf. For ChromaArrayType==2 (4:2:2) there are two stacked chroma
        // TBs, each with its own cbf_cb / cbf_cr, signaled cb[0],cb[1],cr[0],cr[1]
        // (HEVC §7.3.8.8). 4:2:0 / 4:4:4 have one of each.
        let chroma_present = !self.sps.chroma.is_monochrome();
        let _ = depth;
        let n_tb = if self.sps.chroma_idc == 2 { 2 } else { 1 };
        let mut cbf_cb = parent_cbf_cb;
        let mut cbf_cr = parent_cbf_cr;
        if chroma_present && (log2_ts > 2 || self.sps.chroma_idc == 3) {
            // For 4:2:2 (ChromaArrayType==2) the second, lower stacked chroma TB
            // has its own cbf, but that bin is only present at this node when the
            // transform does not split further, or at log2TrafoSize==3 (where luma
            // splits to 4×4 but the chroma stays as two stacked 4×4). At a
            // splitting node with log2TrafoSize>3 only the top cbf is coded and the
            // lower slot mirrors it so the child nodes inherit the same presence
            // gate (§7.3.8.8). Signaling the extra bin there desyncs CABAC.
            let signal_second = self.sps.chroma_idc == 2 && (!split || log2_ts == 3);
            for t in 0..n_tb {
                if t == 1 && !signal_second {
                    cbf_cb[1] = cbf_cb[0];
                    break;
                }
                if depth == 0 || parent_cbf_cb[t] {
                    cbf_cb[t] = self
                        .cab
                        .decode_bin(&mut self.ctx.cbf_chroma[depth.min(4) as usize])
                        != 0;
                }
            }
            for t in 0..n_tb {
                if t == 1 && !signal_second {
                    cbf_cr[1] = cbf_cr[0];
                    break;
                }
                if depth == 0 || parent_cbf_cr[t] {
                    cbf_cr[t] = self
                        .cab
                        .decode_bin(&mut self.ctx.cbf_chroma[depth.min(4) as usize])
                        != 0;
                }
            }
        }

        if split {
            let half = 1usize << (log2_ts - 1);
            self.transform_tree(
                x0,
                y0,
                x0,
                y0,
                log2_ts - 1,
                depth + 1,
                0,
                luma_modes,
                chroma_mode,
                intra_split,
                max_depth,
                cbf_cb,
                cbf_cr,
            );
            self.transform_tree(
                x0 + half,
                y0,
                x0,
                y0,
                log2_ts - 1,
                depth + 1,
                1,
                luma_modes,
                chroma_mode,
                intra_split,
                max_depth,
                cbf_cb,
                cbf_cr,
            );
            self.transform_tree(
                x0,
                y0 + half,
                x0,
                y0,
                log2_ts - 1,
                depth + 1,
                2,
                luma_modes,
                chroma_mode,
                intra_split,
                max_depth,
                cbf_cb,
                cbf_cr,
            );
            self.transform_tree(
                x0 + half,
                y0 + half,
                x0,
                y0,
                log2_ts - 1,
                depth + 1,
                3,
                luma_modes,
                chroma_mode,
                intra_split,
                max_depth,
                cbf_cb,
                cbf_cr,
            );
        } else {
            // cbf_luma: for inter, at the root TU (depth 0) with no chroma
            // residual, cbf_luma is inferred = 1 (an inter block with rqt_root_cbf
            // set must have luma residual); otherwise it is coded (§7.3.8.8).
            let any_chroma = cbf_cb.iter().any(|&b| b) || cbf_cr.iter().any(|&b| b);
            let cbf_luma = if self.cur_cu_inter && depth == 0 && !any_chroma {
                true
            } else {
                self.cab
                    .decode_bin(&mut self.ctx.cbf_luma[if depth == 0 { 1 } else { 0 }])
                    != 0
            };
            self.transform_unit(
                x0,
                y0,
                xbase,
                ybase,
                log2_ts,
                depth,
                blk_idx,
                luma_modes,
                chroma_mode,
                cbf_luma,
                cbf_cb,
                cbf_cr,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_unit(
        &mut self,
        x0: usize,
        y0: usize,
        xbase: usize,
        ybase: usize,
        log2_ts: u32,
        depth: u8,
        blk_idx: u8,
        luma_modes: &[u8; 4],
        chroma_mode: u8,
        cbf_luma: bool,
        cbf_cb: [bool; 2],
        cbf_cr: [bool; 2],
    ) {
        let chroma_present = !self.sps.chroma.is_monochrome();
        let _ = depth;
        let any_chroma = cbf_cb.iter().any(|&b| b) || cbf_cr.iter().any(|&b| b);
        let need_qp = cbf_luma || any_chroma;

        // tu_residual_act_flag is TU-local and appears before delta_qp().
        // Its presence depends on the raw intra_chroma_pred_mode syntax (value
        // 4, derived mode), not merely on the resolved chroma direction.
        let tu_act = self.decode_tu_act_flag(need_qp);

        // ACT combined 4:4:4 residual path: luma and both chroma TBs are the same
        // size and co-located; residuals are jointly inverse-transformed with the
        // colour transform before being added to their predictions.
        if tu_act {
            self.transform_unit_act(
                x0,
                y0,
                log2_ts,
                blk_idx,
                luma_modes,
                chroma_mode,
                cbf_luma,
                cbf_cb,
                cbf_cr,
                need_qp,
            );
            return;
        }

        // Record this TU's boundaries for the deblocking filter (§8.7.2.4).
        // Intra TU boundaries are BS 2 directly. For inter, BS 1 from
        // coefficients is derived after the slice in `finalize_coeff_bs`, which
        // needs (a) transform-edge positions and (b) the per-block nonzero *luma*
        // coefficient flag — either side of a transform edge having coefficients
        // raises BS to 1.
        let tu_size = 1usize << log2_ts;
        if self.cur_cu_inter {
            self.mark_tu_edges(x0, y0, tu_size);
            if cbf_luma {
                self.set_nz_coeff(x0, y0, tu_size);
            }
        } else {
            // Intra boundaries are known to have BS=2 immediately. Recording
            // the same footprint again in tu_edge/nz_coeff only feeds the later
            // inter-only BS derivation and was pure metadata traffic.
            self.mark_block_edges(x0, y0, tu_size, 2);
        }

        // cu_qp_delta
        if self.pps.cu_qp_delta_enabled && need_qp && !self.is_cu_qp_delta_coded {
            self.cu_qp_delta_val = self.decode_cu_qp_delta();
            self.is_cu_qp_delta_coded = true;
            // Recompute QpY for the QG. Keep the arithmetic in i64 so a
            // malformed/fuzzer delta cannot overflow before the final QpY clamp.
            self.cur_qp =
                derive_qpy_from_delta(self.predict_qp_cur(), self.cu_qp_delta_val, self.bd);
        }
        if any_chroma && !self.cu_tqb {
            self.decode_chroma_qp_offset_syntax();
        }

        // luma residual + reconstruction
        let luma_mode = self.luma_mode_at(x0, y0, luma_modes, blk_idx);
        let cross_comp = self.pps.cross_component_prediction_enabled
            && cbf_luma
            && (self.cur_cu_inter || self.chroma_dm_at(x0, y0));
        if cbf_luma {
            let scan = luma_scan(luma_mode, log2_ts);
            let ts_ctx = if self.pps.transform_skip_enabled
                && !self.cu_tqb
                && log2_ts <= self.pps.log2_max_transform_skip_block_size
            {
                Some(0)
            } else {
                None
            };
            let rext = self.rext_residual(luma_mode, true);
            let (transform_skip, max_x, coded_groups, max_abs_level, rdpcm) = residual_coding(
                &mut self.cab,
                &mut self.ctx,
                self.exec.residual_scans,
                log2_ts,
                true,
                scan,
                self.sign_hiding,
                ts_ctx,
                self.cu_tqb,
                &rext,
                &mut self.coeff_scratch,
            );
            self.cur_tu_rdpcm = rdpcm;
            self.luma_block(
                x0,
                y0,
                log2_ts,
                luma_mode,
                max_x + 1,
                coded_groups,
                max_abs_level,
                transform_skip,
                cross_comp,
            );
        } else if !self.cur_cu_inter {
            // prediction only (no residual) still needs to fill rec for neighbors
            self.luma_prediction_block(x0, y0, log2_ts, luma_mode);
        }

        // chroma
        if chroma_present {
            if log2_ts > 2 || self.sps.chroma_idc == 3 {
                self.do_chroma(x0, y0, log2_ts, chroma_mode, cbf_cb, cbf_cr, cross_comp);
            } else if blk_idx == 3 {
                // 4×4 luma TUs: chroma coded once at parent 8×8 (log2=2 chroma)
                self.do_chroma(xbase, ybase, 3, chroma_mode, cbf_cb, cbf_cr, false);
            }
        }
    }

    /// Combined 4:4:4 ACT residual path (§8.6.7). Luma/Cb/Cr TBs are the same
    /// size and co-located. Each component's residual is decoded, dequantized
    /// (with its ACT-adjusted QP), and inverse-transformed independently; the
    /// three residual blocks are then jointly run through the inverse colour
    /// transform before being added to their (already-computed) predictions.
    #[allow(clippy::too_many_arguments)]
    fn transform_unit_act(
        &mut self,
        x0: usize,
        y0: usize,
        log2_ts: u32,
        blk_idx: u8,
        luma_modes: &[u8; 4],
        chroma_mode: u8,
        cbf_luma: bool,
        cbf_cb: [bool; 2],
        cbf_cr: [bool; 2],
        need_qp: bool,
    ) {
        let n = 1usize << log2_ts;
        let n2 = n * n;
        let tu_size = n;
        if self.cur_cu_inter {
            self.mark_tu_edges(x0, y0, tu_size);
            if cbf_luma {
                self.set_nz_coeff(x0, y0, tu_size);
            }
        } else {
            self.mark_block_edges(x0, y0, tu_size, 2);
        }

        // cu_qp_delta (shared with the non-ACT path).
        if self.pps.cu_qp_delta_enabled && need_qp && !self.is_cu_qp_delta_coded {
            self.cu_qp_delta_val = self.decode_cu_qp_delta();
            self.is_cu_qp_delta_coded = true;
            self.cur_qp =
                derive_qpy_from_delta(self.predict_qp_cur(), self.cu_qp_delta_val, self.bd);
        }
        let any_chroma = cbf_cb.iter().any(|&b| b) || cbf_cr.iter().any(|&b| b);
        if any_chroma && !self.cu_tqb {
            self.decode_chroma_qp_offset_syntax();
        }

        let luma_mode = self.luma_mode_at(x0, y0, luma_modes, blk_idx);

        // Three residual buffers (i32). Absent CBF ⇒ zero residual for that
        // component (the colour transform still mixes it with the others).
        let mut r_y = vec![0i32; n2];
        let mut r_cb = vec![0i32; n2];
        let mut r_cr = vec![0i32; n2];

        // ACT-adjusted component QPs. The −5/−5/−3 base is already folded into
        // the parsed pps_act_* offsets; the slice ACT offsets add on top.
        let (act_y, act_cb, act_cr) = if self.pps.pps_slice_act_qp_offsets_present {
            (
                self.pps.pps_act_y_qp_offset + self.slice_act_y_qp_offset,
                self.pps.pps_act_cb_qp_offset + self.slice_act_cb_qp_offset,
                self.pps.pps_act_cr_qp_offset + self.slice_act_cr_qp_offset,
            )
        } else {
            (
                self.pps.pps_act_y_qp_offset,
                self.pps.pps_act_cb_qp_offset,
                self.pps.pps_act_cr_qp_offset,
            )
        };

        if cbf_luma {
            self.decode_residual_into_act(x0, y0, log2_ts, luma_mode, 0, act_y, &mut r_y);
        }
        let cross_comp = self.pps.cross_component_prediction_enabled
            && cbf_luma
            && (self.cur_cu_inter || self.chroma_dm_at(x0, y0));
        // cross_comp_pred(Cb) is placed after luma residual coding and before
        // any Cb residual bins.  It is present even when cbf_cb is zero.
        let cb_scale = if cross_comp {
            self.decode_cross_comp_scale(0)
        } else {
            0
        };
        // Cb (cIdx 1) and Cr (cIdx 2), 4:4:4 so same size, DCT (no DST).
        // 4:4:4 NxN CUs carry per-PU chroma modes: select by TU position so
        // mode-dependent scan and RDPCM decisions match the coded PU.
        let cmode = if self.cur_cu_inter {
            chroma_mode
        } else {
            self.chroma_mode_at(x0, y0)
        };
        if cbf_cb[0] {
            self.decode_residual_into_act(x0, y0, log2_ts, cmode, 1, act_cb, &mut r_cb);
        }
        apply_cross_comp_residual(&mut r_cb, &r_y, self.bd, self.bd_c, cb_scale);

        // The Cr scale syntax follows all Cb residual bins and precedes Cr.
        let cr_scale = if cross_comp {
            self.decode_cross_comp_scale(1)
        } else {
            0
        };
        if cbf_cr[0] {
            self.decode_residual_into_act(x0, y0, log2_ts, cmode, 2, act_cr, &mut r_cr);
        }
        apply_cross_comp_residual(&mut r_cr, &r_y, self.bd, self.bd_c, cr_scale);

        // Inverse colour transform on the co-located residual triples.
        crate::act::inverse_block(&mut r_y, &mut r_cb, &mut r_cr, n2);

        // Predict each component and add its transformed residual.
        self.act_predict_and_add_luma(x0, y0, n, luma_mode, &r_y);
        self.act_predict_and_add_chroma(true, x0, y0, n, chroma_mode, &r_cb);
        self.act_predict_and_add_chroma(false, x0, y0, n, chroma_mode, &r_cr);
    }

    /// Decode + dequant + inverse-transform one component's residual into `out`
    /// (i32, `n×n`) using ACT-adjusted QP. `component` is 0/1/2 for Y/Cb/Cr;
    /// DST-4 applies solely to 4×4 intra luma.
    #[allow(clippy::too_many_arguments)]
    fn decode_residual_into_act(
        &mut self,
        x0: usize,
        y0: usize,
        log2_ts: u32,
        mode: u8,
        component: usize,
        act_qp_offset: i32,
        out: &mut [i32],
    ) {
        let _ = (x0, y0);
        let is_luma = component == 0;
        let n = 1usize << log2_ts;
        let scan = if is_luma {
            luma_scan(mode, log2_ts)
        } else {
            chroma_scan(mode, log2_ts, true)
        };
        let ts_ctx = if self.pps.transform_skip_enabled
            && !self.cu_tqb
            && log2_ts <= self.pps.log2_max_transform_skip_block_size
        {
            Some(if is_luma { 0 } else { 1 })
        } else {
            None
        };
        let rext = self.rext_residual(mode, is_luma);
        let (transform_skip, _max_x, _coded_groups, max_abs_level, rdpcm) = residual_coding(
            &mut self.cab,
            &mut self.ctx,
            self.exec.residual_scans,
            log2_ts,
            is_luma,
            scan,
            self.sign_hiding,
            ts_ctx,
            self.cu_tqb,
            &rext,
            &mut self.coeff_scratch,
        );

        self.cur_tu_rdpcm = rdpcm;
        let (rext_rot, rext_rdpcm) = self.rext_post_ops(transform_skip, n, mode);
        if self.cu_tqb {
            // Lossless: dequant/transform are bypassed; residual = parsed levels.
            for (o, &c) in out[..n * n].iter_mut().zip(self.coeff_scratch.iter()) {
                *o = c;
            }
            apply_rext_residual_ops(&mut out[..n * n], n, rext_rot, rext_rdpcm);
            return;
        }

        // Effective QP under ACT.  The ACT component offset replaces the normal
        // PPS/slice chroma offsets; only the CU chroma-QP-list offset remains in
        // addition (§8.6.1, equations 8-287/8-288).
        let bd = if is_luma { self.bd } else { self.bd_c };
        let qp_input = self.cur_qp + act_qp_offset;
        let qp_prime_c = if is_luma {
            qp_prime(clamp_qpy(qp_input, self.bd), bd)
        } else {
            let cu_offset = if component == 2 {
                self.cu_chroma_qp_offset_cr
            } else {
                self.cu_chroma_qp_offset_cb
            };
            qp_prime(qpc(qp_input + cu_offset, self.sps.chroma_idc, bd), bd)
        };

        let scaling = scaling_matrix_from_lists(
            self.pps.scaling_list.as_ref(),
            self.sps.scaling_list.as_ref(),
            component,
            n,
            self.cur_cu_inter,
            transform_skip,
        );

        let exec = &self.exec;
        if transform_skip {
            dequantize_transform_skip_scaled_into_i32(
                exec,
                &self.coeff_scratch[..n * n],
                n,
                qp_prime_c,
                bd,
                self.sps.extended_precision_processing,
                max_abs_level,
                scaling,
                out,
            );
            apply_rext_residual_ops(&mut out[..n * n], n, rext_rot, rext_rdpcm);
        } else {
            let deq = &mut self.deq_scratch;
            dequantize_scaled_into_i32(
                exec,
                &self.coeff_scratch[..n * n],
                n,
                qp_prime_c,
                bd,
                self.sps.extended_precision_processing,
                max_abs_level,
                scaling,
                &mut deq[..n * n],
            );
            if n == 4 && is_luma && !self.cur_cu_inter {
                inverse_transform_dst4_into_i32(
                    exec,
                    &deq[..n * n],
                    bd,
                    self.sps.extended_precision_processing,
                    out,
                );
            } else {
                inverse_transform_into_i32(
                    exec,
                    &deq[..n * n],
                    n,
                    bd,
                    n,
                    self.sps.extended_precision_processing,
                    out,
                );
            }
        }
    }

    /// Predict luma intra/inter and add the ACT residual into the plane.
    fn act_predict_and_add_luma(&mut self, x0: usize, y0: usize, n: usize, mode: u8, res: &[i32]) {
        if !self.cur_cu_inter {
            self.predict_luma_block_into(x0, y0, n, mode);
        } else {
            self.load_plane_pred_luma(x0, y0, n);
        }
        let stride = self.w;
        let valid_w = self.w.saturating_sub(x0).min(n);
        let valid_h = self.h.saturating_sub(y0).min(n);
        let pred = &self.scratch.pred[..n * n];
        if valid_w != 0
            && valid_h != 0
            && let Some(mut dst) = self.y.block_mut(stride, (x0, y0), (valid_w, valid_h))
        {
            add_residual_into_i32(&self.exec, &mut dst, pred, res, n, self.bd);
        }
        self.mark_decoded(x0, y0, n);
    }

    /// Predict chroma intra/inter and add the ACT residual into the Cb/Cr plane.
    /// In 4:4:4 chroma coordinates equal luma coordinates.
    fn act_predict_and_add_chroma(
        &mut self,
        is_cb: bool,
        x0: usize,
        y0: usize,
        n: usize,
        _mode: u8,
        res: &[i32],
    ) {
        if !self.cur_cu_inter {
            // ACT TUs are luma-sized (4:4:4); x0/y0 are luma coords, so the
            // per-PU chroma-mode lookup applies directly.
            let mode = self.chroma_mode_at(x0, y0);
            self.predict_chroma_block_into(is_cb, x0, y0, n, mode);
        } else {
            self.load_plane_pred_chroma(is_cb, x0, y0, n);
        }
        let stride = self.cw;
        let valid_w = self.cw.saturating_sub(x0).min(n);
        let valid_h = self.ch.saturating_sub(y0).min(n);
        let pred = &self.scratch.pred[..n * n];
        let plane = if is_cb { &mut self.cb } else { &mut self.cr };
        if valid_w != 0
            && valid_h != 0
            && let Some(mut dst) = plane.block_mut(stride, (x0, y0), (valid_w, valid_h))
        {
            add_residual_into_i32(&self.exec, &mut dst, pred, res, n, self.bd_c);
        }
    }

    fn predict_qp_cur(&self) -> i32 {
        // qPY_PRED was stored in cur_qp at QG entry (before delta).
        self.cur_qp
    }

    /// Palette escape samples carry the same CU-level QP syntax as residual
    /// coefficients. SCM places both elements before the palette run map, also
    /// for the inferred all-escape case where no palette index syntax exists.
    fn decode_palette_escape_qp_syntax(&mut self) {
        // delta_qp() is present whenever palette escapes are present, including
        // transquant-bypass CUs. Only chroma_qp_offset() is suppressed by TQB.
        if self.pps.cu_qp_delta_enabled && !self.is_cu_qp_delta_coded {
            self.cu_qp_delta_val = self.decode_cu_qp_delta();
            self.is_cu_qp_delta_coded = true;
            self.cur_qp =
                derive_qpy_from_delta(self.predict_qp_cur(), self.cu_qp_delta_val, self.bd);
        }
        if !self.cu_tqb {
            self.decode_chroma_qp_offset_syntax();
        }
    }

    /// Decode chroma_qp_offset() once for the current chroma-QP-offset group.
    /// This syntax is shared by palette escapes and ordinary transform units.
    fn decode_chroma_qp_offset_syntax(&mut self) {
        if !self.cu_chroma_qp_offset_enabled || self.is_cu_chroma_qp_offset_coded {
            return;
        }

        let flag = self.cab.decode_bin(&mut self.pctx.chroma_qp_offset_flag) != 0;
        let mut idx = 0usize;
        if flag {
            let list_len = self.pps.chroma_qp_offset_list.len();
            while idx + 1 < list_len {
                if self.cab.decode_bin(&mut self.pctx.chroma_qp_offset_idx) == 0 {
                    break;
                }
                idx += 1;
            }
            let (cb, cr) = self
                .pps
                .chroma_qp_offset_list
                .get(idx)
                .copied()
                .unwrap_or((0, 0));
            self.cu_chroma_qp_offset_cb = cb;
            self.cu_chroma_qp_offset_cr = cr;
        } else {
            self.cu_chroma_qp_offset_cb = 0;
            self.cu_chroma_qp_offset_cr = 0;
        }
        self.is_cu_chroma_qp_offset_coded = true;
    }

    /// Decode a palette-mode coding unit (§7.3.8.13, §8.4.4.2): build the CU
    /// palette from predictor reuse + signaled entries, decode the index map
    /// (COPY_INDEX / COPY_ABOVE runs, escape samples), reconstruct the samples,
    /// and update the persistent predictor.
    fn decode_palette_cu(&mut self, x0: usize, y0: usize, log2_cb: u32) {
        let size = 1usize << log2_cb;
        let num_comps = if self.sps.chroma_idc == 0 { 1 } else { 3 };
        let max_pred = self.sps.palette_max_predictor_size as usize;
        let max_size = self.sps.palette_max_size as usize;

        // --- (1) Predictor reuse flags (palette_predictor_run) ---
        let pred_size = self.palette_predictor.size();
        let (reused, num_reused) = {
            let mut b = PaletteBridge {
                cab: &mut self.cab,
                pctx: &mut self.pctx,
            };
            crate::palette::decode_reuse_flags(&mut b, pred_size, max_size)
        };

        // --- (2) num_signaled_palette_entries ---
        let num_signaled = if num_reused < max_size {
            let mut b = PaletteBridge {
                cab: &mut self.cab,
                pctx: &mut self.pctx,
            };
            (crate::palette::read_eg0(&mut b) as usize).min(max_size - num_reused)
        } else {
            0
        };
        let palette_size = (num_reused + num_signaled).min(max_size);

        // Reused predictor entries (in predictor order) form the palette head.
        let mut palette: Vec<[u16; crate::palette::MAX_COMPONENTS]> =
            Vec::with_capacity(palette_size);
        for (k, &r) in reused.iter().enumerate() {
            if r {
                let mut e = [0u16; crate::palette::MAX_COMPONENTS];
                for (c, dst) in e[..num_comps].iter_mut().enumerate() {
                    *dst = self.palette_predictor.entries[c][k];
                }
                palette.push(e);
            }
        }

        // --- (3) new_palette_entries, COMPONENT-MAJOR (§7.3.8.13):
        // for each component, all `num_signaled` fixed-length values. ---
        let new_start = palette.len();
        for _ in 0..num_signaled {
            palette.push([0u16; crate::palette::MAX_COMPONENTS]);
        }
        for c in 0..num_comps {
            let nbits = if c == 0 {
                self.bd as u32
            } else {
                self.bd_c as u32
            };
            for dst in palette[new_start..new_start + num_signaled].iter_mut() {
                dst[c] = self.cab.decode_bypass_bits(nbits) as u16;
            }
        }

        // --- (4) palette_escape_val_present_flag: present only when
        // CurrentPaletteSize != 0 (§7.3.8.13). When the palette is empty the CU
        // is all-escape and the flag is inferred 1. ---
        let escape_present = if palette_size != 0 {
            self.cab.decode_bypass() != 0
        } else {
            true
        };

        // MaxPaletteIndex = CurrentPaletteSize − 1 + escape_present.
        let max_palette_index = palette_size as i64 - 1 + escape_present as i64;

        // --- (5) index values + final-run flag, THEN transpose, THEN delta_qp/
        // chroma_qp_offset, THEN runs (§7.3.8.13 order). ---
        let (transpose, indices) = if max_palette_index > 0 {
            let mpi = max_palette_index as u32;
            let index_data = {
                let mut b = PaletteBridge {
                    cab: &mut self.cab,
                    pctx: &mut self.pctx,
                };
                crate::palette::decode_index_values(&mut b, size * size, mpi)
            };
            let transpose = {
                use crate::palette::PaletteBits;
                let mut b = PaletteBridge {
                    cab: &mut self.cab,
                    pctx: &mut self.pctx,
                };
                b.transpose_flag() != 0
            };
            // delta_qp() / chroma_qp_offset(): only when escapes are present;
            // the helper also applies the transquant-bypass inference.
            if escape_present {
                self.decode_palette_escape_qp_syntax();
            }
            let indices = {
                let mut b = PaletteBridge {
                    cab: &mut self.cab,
                    pctx: &mut self.pctx,
                };
                crate::palette::assign_index_runs(&mut b, size, mpi, &index_data, transpose)
            };
            (transpose, indices)
        } else if max_palette_index == 0 && escape_present && palette_size == 0 {
            // All-escape CU: both luma delta-QP and chroma-QP adjustment remain
            // present even though the index map is entirely inferred.
            self.decode_palette_escape_qp_syntax();
            (false, vec![palette_size as u32; size * size])
        } else {
            (false, vec![0u32; size * size])
        };

        // --- (6) escape values, COMPONENT-MAJOR (§7.3.8.13): for each component,
        // scan all positions and read palette_escape_val at escape samples. ---
        let esc_index = palette_size as u32;
        let mut escapes = vec![[0u16; crate::palette::MAX_COMPONENTS]; size * size];
        if escape_present {
            let (qp_y, qp_cb, qp_cr) = self.palette_escape_qps();
            #[allow(clippy::needless_range_loop)]
            for c in 0..num_comps {
                let (qp, bd) = match c {
                    0 => (qp_y, self.bd),
                    1 => (qp_cb, self.bd_c),
                    _ => (qp_cr, self.bd_c),
                };
                for (i, &idx) in indices.iter().enumerate() {
                    if idx != esc_index {
                        continue;
                    }
                    if c > 0 {
                        let (bx, by) = crate::palette::scan_pos(i, size, false);
                        // §7.3.8.13 tests chroma-sample presence using the
                        // absolute luma coordinates xC/yC, not coordinates
                        // relative to this CU.  Odd-positioned palette CUs
                        // otherwise consume the wrong set of chroma escape
                        // values and shift CABAC at the first such sample.
                        let x_c = x0 + bx;
                        let y_c = y0 + by;
                        let present = match self.sps.chroma_idc {
                            0 => false,
                            1 => x_c & 1 == 0 && y_c & 1 == 0,
                            2 if transpose => y_c & 1 == 0,
                            2 => x_c & 1 == 0,
                            3 => true,
                            _ => false,
                        };
                        if !present {
                            continue;
                        }
                    }
                    let level = if self.cu_tqb {
                        self.cab.decode_bypass_bits(bd as u32) as i32
                    } else {
                        crate::palette::read_egk(
                            &mut PaletteBridge {
                                cab: &mut self.cab,
                                pctx: &mut self.pctx,
                            },
                            3,
                        ) as i32
                    };
                    escapes[i][c] = dequant_escape(level, qp, bd, self.cu_tqb);
                }
            }
        }

        let cu = crate::palette::PaletteCu {
            palette,
            transpose,
            indices,
            escapes,
            escape_index: esc_index,
        };

        // Reconstruct into the planes.
        self.reconstruct_palette(&cu, x0, y0, size, num_comps);

        // Update the persistent predictor from this CU's palette.
        self.palette_predictor
            .update(&cu.palette, &reused, max_pred);

        // Bookkeeping: palette CUs are intra, always "decoded", TU-edge marked.
        self.set_mode(x0, y0, size, MODE_DC);
        self.mark_decoded(x0, y0, size);
        self.mark_block_edges(x0, y0, size, 2);
        let cur_qp = clamp_qpy(self.cur_qp, self.bd);
        self.qp_y_prev = cur_qp;
        self.cur_qp = cur_qp;
        self.set_qp(x0, y0, size, cur_qp);
    }

    /// Per-component QPs used to dequantize palette escape values (§8.4.4.2.2).
    fn palette_escape_qps(&self) -> (i32, i32, i32) {
        let qp_y = qp_prime(clamp_qpy(self.cur_qp, self.bd), self.bd);
        if self.sps.chroma.is_monochrome() {
            return (qp_y, qp_y, qp_y);
        }
        let idc = self.sps.chroma_idc;
        let qp_cb = qp_prime(
            qpc(
                self.cur_qp
                    + self.pps.cb_qp_offset
                    + self.slice_cb_qp_offset
                    + self.cu_chroma_qp_offset_cb,
                idc,
                self.bd_c,
            ),
            self.bd_c,
        );
        let qp_cr = qp_prime(
            qpc(
                self.cur_qp
                    + self.pps.cr_qp_offset
                    + self.slice_cr_qp_offset
                    + self.cu_chroma_qp_offset_cr,
                idc,
                self.bd_c,
            ),
            self.bd_c,
        );
        (qp_y, qp_cb, qp_cr)
    }

    /// Write a decoded palette CU into the Y/Cb/Cr planes (§8.4.4.2).
    fn reconstruct_palette(
        &mut self,
        cu: &crate::palette::PaletteCu,
        x0: usize,
        y0: usize,
        size: usize,
        num_comps: usize,
    ) {
        let cx0 = x0 / self.sub_w;
        let cy0 = y0 / self.sub_h;
        let strides = [self.w, self.cw, self.cw];
        let dims = [(self.w, self.h), (self.cw, self.ch), (self.cw, self.ch)];
        let origins = [(x0, y0), (cx0, cy0), (cx0, cy0)];
        let sub = [
            (1usize, 1usize),
            (self.sub_w, self.sub_h),
            (self.sub_w, self.sub_h),
        ];
        crate::palette::reconstruct(
            cu,
            size,
            num_comps,
            [&mut self.y, &mut self.cb, &mut self.cr],
            strides,
            dims,
            origins,
            sub,
        );
    }

    /// Decode TU-local `tu_residual_act_flag` (§7.3.8.10). The flag is present
    /// only for a TU carrying residual data and when ACT is enabled for 4:4:4,
    /// with inter prediction or the exact intra derived-chroma-mode condition.
    fn decode_tu_act_flag(&mut self, residual_present: bool) -> bool {
        if !residual_present
            || !self.pps.residual_adaptive_colour_transform_enabled
            || self.sps.chroma_idc != 3
        {
            return false;
        }

        let syntax_present = self.cur_cu_inter
            || if self.cu_intra_nxn {
                self.cu_chroma_dm.iter().all(|&derived| derived)
            } else {
                self.cu_chroma_dm[0]
            };
        if !syntax_present {
            return false;
        }

        let coded = self.cab.decode_bin(&mut self.ictx.cu_residual_act_flag) != 0;
        // A conforming stream signals zero for transquant-bypass when luma and
        // chroma bit depths differ. Still consume the syntax bin, but do not
        // apply the non-orthonormal transform to malformed input.
        coded && !(self.cu_tqb && self.bd != self.bd_c)
    }

    /// Decode one `cross_comp_pred()` scaling factor for Cb (`component=0`) or
    /// Cr (`component=1`).  `log2_res_scale_abs_plus1` uses context-coded
    /// truncated unary with cMax=4; value 4 therefore has no terminating zero.
    fn decode_cross_comp_scale(&mut self, component: usize) -> i32 {
        debug_assert!(component < 2);
        let base = component * 4;
        let mut log2_abs_plus1 = 0usize;
        while log2_abs_plus1 < 4 {
            let bin = self
                .cab
                .decode_bin(&mut self.ctx.log2_res_scale_abs_plus1[base + log2_abs_plus1]);
            if bin == 0 {
                break;
            }
            log2_abs_plus1 += 1;
        }
        if log2_abs_plus1 == 0 {
            return 0;
        }
        let magnitude = 1i32 << (log2_abs_plus1 - 1);
        if self
            .cab
            .decode_bin(&mut self.ctx.res_scale_sign_flag[component])
            != 0
        {
            -magnitude
        } else {
            magnitude
        }
    }

    fn decode_cu_qp_delta(&mut self) -> i32 {
        // cu_qp_delta_abs: prefix TU (cMax=5) ctx[0] then ctx[1], then bypass EG0.
        // Use wide/saturating arithmetic so malformed EG0 suffixes cannot poison
        // QpY state through debug-overflow panics before derive_qpy_from_delta().
        let mut prefix = 0;
        while prefix < 5 {
            let ci = if prefix == 0 { 0 } else { 1 };
            if self.cab.decode_bin(&mut self.ctx.cu_qp_delta_abs[ci]) == 0 {
                break;
            }
            prefix += 1;
        }
        let mut abs_val = i64::from(prefix);
        if prefix >= 5 {
            // EG0 suffix (bypass). A valid stream should stay tiny here; cap the
            // fuzz-only runaway case at an i32-representable delta.
            let mut k = 0u32;
            while self.cab.decode_bypass() != 0 {
                if k >= 30 {
                    break;
                }
                k += 1;
            }
            let mut suffix = 0i64;
            for _ in 0..k {
                suffix = (suffix << 1) | i64::from(self.cab.decode_bypass());
            }
            abs_val = abs_val
                .saturating_add(suffix)
                .saturating_add((1i64 << k).saturating_sub(1));
        }
        let abs_val = abs_val.min(i64::from(i32::MAX)) as i32;
        if abs_val > 0 {
            let sign = self.cab.decode_bypass();
            if sign != 0 { -abs_val } else { abs_val }
        } else {
            0
        }
    }

    fn luma_mode_at(&self, x0: usize, y0: usize, _modes: &[u8; 4], _blk: u8) -> u8 {
        self.grid_idx(x0, y0)
            .and_then(|g| self.mode_y.get(g))
            .copied()
            .unwrap_or(MODE_DC)
    }

    /// Chroma prediction mode for the TU at luma position (x0,y0): the mode of
    /// the PU quadrant it falls in within the current intra CU (§8.4.3; only a
    /// 4:4:4 NxN CU has distinct per-PU chroma modes).
    fn chroma_mode_at(&self, x0: usize, y0: usize) -> u8 {
        let pu = self.cu_intra_pu.max(1);
        let col = usize::from(x0.saturating_sub(self.cu_intra_x0) >= pu);
        let row = usize::from(y0.saturating_sub(self.cu_intra_y0) >= pu);
        self.cu_chroma_modes[row * 2 + col]
    }

    /// Whether the raw intra_chroma_pred_mode syntax for the PU containing the
    /// TU was the derived-mode value 4.  Cross-component prediction and ACT
    /// presence are defined from the raw syntax value, not the resolved mode.
    fn chroma_dm_at(&self, x0: usize, y0: usize) -> bool {
        let pu = self.cu_intra_pu.max(1);
        let col = usize::from(x0.saturating_sub(self.cu_intra_x0) >= pu);
        let row = usize::from(y0.saturating_sub(self.cu_intra_y0) >= pu);
        self.cu_chroma_dm[row * 2 + col]
    }

    /// RExt residual-domain operations for a TS / transquant-bypass TB
    /// (§8.6.4, §8.6.8): whether to rotate the 4×4 residual and which RDPCM
    /// accumulation direction applies (0 = horizontal, 1 = vertical). `mode` is
    /// the TB's intra prediction mode (ignored for inter CUs).
    fn rext_post_ops(&self, transform_skip: bool, n: usize, mode: u8) -> (bool, Option<u8>) {
        let ts_or_tqb = transform_skip || self.cu_tqb;
        if !ts_or_tqb {
            return (false, None);
        }
        // §8.6.2 / §8.6.4.2 (and HM `isNonTransformedResidualRotated`): the
        // rotation applies to every intra 4×4 TB that bypasses the transform,
        // transquant-bypass included — ffmpeg skips bypass blocks here and is
        // non-conformant for lossless streams with the flag set.
        let rotate = self.sps.transform_skip_rotation_enabled && n == 4 && !self.cur_cu_inter;
        let dir = if self.cur_cu_inter {
            self.cur_tu_rdpcm
        } else if self.sps.implicit_rdpcm_enabled && (mode == 10 || mode == 26) {
            Some(u8::from(mode == 26))
        } else {
            None
        };
        (rotate, dir)
    }

    /// RExt residual-coding controls for the current TU (§7.4.3.2.2 SPS RExt
    /// flags plus the current CU's inter/intra state).
    fn rext_residual(&self, mode: u8, is_luma: bool) -> crate::cabac::RextResidual {
        crate::cabac::RextResidual {
            persistent_rice: self.sps.persistent_rice_adaptation_enabled,
            transform_skip_context: self.sps.transform_skip_context_enabled,
            explicit_rdpcm: self.sps.explicit_rdpcm_enabled,
            implicit_rdpcm: self.sps.implicit_rdpcm_enabled
                && !self.cur_cu_inter
                && (mode == 10 || mode == 26),
            bypass_alignment: self.sps.cabac_bypass_alignment_enabled,
            extended_precision: self.sps.extended_precision_processing,
            bit_depth: if is_luma { self.bd } else { self.bd_c },
            is_inter: self.cur_cu_inter,
        }
    }
}

enum IntraComponent {
    Luma,
    Chroma { is_cb: bool, mode: u8 },
}

/// Read reference samples and substitute gaps in HEVC order, from bottom
/// left across the corner to the rightmost sample above. Availability is
/// constant in each 4×4 luma cell (4 / subsampling samples per plane axis).
#[inline]
#[allow(clippy::too_many_arguments)]
fn gather_intra_refs(
    plane: &Plane<u16>,
    (width, height): (usize, usize),
    (x0, y0): (usize, usize),
    (cell_w, cell_h): (usize, usize),
    above: &mut [u16],
    left: &mut [u16],
    neutral: u16,
    available: impl Fn(usize, usize) -> bool,
) {
    let (above_corner, above) = above.split_first_mut().unwrap();
    let (left_corner, left) = left.split_first_mut().unwrap();
    let above_y = y0.checked_sub(1).filter(|&y| y < height);
    let left_x = x0.checked_sub(1).filter(|&x| x < width);

    // Leave leading gaps unwritten until we find the first available sample.
    let mut previous = None;
    if let Some(x) = left_x {
        let valid_h = height.saturating_sub(y0).min(left.len());
        // An unaligned origin needs unit steps so no group crosses a cell.
        let step = if y0 & (cell_h - 1) == 0 { cell_h } else { 1 };
        // Nearly always the column is available from the top down to some
        // row and missing below it: the block to the left is decoded, the one
        // below-left may not be. Read that run in one pass.
        let mut run = 0;
        while run < valid_h && available(x, y0 + run) {
            run += step;
        }
        let run = run.min(valid_h);
        let nothing_below = (run + step..valid_h)
            .step_by(step)
            .all(|start| !available(x, y0 + start));
        if nothing_below {
            if run != 0 {
                // One sample at a time: a slice of the plane down the column
                // would take in the blocks to the right and left of it.
                let column = (y0 * width + x..).step_by(width);
                for (dst, index) in left[..run].iter_mut().zip(column) {
                    *dst = plane[index];
                }
                let last = left[run - 1];
                left[run..].fill(last);
                previous = Some(left[0]);
            }
        } else {
            for start in (0..valid_h).step_by(step).rev() {
                let y = y0 + start;
                let end = (start + step).min(valid_h);
                if available(x, y) {
                    for (dy, dst) in left[start..end].iter_mut().enumerate() {
                        *dst = plane[(y + dy) * width + x];
                    }
                    if previous.is_none() {
                        let first = left[end - 1];
                        left[end..].fill(first);
                    }
                    previous = Some(left[start]);
                } else if let Some(last) = previous {
                    left[start..end].fill(last);
                }
            }
        }
    }

    if let Some((x, y)) = left_x.zip(above_y)
        && available(x, y)
    {
        let sample = plane[y * width + x];
        if previous.is_none() {
            left.fill(sample);
        }
        previous = Some(sample);
    }
    let mut corner = previous;

    let mut valid_w = 0;
    if let Some(y) = above_y {
        valid_w = width.saturating_sub(x0).min(above.len());
        let step = if x0 & (cell_w - 1) == 0 { cell_w } else { 1 };
        let row_start = y * width + x0;
        let mut start = 0;
        let mut present = valid_w != 0 && available(x0, y);
        while start < valid_w {
            // The next run starts where availability changes. Its first
            // group's status is already known, so check each group once.
            let mut end = start + step;
            while end < valid_w && available(x0 + end, y) == present {
                end += step;
            }
            let end = end.min(valid_w);
            if present {
                let samples = &plane[row_start + start..row_start + end];
                if previous.is_none() {
                    let first = samples[0];
                    left.fill(first);
                    above[..start].fill(first);
                    corner = Some(first);
                }
                above[start..end].copy_from_slice(samples);
                previous = Some(samples[samples.len() - 1]);
            } else if let Some(last) = previous {
                above[start..end].fill(last);
            }
            start = end;
            present = !present;
        }
    }

    if let Some(last) = previous {
        above[valid_w..].fill(last);
    } else {
        above.fill(neutral);
        left.fill(neutral);
    }
    *above_corner = corner.unwrap_or(neutral);
    *left_corner = *above_corner;
}

/// A square aligned to the current transform size and contained in one CTB
/// is a complete subtree of the Z scan, or part of a larger leaf. On a
/// serial intra picture, each neighboring square is therefore either fully
/// decoded or entirely pending. This also holds for 4:2:0 chroma because
/// both axes map to the same aligned luma square.
#[inline]
#[allow(clippy::too_many_arguments)]
fn gather_interior_refs(
    plane: &[u16],
    (width, height): (usize, usize),
    (x0, y0): (usize, usize),
    n: usize,
    shift: u32,
    grid_w: usize,
    decoded: &[bool],
    above: &mut [u16],
    left: &mut [u16],
) -> bool {
    if x0 == 0 || y0 == 0 || (x0 | y0) & (n - 1) != 0 || x0 + n > width || y0 + n > height {
        return false;
    }
    let corner = ((y0 >> shift) - 1) * grid_w + (x0 >> shift) - 1;
    if !decoded[corner] || !decoded[corner + 1] || !decoded[corner + grid_w] {
        return false;
    }
    let cells = n >> shift;
    let top_len = if x0 + n < width && decoded[corner + 1 + cells] {
        (width - x0).min(2 * n)
    } else {
        n
    };
    let left_len = if y0 + n < height && decoded[corner + (1 + cells) * grid_w] {
        (height - y0).min(2 * n)
    } else {
        n
    };
    debug_assert!(
        (0..(width - x0).min(2 * n)).all(|i| decoded[corner + 1 + (i >> shift)] == (i < top_len))
    );
    debug_assert!(
        (0..(height - y0).min(2 * n))
            .all(|i| decoded[corner + (1 + (i >> shift)) * grid_w] == (i < left_len))
    );

    let start = (y0 - 1) * width + x0 - 1;
    above[..=top_len].copy_from_slice(&plane[start..start + 1 + top_len]);
    let last = above[top_len];
    above[top_len + 1..].fill(last);
    left[0] = above[0];
    let column = (start + width..).step_by(width);
    for (dst, index) in left[1..=left_len].iter_mut().zip(column) {
        *dst = plane[index];
    }
    let last = left[left_len];
    left[left_len + 1..].fill(last);
    true
}

/// Gather the only edge read by an unfiltered, nonnegative-angle chroma
/// predictor. A missing sample in the required span needs full substitution.
#[inline]
#[allow(clippy::too_many_arguments)]
fn gather_chroma_primary_edge(
    plane: &Plane<u16>,
    (width, height): (usize, usize),
    (x0, y0): (usize, usize),
    (shift_x, shift_y): (u32, u32),
    grid_w: usize,
    decoded: &Plane<bool>,
    vertical: bool,
    refs: &mut [u16],
) -> bool {
    let count = refs.len();
    if vertical {
        if y0 == 0 || y0 > height || x0 + count > width {
            return false;
        }
        let y = y0 - 1;
        let grid_row = (y >> shift_y) * grid_w;
        let first = grid_row + (x0 >> shift_x);
        let last = grid_row + ((x0 + count - 1) >> shift_x);
        if last >= decoded.len() || !decoded[first..last + 1].iter().all(|&cell| cell) {
            return false;
        }
        let start = y * width + x0;
        refs.copy_from_slice(&plane[start..start + count]);
    } else {
        if x0 == 0 || x0 > width || y0 + count > height {
            return false;
        }
        let x = x0 - 1;
        let grid_col = x >> shift_x;
        let first = (y0 >> shift_y) * grid_w + grid_col;
        let last = ((y0 + count - 1) >> shift_y) * grid_w + grid_col;
        // One cell and one sample at a time: a slice down the column would
        // take in the blocks to the right and left of it.
        if last >= decoded.len() || !(first..=last).step_by(grid_w).all(|cell| decoded[cell]) {
            return false;
        }
        let start = y0 * width + x;
        for (dst, index) in refs.iter_mut().zip((start..).step_by(width)) {
            *dst = plane[index];
        }
    }
    true
}

/// Copy the `W`-wide rows of `pred` to the rows of `dst`, for as many rows as
/// both hold.
#[inline(always)]
fn copy_pred_rows<const W: usize>(dst: &mut BlockMut<'_, u16>, pred: &[u16]) {
    for (dst, src) in dst.rows().zip(pred.as_chunks::<W>().0) {
        if let Some(dst) = dst.first_chunk_mut::<W>() {
            *dst = *src;
        }
    }
}

/// Copy the prediction `pred`, `n`×`n` in rows of `n`, to `dst`: the part of
/// the block that lies in the picture.
fn copy_pred_block_clipped(dst: &mut BlockMut<'_, u16>, pred: &[u16], n: usize) {
    let Some(n2) = n.checked_mul(n) else {
        return;
    };
    if n == 0 || pred.len() < n2 {
        return;
    }
    let pred = &pred[..n2];
    // A block fully inside the plane is copied in fixed-width rows, which
    // compile to plain loads and stores instead of a `memcpy` call per row.
    if dst.width() == n && dst.height() == n {
        match n {
            4 => return copy_pred_rows::<4>(dst, pred),
            8 => return copy_pred_rows::<8>(dst, pred),
            16 => return copy_pred_rows::<16>(dst, pred),
            32 => return copy_pred_rows::<32>(dst, pred),
            _ => {}
        }
    }
    let cols = dst.width().min(n);
    for (dst, src) in dst.rows().zip(pred.chunks_exact(n)) {
        dst[..cols].copy_from_slice(&src[..cols]);
    }
}

/// Load an n×n plane block into contiguous scratch, zero-padding the portion
/// outside the visible plane. The common fully in-frame case is only one
/// `copy_from_slice` per row.
#[inline]
#[allow(clippy::too_many_arguments)]
fn load_plane_block_clipped(
    plane: &Plane<u16>,
    stride: usize,
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    n: usize,
    pred: &mut [u16],
) {
    debug_assert!(pred.len() >= n * n);
    let pred = &mut pred[..n * n];
    let valid_w = width.saturating_sub(x0).min(n);
    let valid_h = height.saturating_sub(y0).min(n);

    if valid_w != n || valid_h != n {
        pred.fill(0);
    }
    if valid_w == 0 || valid_h == 0 || stride == 0 {
        return;
    }

    // The last sample read; the block is in the picture, so `x0 < stride`.
    let fits = (y0 + valid_h - 1)
        .checked_mul(stride)
        .and_then(|row_off| row_off.checked_add(x0 + valid_w))
        .is_some_and(|end| end <= plane.len());
    if !fits {
        pred.fill(0);
        return;
    }
    // Only the samples of the block are borrowed, row by row.
    let row_starts = (y0 * stride + x0..).step_by(stride);
    for (start, dst) in row_starts.take(valid_h).zip(pred.chunks_exact_mut(n)) {
        dst[..valid_w].copy_from_slice(&plane[start..start + valid_w]);
    }
}

fn luma_scan(mode: u8, log2_ts: u32) -> u8 {
    if log2_ts == 2 || log2_ts == 3 {
        if (6..=14).contains(&mode) {
            SCAN_VERT
        } else if (22..=30).contains(&mode) {
            SCAN_HORIZ
        } else {
            SCAN_DIAG
        }
    } else {
        SCAN_DIAG
    }
}

fn chroma_scan(mode: u8, log2_ts: u32, is_444: bool) -> u8 {
    // HEVC §6.5.3: scan is mode-dependent for 4×4, and for 8×8 when it's luma
    // (handled by luma_scan) or ChromaArrayType==3 (4:4:4). 4:2:0/4:2:2 chroma at
    // 8×8 stays diagonal. Mirrors the encoder's dct::scan_idx_for.
    let mode_dependent = log2_ts == 2 || (log2_ts == 3 && is_444);
    if mode_dependent {
        if (6..=14).contains(&mode) {
            SCAN_VERT
        } else if (22..=30).contains(&mode) {
            SCAN_HORIZ
        } else {
            SCAN_DIAG
        }
    } else {
        SCAN_DIAG
    }
}

impl<'cab> FullDecoder<'cab> {
    /// True when luma pixel `(x, y)` lies in the same tile as the CTB currently
    /// being decoded. Always true when tiles are disabled.
    #[inline]
    /// Whether the neighboring CTB `(nrx, nry)` is available for SAO merge from
    /// the current CTB `(rx, ry)`: it must be in the same tile and the same
    /// slice (§6.4.1). Uses per-CTB tile ids and the per-4×4 slice-index map.
    fn ctb_merge_avail(&self, rx: usize, ry: usize, nrx: usize, nry: usize) -> bool {
        // Fast path: no tiles and a single slice segment → the neighbor is
        // always available (the raster/tile-scan caller already guarantees it
        // was decoded). Avoids the per-CTB tile/slice map lookups.
        if self.tiles.is_none() && self.sole_slice() {
            return true;
        }
        if let Some(g) = &self.tiles
            && g.tile_id_at(nrx, nry) != g.tile_id_at(rx, ry)
        {
            return false;
        }
        // Same slice: the neighbor must belong to the slice currently being
        // decoded. Multi-slice CTBs are pre-tagged before SAO/CU syntax; with a
        // single slice the map stays uniformly 0, so only the tile check applies.
        let ctb = 1usize << self.log2_ctb;
        self.same_slice(nrx * ctb, nry * ctb)
    }

    fn same_tile(&self, x: usize, y: usize) -> bool {
        self.cur_tile.contains(x, y)
    }

    /// Record the tile of the CTB at grid position `(rx, ry)` as the one being
    /// decoded.
    pub(crate) fn enter_tile_of_ctb(&mut self, rx: usize, ry: usize) {
        self.cur_tile = match &self.tiles {
            Some(grid) => grid.tile_area_at(rx, ry, self.log2_ctb),
            None => crate::tiles::TileArea::WHOLE_PICTURE,
        };
    }

    /// Whether luma sample (x, y) belongs to the current slice segment's slice.
    /// A neighbor in an earlier slice is unavailable for intra prediction and
    /// context derivation (§6.4.1). Cheap no-op for single-slice pictures where
    /// the whole `slice_idx` map stays 0 and `cur_slice_idx <= 1`.
    #[inline]
    fn same_slice(&self, x: usize, y: usize) -> bool {
        if self.sole_slice() {
            return true;
        }
        match self.own_ctbs {
            Some((first, end)) => (first..end).contains(&self.ctb_addr_ts(x, y)),
            None => self.slice_idx_at(x, y) == self.cur_slice_idx,
        }
    }

    /// Whether every block decoded so far is in the current slice: the picture
    /// is still on its first slice, and no other slice is being decoded at the
    /// same time.
    #[inline]
    fn sole_slice(&self) -> bool {
        self.cur_slice_idx <= 1 && self.own_ctbs.is_none()
    }

    /// Tile-scan address of the CTB that holds luma sample `(x, y)`.
    #[inline]
    fn ctb_addr_ts(&self, x: usize, y: usize) -> usize {
        let rs = (y >> self.log2_ctb) * self.ctb_cols + (x >> self.log2_ctb);
        self.tiles.as_ref().map_or(rs, |grid| grid.rs_to_ts(rs))
    }

    /// MinTbAddrZs for a luma sample location (§6.5.2), including tile-scan CTB
    /// ordering. Returns `None` outside the coded picture or on arithmetic
    /// overflow from a malformed configuration.
    fn min_tb_addr_zs(&self, x: usize, y: usize) -> Option<usize> {
        if x >= self.w || y >= self.h || self.ctb_cols == 0 {
            return None;
        }
        let ctb_x = x >> self.log2_ctb;
        let ctb_y = y >> self.log2_ctb;
        let rs = ctb_y.checked_mul(self.ctb_cols)?.checked_add(ctb_x)?;
        let ts = self.tiles.as_ref().map_or(rs, |grid| grid.rs_to_ts(rs));
        crate::ibc::min_tb_addr_zs(x, y, self.log2_ctb, self.log2_min_tb, ts)
    }

    /// §6.4.1 z-scan availability for a source sample of a current-picture
    /// reference. The current location is the coding-block origin, not the PU
    /// origin; this matters for NxN and asymmetric inter partitions.
    fn ibc_sample_available(&self, cu_x: usize, cu_y: usize, src_x: usize, src_y: usize) -> bool {
        if src_x >= self.w || src_y >= self.h {
            return false;
        }
        if !self.same_tile(src_x, src_y) || !self.same_slice(src_x, src_y) {
            return false;
        }
        let Some(curr) = self.min_tb_addr_zs(cu_x, cu_y) else {
            return false;
        };
        let Some(src) = self.min_tb_addr_zs(src_x, src_y) else {
            return false;
        };
        src <= curr
    }

    /// Validate a current-picture reference against all §8.5.3.2.1 constraints:
    /// source bounds, non-overlap, CTB wavefront, and z-scan/tile/slice
    /// availability of both source corners.
    fn ibc_bv_valid(&self, geom: crate::ibc::PuGeometry, mv: crate::inter::Mv) -> bool {
        let bvx = (mv.x >> 2) as isize;
        let bvy = (mv.y >> 2) as isize;
        let chroma_array_type = if self.sps.separate_color_plane {
            0
        } else {
            self.sps.chroma_idc
        };
        let (offset_x, offset_y) = if chroma_array_type == 0 {
            (0, 0)
        } else {
            // mvCL is expressed in 1/8-chroma-sample units. An integer luma BV
            // can still have a half-chroma-sample component in 4:2:0/4:2:2.
            let mv_cx = isize::from(mv.x) * 2 / self.sub_w as isize;
            let mv_cy = isize::from(mv.y) * 2 / self.sub_h as isize;
            (
                if mv_cx & 7 != 0 { 2 } else { 0 },
                if mv_cy & 7 != 0 { 2 } else { 0 },
            )
        };
        let Some(area) = crate::ibc::source_area(
            geom,
            bvx,
            bvy,
            offset_x,
            offset_y,
            self.w,
            self.h,
            self.log2_ctb,
        ) else {
            return false;
        };
        self.ibc_sample_available(geom.cu_x, geom.cu_y, area.x0, area.y0)
            && self.ibc_sample_available(geom.cu_x, geom.cu_y, area.x1, area.y1)
    }

    /// Constrained intra prediction (§8.4.4.2.1): when the PPS flag is set, a
    /// neighbor coded in an inter mode is treated as unavailable for intra
    /// reference gathering and MPM derivation. No-op when the flag is off.
    #[inline]
    fn constrained_intra_ok(&self, x: usize, y: usize) -> bool {
        if !self.pps._constrained_intra_pred {
            return true;
        }
        self.grid_idx(x, y).is_some_and(|g| self.cell_is_intra(g))
    }

    #[inline]
    fn gather_prediction_refs(
        &mut self,
        n: usize,
        origin: (usize, usize),
        neutral: u16,
        component: IntraComponent,
    ) {
        let (plane, dimensions, (sub_w, sub_h), chroma_mode) = match component {
            IntraComponent::Luma => (&self.y, (self.w, self.h), (1, 1), None),
            IntraComponent::Chroma { is_cb, mode } => (
                if is_cb { &self.cb } else { &self.cr },
                (self.cw, self.ch),
                (self.sub_w, self.sub_h),
                Some(mode),
            ),
        };
        let cell_w = 4 / sub_w;
        let cell_h = 4 / sub_h;
        // Read before `self.scratch` is borrowed.
        let own_ctbs = self.own_ctbs;
        let sole_slice = self.sole_slice();
        let cur_tile = self.cur_tile;
        let above = &mut self.scratch.above[..2 * n + 1];
        let left = &mut self.scratch.left[..2 * n + 1];
        if self.tiles.is_none() && sole_slice && !self.pps._constrained_intra_pred {
            let shift_x = cell_w.trailing_zeros();
            let shift_y = cell_h.trailing_zeros();
            let grid_w = self.grid_w;
            let decoded = &self.decoded;
            if let Some(mode @ (2..=10 | 26..=34)) = chroma_mode
                && (self.sps.chroma_idc != 3 || self.sps.intra_smoothing_disabled || n == 4)
            {
                let vertical = mode >= 26;
                let angle = intra::INTRA_PRED_ANGLE[usize::from(mode) - 2] as usize;
                // Each output uses n consecutive samples displaced by at most
                // n*angle/32 and may interpolate from one more sample.
                let count = n + (n * angle).div_ceil(32);
                let edge = if vertical { &mut *above } else { &mut *left };
                if gather_chroma_primary_edge(
                    plane,
                    dimensions,
                    origin,
                    (shift_x, shift_y),
                    grid_w,
                    decoded,
                    vertical,
                    &mut edge[1..=count],
                ) {
                    return;
                }
            }

            if !self.may_have_inter
                && cell_w == cell_h
                && n >= cell_w
                && n * sub_w <= 1 << self.log2_ctb
                && let (Plane::Owned(samples), Plane::Owned(map)) = (plane, decoded)
                && gather_interior_refs(
                    samples, dimensions, origin, n, shift_x, grid_w, map, above, left,
                )
            {
                return;
            }

            // Gathering already clips to the coded plane. A chroma sample in
            // that plane maps to a luma coordinate within the coded picture.
            gather_intra_refs(
                plane,
                dimensions,
                origin,
                (cell_w, cell_h),
                above,
                left,
                neutral,
                |x, y| {
                    let cell = (y >> shift_y) * grid_w + (x >> shift_x);
                    decoded.get(cell).copied().unwrap_or(false)
                },
            );
            return;
        }
        let available = |x: usize, y: usize| {
            let x = x * sub_w;
            let y = y * sub_h;
            if x >= self.w || y >= self.h {
                return false;
            }

            // Coded dimensions are capped before the 4×4 metadata grid is built.
            let cell = (y / 4) * self.grid_w + x / 4;
            // The tile test and the test by address of the slice come first:
            // while tiles or slices are decoded in parallel, the maps of
            // another tile or slice are being written.
            cur_tile.contains(x, y)
                && own_ctbs.is_none_or(|(first, end)| {
                let rs = (y >> self.log2_ctb) * self.ctb_cols + (x >> self.log2_ctb);
                let ts = self.tiles.as_ref().map_or(rs, |tiles| tiles.rs_to_ts(rs));
                (first..end).contains(&ts)
            }) && self.decoded.get(cell).copied().unwrap_or(false)
                && (sole_slice
                    || own_ctbs.is_some()
                    || self.slice_idx.get(cell) == Some(&self.cur_slice_idx))
                // As `cell_is_intra`, spelled out because `self.scratch` is
                // mutably borrowed here.
                && (!self.pps._constrained_intra_pred
                    || !self.may_have_inter
                    || self.motion.get(cell).is_some_and(|motion| motion.is_intra))
        };
        gather_intra_refs(
            plane,
            dimensions,
            origin,
            (cell_w, cell_h),
            above,
            left,
            neutral,
            available,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_luma(
        &mut self,
        x0: usize,
        y0: usize,
        log2_ts: u32,
        mode: u8,
        nx: usize,
        coded_groups: u64,
        max_abs_level: i32,
        transform_skip: bool,
        capture_cross_comp: bool,
    ) {
        let n = 1usize << log2_ts;
        let (rext_rot, rext_rdpcm) = self.rext_post_ops(transform_skip, n, mode);
        if !self.cur_cu_inter {
            self.predict_luma_block_into(x0, y0, n, mode);
        } else {
            // Inter: the MC prediction is already in the plane. Copy it into the
            // prediction scratch so the shared residual-add path reconstructs
            // pred+res correctly instead of using a stale intra prediction.
            self.load_plane_pred_luma(x0, y0, n);
        }
        let stride = self.w;
        let valid_w = self.w.saturating_sub(x0).min(n);
        let valid_h = self.h.saturating_sub(y0).min(n);
        let levels = &self.coeff_scratch[..n * n];

        // 8-bit depth: residuals fit i16, halving memory traffic and widening SIMD.
        if self.bd <= 8 && !self.sps.extended_precision_processing {
            if self.cu_tqb {
                (self.exec.narrow_i32_to_i16)(levels, &mut self.res_scratch16[..n * n]);
                apply_rext_residual_ops(&mut self.res_scratch16[..n * n], n, rext_rot, rext_rdpcm);
            } else {
                let qp_prime_y = qp_prime(self.cur_qp, self.bd);
                let scaling = scaling_matrix_from_lists(
                    self.pps.scaling_list.as_ref(),
                    self.sps.scaling_list.as_ref(),
                    0,
                    n,
                    self.cur_cu_inter,
                    transform_skip,
                );
                if transform_skip {
                    dequantize_transform_skip_scaled_into_i16(
                        &self.exec,
                        levels,
                        n,
                        qp_prime_y,
                        self.bd,
                        max_abs_level,
                        scaling,
                        &mut self.res_scratch16[..n * n],
                    );
                    apply_rext_residual_ops(
                        &mut self.res_scratch16[..n * n],
                        n,
                        rext_rot,
                        rext_rdpcm,
                    );
                } else {
                    dequantize_scaled_into_i16(
                        &self.exec,
                        levels,
                        n,
                        qp_prime_y,
                        self.bd,
                        max_abs_level,
                        scaling,
                        &mut self.deq_scratch16[..n * n],
                    );
                    if n == 4 && !self.cur_cu_inter {
                        (self.exec.inv_transform_dst4_16)(
                            &self.deq_scratch16[..n * n],
                            self.bd,
                            &mut self.res_scratch16[..n * n],
                        );
                    } else {
                        inverse_transform_into_i16(
                            &self.exec,
                            &self.deq_scratch16[..n * n],
                            n,
                            self.bd,
                            nx,
                            (!self.cur_cu_inter).then_some(coded_groups),
                            &mut self.res_scratch16[..n * n],
                        );
                    }
                }
            }
            if capture_cross_comp {
                for (dst, &src) in self.cross_comp_luma[..n * n]
                    .iter_mut()
                    .zip(self.res_scratch16[..n * n].iter())
                {
                    *dst = i32::from(src);
                }
            }
            let pred = &self.scratch.pred[..n * n];
            let res = &self.res_scratch16[..n * n];
            if valid_w != 0
                && valid_h != 0
                && let Some(mut dst) = self.y.block_mut(stride, (x0, y0), (valid_w, valid_h))
            {
                add_residual_into_i16(&self.exec, &mut dst, pred, res, n, self.bd);
            }
            self.mark_decoded(x0, y0, n);
            return;
        }

        if self.cu_tqb {
            // Lossless: residual is the parsed level array verbatim (row-major),
            // no scaling or inverse transform (HEVC §8.6.5).
            self.res_scratch[..n * n].copy_from_slice(&levels[..n * n]);
            apply_rext_residual_ops(&mut self.res_scratch[..n * n], n, rext_rot, rext_rdpcm);
        } else {
            let qp_prime_y = qp_prime(self.cur_qp, self.bd);
            let scaling = scaling_matrix_from_lists(
                self.pps.scaling_list.as_ref(),
                self.sps.scaling_list.as_ref(),
                0,
                n,
                self.cur_cu_inter,
                transform_skip,
            );
            if transform_skip {
                dequantize_transform_skip_scaled_into_i32(
                    &self.exec,
                    levels,
                    n,
                    qp_prime_y,
                    self.bd,
                    self.sps.extended_precision_processing,
                    max_abs_level,
                    scaling,
                    &mut self.res_scratch[..n * n],
                );
                apply_rext_residual_ops(&mut self.res_scratch[..n * n], n, rext_rot, rext_rdpcm);
            } else {
                dequantize_scaled_into_i32(
                    &self.exec,
                    levels,
                    n,
                    qp_prime_y,
                    self.bd,
                    self.sps.extended_precision_processing,
                    max_abs_level,
                    scaling,
                    &mut self.deq_scratch[..n * n],
                );
                if n == 4 && !self.cur_cu_inter {
                    inverse_transform_dst4_into_i32(
                        &self.exec,
                        &self.deq_scratch[..n * n],
                        self.bd,
                        self.sps.extended_precision_processing,
                        &mut self.res_scratch[..n * n],
                    );
                } else {
                    inverse_transform_into_i32(
                        &self.exec,
                        &self.deq_scratch[..n * n],
                        n,
                        self.bd,
                        nx,
                        self.sps.extended_precision_processing,
                        &mut self.res_scratch[..n * n],
                    );
                }
            }
        }
        if capture_cross_comp {
            self.cross_comp_luma[..n * n].copy_from_slice(&self.res_scratch[..n * n]);
        }
        let pred = &self.scratch.pred[..n * n];
        let res = &self.res_scratch[..n * n];
        if valid_w != 0
            && valid_h != 0
            && let Some(mut dst) = self.y.block_mut(stride, (x0, y0), (valid_w, valid_h))
        {
            add_residual_into_i32(&self.exec, &mut dst, pred, res, n, self.bd);
        }
        self.mark_decoded(x0, y0, n);
    }

    fn predict_only_luma(&mut self, x0: usize, y0: usize, log2_ts: u32, mode: u8) {
        let n = 1usize << log2_ts;
        self.predict_luma_block_into(x0, y0, n, mode);
        let pred = &self.scratch.pred[..n * n];
        let stride = self.w;
        let valid_w = self.w.saturating_sub(x0).min(n);
        let valid_h = self.h.saturating_sub(y0).min(n);
        if valid_w != 0
            && valid_h != 0
            && let Some(mut dst) = self.y.block_mut(stride, (x0, y0), (valid_w, valid_h))
        {
            copy_pred_block_clipped(&mut dst, pred, n);
        }
        self.mark_decoded(x0, y0, n);
    }

    /// Copy the current luma plane content at (x0,y0) into the prediction
    /// scratch (row-major n×n), zero-padding out-of-frame samples. Used for
    /// inter reconstruction where the MC prediction is already in the plane.
    fn load_plane_pred_luma(&mut self, x0: usize, y0: usize, n: usize) {
        load_plane_block_clipped(
            &self.y,
            self.w,
            self.w,
            self.h,
            x0,
            y0,
            n,
            &mut self.scratch.pred,
        );
    }

    /// Chroma counterpart of [`load_plane_pred_luma`].
    fn load_plane_pred_chroma(&mut self, is_cb: bool, cx0: usize, cy0: usize, n: usize) {
        let plane = if is_cb { &self.cb } else { &self.cr };
        load_plane_block_clipped(
            plane,
            self.cw,
            self.cw,
            self.ch,
            cx0,
            cy0,
            n,
            &mut self.scratch.pred,
        );
    }

    fn predict_luma_block_into(&mut self, x0: usize, y0: usize, n: usize, mode: u8) {
        let neutral = 1u16
            .checked_shl(self.bd.saturating_sub(1) as u32)
            .unwrap_or(0);
        let strong = self.strong_smoothing && self.sps.strong_intra_smoothing;
        self.gather_prediction_refs(n, (x0, y0), neutral, IntraComponent::Luma);
        let sc = &mut self.scratch;
        let (above_refs, left_refs) = intra::filter_refs_into(
            &sc.above,
            &sc.left,
            n,
            mode,
            !self.sps.intra_smoothing_disabled,
            strong,
            self.bd,
            &mut sc.fa,
            &mut sc.fl,
        );
        (self.exec.predict)(
            mode,
            above_refs,
            left_refs,
            n,
            // is_luma gates the DC / pure-horizontal / pure-vertical intra edge
            // filters inside predict. Two things suppress them: the SCC
            // intra_boundary_filtering_disabled_flag, and §8.4.4.2.6's
            // disableIntraBoundaryFilter — implicit RDPCM on a transquant-bypass
            // block, whose residual is differentially coded, so filtering the
            // prediction edge would fight the RDPCM accumulation. The latter
            // applies to the pure-vertical/horizontal filter only, not to DC
            // edge filtering, hence the mode test (the flag reaches the DC path
            // only when mode == DC, where the test is false anyway).
            !self.sps.intra_boundary_filtering_disabled
                && !(self.sps.implicit_rdpcm_enabled && self.cu_tqb && (mode == 10 || mode == 26)),
            self.bd,
            &mut sc.pred[..n * n],
            &mut sc.refs_ang,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn do_chroma(
        &mut self,
        lx: usize,
        ly: usize,
        luma_log2: u32,
        mode: u8,
        cbf_cb: [bool; 2],
        cbf_cr: [bool; 2],
        cross_comp: bool,
    ) {
        // 4:4:4 NxN CUs carry a chroma mode per PU; select by the TU's quadrant
        // within the CU. For all other cases the four entries are identical.
        let mode = if self.cur_cu_inter {
            mode
        } else {
            self.chroma_mode_at(lx, ly)
        };
        let idc = self.sps.chroma_idc;
        let clog2 = if idc == 3 { luma_log2 } else { luma_log2 - 1 };
        let cn = 1usize << clog2;
        let cx0 = ((lx as u32) / self.sub_w_div) as usize;
        let cy0 = ((ly as u32) / self.sub_h_div) as usize;
        // 4:2:2 stacks two square chroma TBs vertically per luma TB (ChromaArrayType
        // 2); 4:2:0 and 4:4:4 have a single chroma TB. The bitstream codes them
        // component-major: all Cb TBs, then all Cr TBs (HEVC §7.3.8.11). Each TB is
        // reconstructed before the next so a lower stacked TB can use the upper one
        // as its intra above-reference.
        let n_tb = if idc == 2 { 2 } else { 1 };
        let scan = chroma_scan(mode, clog2, idc == 3);

        // cross_comp_pred(Cb) occurs before all Cb residual blocks.  The PPS
        // flag is conforming only for 4:4:4, where there is one co-located TB.
        let cb_scale = if cross_comp {
            self.decode_cross_comp_scale(0)
        } else {
            0
        };

        let qp_prime_cb = qp_prime(
            qpc(
                self.cur_qp
                    + self.pps.cb_qp_offset
                    + self.slice_cb_qp_offset
                    + self.cu_chroma_qp_offset_cb,
                idc,
                self.bd_c,
            ),
            self.bd_c,
        );
        for (t, &cb) in cbf_cb[..n_tb].iter().enumerate() {
            let ty = cy0 + t * cn;
            if cb {
                let ts_ctx = if self.pps.transform_skip_enabled
                    && !self.cu_tqb
                    && clog2 <= self.pps.log2_max_transform_skip_block_size
                {
                    Some(1)
                } else {
                    None
                };
                let rext = self.rext_residual(mode, false);
                let (transform_skip, max_x, coded_groups, max_abs_level, rdpcm) = residual_coding(
                    &mut self.cab,
                    &mut self.ctx,
                    self.exec.residual_scans,
                    clog2,
                    false,
                    scan,
                    self.sign_hiding,
                    ts_ctx,
                    self.cu_tqb,
                    &rext,
                    &mut self.coeff_scratch,
                );
                self.cur_tu_rdpcm = rdpcm;
                self.chroma_block(
                    true,
                    cx0,
                    ty,
                    cn,
                    mode,
                    qp_prime_cb,
                    max_x + 1,
                    coded_groups,
                    max_abs_level,
                    transform_skip,
                    cb_scale,
                );
            } else if cb_scale != 0 {
                self.chroma_cross_component_block(true, cx0, ty, cn, mode, cb_scale);
            } else if !self.cur_cu_inter {
                self.chroma_prediction_block(true, cx0, ty, cn, mode);
            }
        }

        // cross_comp_pred(Cr) is after every Cb residual bin and before Cr.
        let cr_scale = if cross_comp {
            self.decode_cross_comp_scale(1)
        } else {
            0
        };
        let qp_prime_cr = qp_prime(
            qpc(
                self.cur_qp
                    + self.pps.cr_qp_offset
                    + self.slice_cr_qp_offset
                    + self.cu_chroma_qp_offset_cr,
                idc,
                self.bd_c,
            ),
            self.bd_c,
        );
        for (t, &cr) in cbf_cr[..n_tb].iter().enumerate() {
            let ty = cy0 + t * cn;
            if cr {
                let ts_ctx = if self.pps.transform_skip_enabled
                    && !self.cu_tqb
                    && clog2 <= self.pps.log2_max_transform_skip_block_size
                {
                    Some(1)
                } else {
                    None
                };
                let rext = self.rext_residual(mode, false);
                let (transform_skip, max_x, coded_groups, max_abs_level, rdpcm) = residual_coding(
                    &mut self.cab,
                    &mut self.ctx,
                    self.exec.residual_scans,
                    clog2,
                    false,
                    scan,
                    self.sign_hiding,
                    ts_ctx,
                    self.cu_tqb,
                    &rext,
                    &mut self.coeff_scratch,
                );
                self.cur_tu_rdpcm = rdpcm;
                self.chroma_block(
                    false,
                    cx0,
                    ty,
                    cn,
                    mode,
                    qp_prime_cr,
                    max_x + 1,
                    coded_groups,
                    max_abs_level,
                    transform_skip,
                    cr_scale,
                );
            } else if cr_scale != 0 {
                self.chroma_cross_component_block(false, cx0, ty, cn, mode, cr_scale);
            } else if !self.cur_cu_inter {
                self.chroma_prediction_block(false, cx0, ty, cn, mode);
            }
        }
    }

    fn predict_chroma_block_into(
        &mut self,
        is_cb: bool,
        cx0: usize,
        cy0: usize,
        n: usize,
        mode: u8,
    ) {
        let neutral = 1u16
            .checked_shl(self.bd_c.saturating_sub(1) as u32)
            .unwrap_or(0);
        self.gather_prediction_refs(
            n,
            (cx0, cy0),
            neutral,
            IntraComponent::Chroma { is_cb, mode },
        );
        let sc = &mut self.scratch;
        // 4:4:4 chroma filters references with the luma [1 2 1] rule, without
        // strong smoothing. Chroma prediction itself uses no DC/H/V edge filter.
        // For the primary-only path, keep the two full-length scratch slices
        // for SIMD loads. Only the written prefix can contribute to any output.
        let (above_refs, left_refs) = if self.sps.chroma_idc == 3 {
            intra::filter_refs_into(
                &sc.above,
                &sc.left,
                n,
                mode,
                !self.sps.intra_smoothing_disabled,
                false, // no strong intra smoothing for chroma
                self.bd_c,
                &mut sc.fa,
                &mut sc.fl,
            )
        } else {
            (&sc.above[..2 * n + 1], &sc.left[..2 * n + 1])
        };
        (self.exec.predict)(
            mode,
            above_refs,
            left_refs,
            n,
            false,
            self.bd_c,
            &mut sc.pred[..n * n],
            &mut sc.refs_ang,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_chroma(
        &mut self,
        is_cb: bool,
        cx0: usize,
        cy0: usize,
        n: usize,
        mode: u8,
        qp_prime: i32,
        nx: usize,
        coded_groups: u64,
        max_abs_level: i32,
        transform_skip: bool,
        res_scale: i32,
    ) {
        let (rext_rot, rext_rdpcm) = self.rext_post_ops(transform_skip, n, mode);
        if !self.cur_cu_inter {
            self.predict_chroma_block_into(is_cb, cx0, cy0, n, mode);
        } else {
            self.load_plane_pred_chroma(is_cb, cx0, cy0, n);
        }
        let n2 = n * n;
        let component = if is_cb { 1 } else { 2 };
        let scaling = scaling_matrix_from_lists(
            self.pps.scaling_list.as_ref(),
            self.sps.scaling_list.as_ref(),
            component,
            n,
            self.cur_cu_inter,
            transform_skip,
        );
        let stride = self.cw;
        let valid_w = self.cw.saturating_sub(cx0).min(n);
        let valid_h = self.ch.saturating_sub(cy0).min(n);
        let levels = &self.coeff_scratch[..n2];
        // Cross-component prediction can grow an otherwise 8-bit residual
        // beyond i16, so retain the i16 fast path only when no scaling is used.
        if self.bd_c <= 8 && res_scale == 0 && !self.sps.extended_precision_processing {
            if self.cu_tqb {
                (self.exec.narrow_i32_to_i16)(levels, &mut self.res_scratch16[..n2]);
                apply_rext_residual_ops(&mut self.res_scratch16[..n2], n, rext_rot, rext_rdpcm);
            } else {
                if transform_skip {
                    dequantize_transform_skip_scaled_into_i16(
                        &self.exec,
                        levels,
                        n,
                        qp_prime,
                        self.bd_c,
                        max_abs_level,
                        scaling,
                        &mut self.res_scratch16[..n2],
                    );
                    apply_rext_residual_ops(&mut self.res_scratch16[..n2], n, rext_rot, rext_rdpcm);
                } else {
                    dequantize_scaled_into_i16(
                        &self.exec,
                        levels,
                        n,
                        qp_prime,
                        self.bd_c,
                        max_abs_level,
                        scaling,
                        &mut self.deq_scratch16[..n2],
                    );
                    inverse_transform_into_i16(
                        &self.exec,
                        &self.deq_scratch16[..n2],
                        n,
                        self.bd_c,
                        nx,
                        (!self.cur_cu_inter).then_some(coded_groups),
                        &mut self.res_scratch16[..n2],
                    );
                }
            }
            let pred = &self.scratch.pred[..n2];
            let res = &self.res_scratch16[..n2];
            if valid_w != 0 && valid_h != 0 {
                let plane = if is_cb { &mut self.cb } else { &mut self.cr };
                if let Some(mut dst) = plane.block_mut(stride, (cx0, cy0), (valid_w, valid_h)) {
                    add_residual_into_i16(&self.exec, &mut dst, pred, res, n, self.bd_c);
                }
            }
            return;
        }
        if self.cu_tqb {
            // Lossless: chroma residual is the parsed levels verbatim.
            self.res_scratch[..n2].copy_from_slice(&levels[..n2]);
            apply_rext_residual_ops(&mut self.res_scratch[..n2], n, rext_rot, rext_rdpcm);
        } else {
            if transform_skip {
                dequantize_transform_skip_scaled_into_i32(
                    &self.exec,
                    levels,
                    n,
                    qp_prime,
                    self.bd_c,
                    self.sps.extended_precision_processing,
                    max_abs_level,
                    scaling,
                    &mut self.res_scratch[..n2],
                );
                apply_rext_residual_ops(&mut self.res_scratch[..n2], n, rext_rot, rext_rdpcm);
            } else {
                dequantize_scaled_into_i32(
                    &self.exec,
                    levels,
                    n,
                    qp_prime,
                    self.bd_c,
                    self.sps.extended_precision_processing,
                    max_abs_level,
                    scaling,
                    &mut self.deq_scratch[..n2],
                );
                inverse_transform_into_i32(
                    &self.exec,
                    &self.deq_scratch[..n2],
                    n,
                    self.bd_c,
                    nx,
                    self.sps.extended_precision_processing,
                    &mut self.res_scratch[..n2],
                );
            }
        }
        apply_cross_comp_residual(
            &mut self.res_scratch[..n2],
            &self.cross_comp_luma[..n2],
            self.bd,
            self.bd_c,
            res_scale,
        );
        let pred = &self.scratch.pred[..n2];
        let res = &self.res_scratch[..n2];
        if valid_w != 0 && valid_h != 0 {
            let plane = if is_cb { &mut self.cb } else { &mut self.cr };
            if let Some(mut dst) = plane.block_mut(stride, (cx0, cy0), (valid_w, valid_h)) {
                add_residual_into_i32(&self.exec, &mut dst, pred, res, n, self.bd_c);
            }
        }
    }

    /// Reconstruct a chroma TB whose coded CBF is zero but whose
    /// cross-component scale is non-zero.  The luma-derived term is still a
    /// real chroma residual (§8.6.6), so prediction-only reconstruction would
    /// silently drop it.
    fn reconstruct_cross_comp_only(
        &mut self,
        is_cb: bool,
        cx0: usize,
        cy0: usize,
        n: usize,
        mode: u8,
        res_scale: i32,
    ) {
        if !self.cur_cu_inter {
            self.predict_chroma_block_into(is_cb, cx0, cy0, n, mode);
        } else {
            self.load_plane_pred_chroma(is_cb, cx0, cy0, n);
        }
        let n2 = n * n;
        self.res_scratch[..n2].fill(0);
        apply_cross_comp_residual(
            &mut self.res_scratch[..n2],
            &self.cross_comp_luma[..n2],
            self.bd,
            self.bd_c,
            res_scale,
        );
        let stride = self.cw;
        let valid_w = self.cw.saturating_sub(cx0).min(n);
        let valid_h = self.ch.saturating_sub(cy0).min(n);
        if valid_w != 0 && valid_h != 0 {
            let pred = &self.scratch.pred[..n2];
            let res = &self.res_scratch[..n2];
            let plane = if is_cb { &mut self.cb } else { &mut self.cr };
            if let Some(mut dst) = plane.block_mut(stride, (cx0, cy0), (valid_w, valid_h)) {
                add_residual_into_i32(&self.exec, &mut dst, pred, res, n, self.bd_c);
            }
        }
    }

    fn predict_only_chroma(&mut self, is_cb: bool, cx0: usize, cy0: usize, n: usize, mode: u8) {
        self.predict_chroma_block_into(is_cb, cx0, cy0, n, mode);
        let stride = self.cw;
        let valid_w = self.cw.saturating_sub(cx0).min(n);
        let valid_h = self.ch.saturating_sub(cy0).min(n);
        if valid_w != 0 && valid_h != 0 {
            let plane = if is_cb { &mut self.cb } else { &mut self.cr };
            let pred = &self.scratch.pred[..n * n];
            if let Some(mut dst) = plane.block_mut(stride, (cx0, cy0), (valid_w, valid_h)) {
                copy_pred_block_clipped(&mut dst, pred, n);
            }
        }
    }
}

/// HEVC §8.6.6, equation 8-324.  Use i64 for the intermediate because the
/// normative expression shifts the luma residual by BitDepthC before shifting
/// it back by BitDepthY; extended-precision streams can otherwise overflow an
/// i32 temporary even though the final residual remains representable.
#[inline]
fn apply_cross_comp_residual(
    chroma: &mut [i32],
    luma: &[i32],
    bit_depth_y: u8,
    bit_depth_c: u8,
    res_scale: i32,
) {
    if res_scale == 0 {
        return;
    }
    debug_assert!(chroma.len() <= luma.len());
    for (c, &y) in chroma.iter_mut().zip(luma.iter()) {
        let scaled_y = (i64::from(y) << u32::from(bit_depth_c)) >> u32::from(bit_depth_y);
        let delta = (i64::from(res_scale) * scaled_y) >> 3;
        *c = (i64::from(*c) + delta).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    }
}

/// Captured aliasing pointers + immutable config for building per-row decoders
/// in the WPP wavefront. Holds `*mut` into a live [`FullDecoder`]'s shared
/// picture buffers; sound to share across threads under the wavefront lag.
pub(crate) struct RowFactory {
    y: (*mut u16, usize),
    cb: (*mut u16, usize),
    cr: (*mut u16, usize),
    mode_y: (*mut u8, usize),
    decoded: (*mut bool, usize),
    tqb: (*mut bool, usize),
    pcm: (*mut bool, usize),
    edge_v: (*mut bool, usize),
    edge_h: (*mut bool, usize),
    bs_v: (*mut u8, usize),
    bs_h: (*mut u8, usize),
    slice_idx: (*mut u16, usize),
    ct_depth: (*mut u8, usize),
    qp_y_map: (*mut i16, usize),
    sao: (*mut SaoCtb, usize),
    sps: Sps,
    pps: Pps,
    exec: ExecContext,
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    sub_w: usize,
    sub_h: usize,
    sub_w_div: FastDivU32,
    sub_h_div: FastDivU32,
    bd: u8,
    bd_c: u8,
    log2_ctb: u32,
    log2_min_cb: u32,
    log2_min_tb: u32,
    log2_max_tb: u32,
    max_trafo_depth_intra: u32,
    grid_w: usize,
    grid_h: usize,
    slice_qp: i32,
    log2_qg: u32,
    log2_chroma_qp_offset: u32,
    ctb_cols: usize,
    ctb_rows: usize,
    sao_luma: bool,
    sao_chroma: bool,
    slice_cb_qp_offset: i32,
    slice_cr_qp_offset: i32,
    cu_chroma_qp_offset_enabled: bool,
    slice_act_y_qp_offset: i32,
    slice_act_cb_qp_offset: i32,
    slice_act_cr_qp_offset: i32,
    deblocking_disabled: bool,
    beta_offset_div2: i32,
    tc_offset_div2: i32,
    sign_hiding: bool,
    strong_smoothing: bool,
    // ---- Inter-prediction state (shared across wavefront rows) --------------
    /// Per-4×4 motion field, shared like the picture planes: the 2-CTB lag makes
    /// the above row's motion visible before the current row reads it for MVP.
    motion: (*mut MotionInfo, usize),
    slice_type: u8,
    cabac_init: bool,
    cur_poc: i32,
    mvd_l1_zero: bool,
    temporal_mvp: bool,
    max_num_merge_cand: usize,
    use_integer_mv: bool,
    collocated_from_l0: bool,
    collocated_ref_idx: usize,
    ref_list0: Vec<crate::dpb::RefEntry>,
    ref_list1: Vec<crate::dpb::RefEntry>,
    ref_frames: Vec<Arc<RefFramePlanes>>,
    pred_weights: Option<crate::inter::PredWeightTable>,
}

// SAFETY: the raw pointers address buffers kept alive by the template decoder
// for as long as its workers run. The workers touch disjoint elements of them
// (wavefront rows by the 2-CTB lag, tile and slice decoders by staying within
// their own CTBs) and borrow no more than they touch (see `crate::plane`), so
// sharing/sending the factory is sound.
unsafe impl Send for RowFactory {}
unsafe impl Sync for RowFactory {}

impl RowFactory {
    /// Build a per-row [`FullDecoder`] whose picture buffers alias the shared
    /// storage and whose engine is seeded from `row_cabac` + the given contexts.
    ///
    /// SAFETY: the caller keeps the decoder to elements that no other live
    /// decoder is writing, and has it write only elements that no other reads
    /// (the wavefront's lag, or the CTBs of its own tile or slice), and the
    /// backing buffers outlive the returned decoder.
    pub(crate) unsafe fn make<'row>(
        &self,
        row_cabac: &'row [u8],
        ctx: ContextSet,
        ictx: IntraModeContexts,
        pctx: crate::cabac::PaletteContexts,
        palette_predictor: crate::palette::PalettePredictor,
    ) -> Result<FullDecoder<'row>, DecodeError> {
        let cab = CabacDecoder::new_borrowed(row_cabac)
            .map_err(|_| DecodeError::Bitstream("row cabac init".into()))?;
        let mk = |p: (*mut u16, usize)| unsafe { crate::plane::Plane::shared(p.0, p.1) };
        let mk8 = |p: (*mut u8, usize)| unsafe { crate::plane::Plane::shared(p.0, p.1) };
        let mkb = |p: (*mut bool, usize)| unsafe { crate::plane::Plane::shared(p.0, p.1) };
        let mki = |p: (*mut i16, usize)| unsafe { crate::plane::Plane::shared(p.0, p.1) };
        let mku16 = |p: (*mut u16, usize)| unsafe { crate::plane::Plane::shared(p.0, p.1) };
        let mks = |p: (*mut SaoCtb, usize)| unsafe { crate::plane::Plane::shared(p.0, p.1) };
        Ok(FullDecoder {
            cab,
            ctx,
            ictx,
            pctx,
            palette_predictor,
            sps: self.sps.clone(),
            pps: self.pps.clone(),
            exec: self.exec.clone(),
            y: mk(self.y),
            cb: mk(self.cb),
            cr: mk(self.cr),
            w: self.w,
            h: self.h,
            cw: self.cw,
            ch: self.ch,
            sub_w: self.sub_w,
            sub_h: self.sub_h,
            sub_w_div: self.sub_w_div,
            sub_h_div: self.sub_h_div,
            bd: self.bd,
            bd_c: self.bd_c,
            log2_ctb: self.log2_ctb,
            log2_min_cb: self.log2_min_cb,
            log2_min_tb: self.log2_min_tb,
            log2_max_tb: self.log2_max_tb,
            max_trafo_depth_intra: self.max_trafo_depth_intra,
            mode_y: mk8(self.mode_y),
            decoded: mkb(self.decoded),
            tqb: mkb(self.tqb),
            pcm: mkb(self.pcm),
            edge_v: mkb(self.edge_v),
            edge_h: mkb(self.edge_h),
            bs_v: mk8(self.bs_v),
            bs_h: mk8(self.bs_h),
            // Row decoders only process intra slices.
            nz_coeff: Plane::default(),
            tu_edge_v: Plane::default(),
            tu_edge_h: Plane::default(),
            pu_edge_v: Plane::default(),
            pu_edge_h: Plane::default(),
            slice_idx: mku16(self.slice_idx),
            cur_slice_idx: 1,
            own_ctbs: None,
            // WPP rows belong to a single slice; cross-slice filtering is not
            // gated within a wavefront. Default both entries to "allow".
            slice_lf_across: vec![true, true],
            slice_deblock: vec![
                SliceDeblock::default(),
                SliceDeblock {
                    disabled: self.deblocking_disabled,
                    beta_offset_div2: self.beta_offset_div2,
                    tc_offset_div2: self.tc_offset_div2,
                },
            ],
            cu_tqb: false,
            cu_chroma_dm: [false; 4],
            cu_intra_nxn: false,
            cu_chroma_modes: [MODE_DC; 4],
            cu_intra_x0: 0,
            cu_intra_y0: 0,
            cu_intra_pu: 64,
            cur_tu_rdpcm: None,
            grid_w: self.grid_w,
            grid_h: self.grid_h,
            ct_depth: mk8(self.ct_depth),
            slice_qp: self.slice_qp,
            qp_y_prev: self.slice_qp,
            qp_y_map: mki(self.qp_y_map),
            cu_qp_delta_val: 0,
            is_cu_qp_delta_coded: false,
            is_cu_chroma_qp_offset_coded: false,
            cu_chroma_qp_offset_cb: 0,
            cu_chroma_qp_offset_cr: 0,
            cu_chroma_qp_offset_enabled: self.cu_chroma_qp_offset_enabled,
            log2_qg: self.log2_qg,
            log2_chroma_qp_offset: self.log2_chroma_qp_offset,
            cur_qp: self.slice_qp,
            sao: mks(self.sao),
            ctb_cols: self.ctb_cols,
            ctb_rows: self.ctb_rows,
            sao_luma: self.sao_luma,
            sao_chroma: self.sao_chroma,
            // WPP and tiles are mutually exclusive; row decoders never see tiles.
            tiles: None,
            cur_tile: crate::tiles::TileArea::WHOLE_PICTURE,
            slice_cb_qp_offset: self.slice_cb_qp_offset,
            slice_cr_qp_offset: self.slice_cr_qp_offset,
            slice_act_y_qp_offset: self.slice_act_y_qp_offset,
            slice_act_cb_qp_offset: self.slice_act_cb_qp_offset,
            slice_act_cr_qp_offset: self.slice_act_cr_qp_offset,
            deblocking_disabled: self.deblocking_disabled,
            beta_offset_div2: self.beta_offset_div2,
            tc_offset_div2: self.tc_offset_div2,
            sign_hiding: self.sign_hiding,
            wpp_snap: None,
            scratch: intra::IntraScratch::new(),
            deq_scratch: box_array(0),
            res_scratch: box_array(0),
            cross_comp_luma: box_array(0),
            deq_scratch16: box_array(0),
            res_scratch16: box_array(0),
            coeff_scratch: crate::cabac::CoeffScratch::new(box_array(0)),
            deferred: None,
            split_retained: None,
            deblock_scratch: crate::deblock::DeblockScratch::default(),
            strong_smoothing: self.strong_smoothing,
            slice_type: self.slice_type,
            may_have_inter: false,
            cabac_init: self.cabac_init,
            pred_weights: self.pred_weights.clone(),
            motion: unsafe { crate::plane::Plane::shared(self.motion.0, self.motion.1) },
            ref_list0: self.ref_list0.clone(),
            ref_list1: self.ref_list1.clone(),
            cur_poc: self.cur_poc,
            mvd_l1_zero: self.mvd_l1_zero,
            temporal_mvp: self.temporal_mvp,
            max_num_merge_cand: self.max_num_merge_cand,
            use_integer_mv: self.use_integer_mv,
            cur_cu_inter: false,
            _curr_pic_ref_active: self.sps.curr_pic_ref_enabled && self.pps.curr_pic_ref_enabled,
            last_pu_merge: false,
            cu_skip_map: Vec::new(),
            collocated_from_l0: self.collocated_from_l0,
            collocated_ref_idx: self.collocated_ref_idx,
            ref_frames: self.ref_frames.clone(),
            mc_pred0: Vec::new(),
            mc_pred1: Vec::new(),
            mc_tmp: Vec::new(),
        })
    }
}

#[inline]
fn qp_bd_offset(bit_depth: u8) -> i32 {
    6 * (bit_depth as i32 - 8)
}

#[inline]
fn qpy_min(bit_depth: u8) -> i32 {
    -qp_bd_offset(bit_depth)
}

#[inline]
fn clamp_qpy(qp: i32, bit_depth: u8) -> i32 {
    qp.clamp(qpy_min(bit_depth), 51)
}

#[inline]
fn derive_qpy_from_delta(prev: i32, delta: i32, bit_depth: u8) -> i32 {
    let off = i64::from(qp_bd_offset(bit_depth));
    let modulus = 52 + off;
    let qp = (i64::from(prev) + i64::from(delta) + 52 + 2 * off).rem_euclid(modulus) - off;
    clamp_qpy(qp as i32, bit_depth)
}

/// Bridges the CABAC engine + palette contexts to the `PaletteBits` trait so the
/// format-independent palette entropy logic in `crate::palette` can drive them.
struct PaletteBridge<'a, 'cab> {
    cab: &'a mut CabacDecoder<'cab>,
    pctx: &'a mut crate::cabac::PaletteContexts,
}

impl crate::palette::PaletteBits for PaletteBridge<'_, '_> {
    fn run_type_flag(&mut self) -> u8 {
        // palette_run_type_flag AND copy_above_indices_for_final_run_flag share
        // the SAME context variable (§9.3.4.2.1): one probability state.
        self.cab.decode_bin(&mut self.pctx.run_type_flag)
    }
    fn transpose_flag(&mut self) -> u8 {
        self.cab.decode_bin(&mut self.pctx.transpose_flag)
    }
    fn run_prefix_bin(&mut self, bin_idx: usize, copy_above: bool) -> u8 {
        // H.265 Table 9-51. The COPY_INDEX first bin is handled separately
        // because its context depends on palette_idx_idc.
        let ctx = match (copy_above, bin_idx) {
            (false, 1 | 2) => Some(3),
            (false, 3 | 4) => Some(4),
            (true, 0) => Some(5),
            (true, 1 | 2) => Some(6),
            (true, 3 | 4) => Some(7),
            _ => None,
        };
        match ctx {
            Some(i) => self.cab.decode_bin(&mut self.pctx.run_prefix[i]),
            None => self.cab.decode_bypass(),
        }
    }
    fn run_prefix_index_bin(&mut self, palette_index: u32) -> u8 {
        // First COPY_INDEX prefix bin: context depends on the palette index
        // bucket (§9.3.4.2.1), sharing contexts [0..2] with the index-mode bins.
        let ci = if palette_index == 0 {
            0
        } else if palette_index < 3 {
            1
        } else {
            2
        };
        self.cab.decode_bin(&mut self.pctx.run_prefix[ci])
    }
    fn bypass(&mut self) -> u8 {
        self.cab.decode_bypass()
    }
    fn bypass_bits(&mut self, n: u32) -> u32 {
        self.cab.decode_bypass_bits(n)
    }
}

/// Dequantize a palette escape value (§8.4.4.2.2). Under cu_transquant_bypass the
/// coded value is the reconstructed sample directly. Otherwise the normative
/// scaling applies:
///   bdShift = (bitDepth + 4)     // = Max(20 − bitDepth, 0) form with tsShift 5
///   tmp = (level * levelScale[qP%6] << (qP/6)) + (1 << (bdShift − 1))
///   rec = Clip3(0, (1<<bitDepth)−1, tmp >> bdShift)
/// where `qP` is the component Qp′ (already including the QpBdOffset).
fn dequant_escape(level: i32, qp_prime: i32, bit_depth: u8, tqb: bool) -> u16 {
    let max = (1i32 << bit_depth) - 1;
    if tqb {
        return level.clamp(0, max) as u16;
    }
    let qp = qp_prime.max(0);
    // Palette escape reconstruction (§8.4.4.2): fixed final shift of 6, +32
    // rounding, independent of bit depth.
    //   tmp = ((level * levelScale[qP%6]) << (qP/6)) + 32
    //   rec = Clip3(0, (1<<bitDepth)-1, tmp >> 6)
    let scaled = ((level as i64 * level_scale(qp % 6) as i64) << (qp / 6)) + 32;
    (scaled >> 6).clamp(0, max as i64) as u16
}

#[inline]
fn level_scale(rem: i32) -> i32 {
    const LS: [i32; 6] = [40, 45, 51, 57, 64, 72];
    LS[rem.rem_euclid(6) as usize]
}

/// Seed the palette predictor (§9.3.2.3): PPS initialisers take precedence over
/// SPS initialisers; absent both, the predictor starts empty.
fn initial_palette_predictor(sps: &Sps, pps: &Pps) -> crate::palette::PalettePredictor {
    let num_comps = if sps.chroma_idc == 0 { 1 } else { 3 };
    let mut p = crate::palette::PalettePredictor::default();
    let init = if pps.palette_predictor_initializer_present {
        &pps.palette_predictor_initializers
    } else {
        &sps.palette_predictor_initializers
    };
    p.reset_from(init, num_comps);
    p
}

fn qp_prime(qp: i32, bit_depth: u8) -> i32 {
    let off = qp_bd_offset(bit_depth);
    (qp + off).clamp(0, 51 + off)
}

#[inline]
fn scaling_matrix_from_lists<'a>(
    pps_scaling_list: Option<&'a ScalingList>,
    sps_scaling_list: Option<&'a ScalingList>,
    component: usize,
    n: usize,
    is_inter: bool,
    transform_skip: bool,
) -> Option<transform::ScalingMatrix<'a>> {
    // HM getUseScalingList(): scaling lists apply to transform skip only for
    // 4x4 TUs. RExt permits larger transform-skip blocks, but those use the
    // neutral inverse-quantisation scale rather than the signaled 8x8/16x16/
    // 32x32 matrices.
    if transform_skip && n != 4 {
        return None;
    }

    let lists = pps_scaling_list.or(sps_scaling_list)?;
    let size_id = (n as u32).trailing_zeros().saturating_sub(2) as usize;
    // Scaling-list IDs are [Intra Y, Cb, Cr, Inter Y, Cb, Cr].
    let matrix_id = component.min(2) + usize::from(is_inter) * 3;
    let (coeffs, dc, flat_16, max_coeff) = lists.matrix(size_id, matrix_id);
    Some(transform::ScalingMatrix::new_with_max(
        coeffs, dc, n, flat_16, max_coeff,
    ))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dequantize_scaled_into_i32(
    exec: &ExecContext,
    levels: &[i32],
    n: usize,
    qp_prime: i32,
    bit_depth: u8,
    extended_precision: bool,
    max_abs_level: i32,
    scaling: Option<transform::ScalingMatrix<'_>>,
    out: &mut [i32],
) {
    let params = transform::dequant_params(n, qp_prime, bit_depth, extended_precision);
    if extended_precision {
        match scaling {
            Some(scaling) if !scaling.is_flat_16() => transform::dequantize_scaled_into_scalar_i32(
                levels,
                n,
                params,
                scaling,
                max_abs_level,
                out,
            ),
            _ => transform::dequantize_into_scalar_i32(levels, n, params, max_abs_level, out),
        }
        return;
    }
    match scaling {
        Some(scaling) if !scaling.is_flat_16() => {
            (exec.dequant_scaled)(levels, n, params, scaling, max_abs_level, out)
        }
        _ => (exec.dequant)(levels, n, params, max_abs_level, out),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dequantize_scaled_into_i16(
    exec: &ExecContext,
    levels: &[i32],
    n: usize,
    qp_prime: i32,
    bit_depth: u8,
    max_abs_level: i32,
    scaling: Option<transform::ScalingMatrix<'_>>,
    out: &mut [i16],
) {
    let params = transform::dequant_params(n, qp_prime, bit_depth, false);
    match scaling {
        Some(scaling) if !scaling.is_flat_16() => {
            (exec.dequant_scaled16)(levels, n, params, scaling, max_abs_level, out)
        }
        _ => (exec.dequant16)(levels, n, params, max_abs_level, out),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dequantize_transform_skip_scaled_into_i32(
    exec: &ExecContext,
    levels: &[i32],
    n: usize,
    qp_prime: i32,
    bit_depth: u8,
    extended_precision: bool,
    max_abs_level: i32,
    scaling: Option<transform::ScalingMatrix<'_>>,
    out: &mut [i32],
) {
    let params = transform::transform_skip_params(n, qp_prime, bit_depth, extended_precision);
    if extended_precision {
        match scaling {
            Some(scaling) if !scaling.is_flat_16() => {
                transform::dequantize_transform_skip_scaled_into_scalar_i32(
                    levels,
                    n,
                    params,
                    scaling,
                    max_abs_level,
                    out,
                )
            }
            _ => transform::dequantize_transform_skip_into_scalar_i32(
                levels,
                n,
                params,
                max_abs_level,
                out,
            ),
        }
        return;
    }
    match scaling {
        Some(scaling) if !scaling.is_flat_16() => {
            (exec.dequant_skip_scaled)(levels, n, params, scaling, max_abs_level, out)
        }
        _ => (exec.dequant_skip)(levels, n, params, max_abs_level, out),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dequantize_transform_skip_scaled_into_i16(
    exec: &ExecContext,
    levels: &[i32],
    n: usize,
    qp_prime: i32,
    bit_depth: u8,
    max_abs_level: i32,
    scaling: Option<transform::ScalingMatrix<'_>>,
    out: &mut [i16],
) {
    let params = transform::transform_skip_params(n, qp_prime, bit_depth, false);
    match scaling {
        Some(scaling) if !scaling.is_flat_16() => {
            (exec.dequant_skip_scaled16)(levels, n, params, scaling, max_abs_level, out)
        }
        _ => (exec.dequant_skip16)(levels, n, params, max_abs_level, out),
    }
}

#[inline]
fn inverse_transform_into_i16(
    exec: &ExecContext,
    coeff: &[i16],
    n: usize,
    bit_depth: u8,
    nx: usize,
    intra_coded_groups: Option<u64>,
    out: &mut [i16],
) {
    if n == 32
        && let Some(coded_groups) = intra_coded_groups
        && let Some(inv_transform) = exec.inv_transform_coded32_16
    {
        inv_transform(coeff, bit_depth, nx, coded_groups, out);
        return;
    }
    (exec.inv_transform16)(coeff, n, bit_depth, nx, out);
}

#[inline]
fn inverse_transform_into_i32(
    exec: &ExecContext,
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    nx: usize,
    extended_precision: bool,
    out: &mut [i32],
) {
    if extended_precision {
        transform::inv_transform_into_scalar_extended(coeff, n, bit_depth, nx, out);
    } else {
        (exec.inv_transform)(coeff, n, bit_depth, nx, out);
    }
}

#[inline]
fn inverse_transform_dst4_into_i32(
    exec: &ExecContext,
    coeff: &[i32],
    bit_depth: u8,
    extended_precision: bool,
    out: &mut [i32],
) {
    if extended_precision {
        transform::inv_transform_dst_into_scalar_extended(coeff, bit_depth, out);
    } else {
        (exec.inv_transform_dst4)(coeff, bit_depth, out);
    }
}

/// Inter CU partition modes (§7.4.9.5).
#[derive(Clone, Copy, PartialEq, Eq)]
enum InterPartMode {
    P2Nx2N,
    P2NxN,
    PNx2N,
    PNxN,
    P2NxnU,
    P2NxnD,
    PnLx2N,
    PnRx2N,
}

impl InterPartMode {
    /// PU rectangles (x, y, w, h) covering the CU at (x0,y0) size cb.
    fn pu_rects(self, x0: usize, y0: usize, cb: usize) -> Vec<(usize, usize, usize, usize)> {
        let h = cb / 2;
        let q = cb / 4;
        match self {
            InterPartMode::P2Nx2N => vec![(x0, y0, cb, cb)],
            InterPartMode::P2NxN => vec![(x0, y0, cb, h), (x0, y0 + h, cb, h)],
            InterPartMode::PNx2N => vec![(x0, y0, h, cb), (x0 + h, y0, h, cb)],
            InterPartMode::PNxN => vec![
                (x0, y0, h, h),
                (x0 + h, y0, h, h),
                (x0, y0 + h, h, h),
                (x0 + h, y0 + h, h, h),
            ],
            InterPartMode::P2NxnU => vec![(x0, y0, cb, q), (x0, y0 + q, cb, cb - q)],
            InterPartMode::P2NxnD => vec![(x0, y0, cb, cb - q), (x0, y0 + cb - q, cb, q)],
            InterPartMode::PnLx2N => vec![(x0, y0, q, cb), (x0 + q, y0, cb - q, cb)],
            InterPartMode::PnRx2N => vec![(x0, y0, cb - q, cb), (x0 + cb - q, y0, q, cb)],
        }
    }

    /// nPbSw/nPbSh from §8.5.3.2.1 equations 8-86 and 8-87. These spans are
    /// used only by the current-picture reference CTB-availability constraint;
    /// asymmetric PUs retain the span of their partition direction.
    #[inline]
    fn ibc_spans(self, cb: usize) -> (usize, usize) {
        let span_w = match self {
            InterPartMode::P2Nx2N | InterPartMode::P2NxN => cb,
            _ => cb / 2,
        };
        let span_h = match self {
            InterPartMode::P2Nx2N | InterPartMode::PNx2N => cb,
            _ => cb / 2,
        };
        (span_w, span_h)
    }
}

/// Neighbor-motion accessor bridging the FullDecoder's per-4x4 motion field and
/// reference frames to the `motion` derivation module.
struct DecoderNeighbors<'a> {
    motion: &'a [MotionInfo],
    decoded: &'a crate::plane::Plane<bool>,
    slice_idx: &'a crate::plane::Plane<u16>,
    cur_slice: u16,
    grid_w: usize,
    w: usize,
    h: usize,
    cur_poc: i32,
    ref_frames: &'a [Arc<RefFramePlanes>],
    ref_list0: &'a [crate::dpb::RefEntry],
    ref_list1: &'a [crate::dpb::RefEntry],
    collocated_from_l0: bool,
    collocated_ref_idx: usize,
    log2_ctb: u32,
    /// The current CTB's tile, so motion neighbor availability rejects
    /// candidates from a different tile (§6.4.1).
    cur_tile: crate::tiles::TileArea,
}

impl<'a> DecoderNeighbors<'a> {
    #[inline]
    fn grid(&self, x: usize, y: usize) -> Option<usize> {
        if x >= self.w || y >= self.h {
            return None;
        }
        Some((y >> 2) * self.grid_w + (x >> 2))
    }
}

impl<'a> crate::motion::Neighbors for DecoderNeighbors<'a> {
    fn motion_at(&self, x: isize, y: isize) -> Option<MotionInfo> {
        if x < 0 || y < 0 {
            return None;
        }
        let g = self.grid(x as usize, y as usize)?;
        self.motion.get(g).copied()
    }

    fn available(&self, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 {
            return false;
        }
        let (x, y) = (x as usize, y as usize);
        match self.grid(x, y) {
            Some(g) => {
                let decoded = self.decoded.get(g).copied().unwrap_or(false);
                if !decoded {
                    return false;
                }
                if self.cur_slice > 1
                    && self.slice_idx.get(g).copied().unwrap_or(u16::MAX) != self.cur_slice
                {
                    return false;
                }
                // A neighbor in a different tile is unavailable for motion
                // derivation (§6.4.1); this also keeps CABAC context selection
                // (skip/split) from reaching across a tile boundary.
                self.cur_tile.contains(x, y)
            }
            None => false,
        }
    }

    fn temporal(
        &self,
        x: usize,
        y: usize,
        list: usize,
        ref_poc: i32,
        cur_poc: i32,
    ) -> Option<crate::inter::Mv> {
        // Use the collocated reference picture (collocated_from_l0 + collocated_ref_idx).
        let col = if self.collocated_from_l0 {
            self.ref_list0.get(self.collocated_ref_idx)
        } else {
            self.ref_list1.get(self.collocated_ref_idx)
        }?;
        // The current picture can appear in the reference lists (SCC
        // current-picture referencing) but is never a valid collocated picture:
        // its own motion field is still being written. §8.5.3.2.8 derives TMVP
        // only from a previously decoded picture.
        if col.poc == cur_poc {
            return None;
        }
        let frame = self.ref_frames.iter().find(|f| f.poc == col.poc)?;
        if frame.width4 == 0 {
            return None;
        }
        // The collocated luma position is masked to a 16×16 grid (§8.5.3.2.8):
        // xColPb = (x >> 4) << 4, yColPb = (y >> 4) << 4. The bottom-right
        // candidate is only valid when it lies inside the picture and within the
        // current CTB row; otherwise the caller must fall back to the center. We
        // therefore reject (return None) instead of clamping to the edge.
        if x >= self.w || y >= self.h {
            return None;
        }
        let xcol = (x >> 4) << 4;
        let ycol = (y >> 4) << 4;
        let bx = xcol >> 2;
        let by = ycol >> 2;
        if bx >= frame.width4 || by >= frame.height4 {
            return None;
        }
        let m = frame.motion.get(by * frame.width4 + bx)?;
        if m.is_intra {
            return None;
        }
        // Collocated MV list selection (§8.5.3.2.9). Pick which of the
        // collocated block's motion vectors to use:
        //  - if it used only L1, take L1; only L0, take L0;
        //  - if bi-predicted: when every active reference of the current slice
        //    precedes the current picture, use the target list `list`;
        //    otherwise use collocated_from_l0_flag.
        let (mv_col, col_ref_poc, col_ref_lt) = if !m.pred.l0 {
            (m.mv[1], m.ref_poc[1], m.ref_lt[1])
        } else if !m.pred.l1 {
            (m.mv[0], m.ref_poc[0], m.ref_lt[0])
        } else {
            let all_before = self.ref_list0.iter().all(|r| r.poc < cur_poc)
                && self.ref_list1.iter().all(|r| r.poc < cur_poc);
            // §8.5.3.2.9: bi-predicted collocated block. When every active
            // reference precedes the current picture, use the target list;
            // otherwise use collocated_from_l0_flag as the list index directly.
            let sel = if all_before {
                list
            } else {
                self.collocated_from_l0 as usize
            };
            (m.mv[sel], m.ref_poc[sel], m.ref_lt[sel])
        };
        // §8.5.3.2.9 long-term handling. The current target reference's
        // long-term status: match its POC in the target list.
        let target_list = if list == 0 {
            &self.ref_list0
        } else {
            &self.ref_list1
        };
        let cur_ref_lt = target_list
            .iter()
            .find(|r| r.poc == ref_poc)
            .map(|r| r.long_term)
            .unwrap_or(false);
        // A mismatch in long-term status between the collocated block's
        // reference and the current target reference makes the temporal
        // candidate unavailable.
        if cur_ref_lt != col_ref_lt {
            return None;
        }
        // A long-term target reference is used unscaled; short-term references
        // scale by POC distance unless the distances already match.
        let col_dist = col.poc - col_ref_poc;
        let cur_dist = cur_poc - ref_poc;
        if cur_ref_lt || col_dist == cur_dist {
            return Some(mv_col);
        }
        Some(crate::motion::scale_mv(mv_col, col_dist, cur_dist))
    }

    fn cur_poc(&self) -> i32 {
        self.cur_poc
    }

    fn ctb_log2(&self) -> u32 {
        self.log2_ctb
    }
}

impl<'cab> FullDecoder<'cab> {
    /// cu_skip_flag with the neighbor-based context increment (§9.3.4.2.2).
    fn decode_cu_skip_flag(&mut self, x0: usize, y0: usize) -> bool {
        // Neighbour availability for the skip-flag context (§9.3.4.2.2) uses the
        // §6.4.1 process: a left/above neighbor in a different slice or tile is
        // unavailable and must not contribute to the context increment.
        let mut inc = 0usize;
        if x0 >= 4
            && self.same_tile(x0 - 1, y0)
            && self.same_slice(x0 - 1, y0)
            && let Some(g) = self.grid_idx(x0 - 1, y0)
            && self.decoded[g]
            && self.motion_is_skip(g)
        {
            inc += 1;
        }
        if y0 >= 4
            && self.same_tile(x0, y0 - 1)
            && self.same_slice(x0, y0 - 1)
            && let Some(g) = self.grid_idx(x0, y0 - 1)
            && self.decoded[g]
            && self.motion_is_skip(g)
        {
            inc += 1;
        }
        self.cab.decode_bin(&mut self.ctx.cu_skip_flag[inc]) != 0
    }

    #[inline]
    fn motion_is_skip(&self, g: usize) -> bool {
        self.cu_skip_map.get(g).copied().unwrap_or(false)
    }

    /// Store a PU's motion across its covered 4x4 blocks.
    fn store_motion(&mut self, x0: usize, y0: usize, w: usize, h: usize, mi: MotionInfo) {
        // Motion-based deblock boundary strength (§8.7.2.4): before overwriting
        // the motion field, mark BS=1 on this PU's left/top edges where the
        // already-decoded neighbor differs enough (different ref picture,
        // different number of MVs, or |ΔMV| ≥ 4 quarter-pel in x or y).
        self.mark_motion_bs(x0, y0, w, h, &mi);
        fill_grid_rect(&mut self.motion, self.grid_w, self.grid_h, x0, y0, w, h, mi);
    }

    /// Mark BS=1 on a PU's left (vertical) and top (horizontal) 8-grid edges
    /// where the neighboring block's motion differs enough to require filtering.
    fn mark_motion_bs(&mut self, x0: usize, y0: usize, w: usize, h: usize, mi: &MotionInfo) {
        let gw = self.grid_w;
        // Left edge at x0 (vertical boundary), on the 8×8 deblock grid.
        if x0 > 0 && (x0).is_multiple_of(8) {
            let gx = x0 / 4;
            let mut yy = y0;
            while yy < (y0 + h).min(self.h) {
                let g = (yy / 4) * gw + gx;
                if let Some(gl) = self.grid_idx(x0 - 1, yy)
                    && self.motion_differs(gl, mi)
                    && self.bs_v[g] < 1
                {
                    self.bs_v[g] = 1;
                    self.edge_v[g] = true;
                }
                yy += 4;
            }
        }
        // Top edge at y0 (horizontal boundary).
        if y0 > 0 && (y0).is_multiple_of(8) {
            let base = (y0 / 4) * gw;
            let mut xx = x0;
            while xx < (x0 + w).min(self.w) {
                let g = base + xx / 4;
                if let Some(gt) = self.grid_idx(xx, y0 - 1)
                    && self.motion_differs(gt, mi)
                    && self.bs_h[g] < 1
                {
                    self.bs_h[g] = 1;
                    self.edge_h[g] = true;
                }
                xx += 4;
            }
        }
    }

    /// Whether stored motion at grid `g` differs from `mi` enough for BS=1.
    fn motion_differs(&self, g: usize, mi: &MotionInfo) -> bool {
        let n = match self.motion.get(g) {
            Some(m) => *m,
            None => return false,
        };
        if n.is_intra {
            return true;
        }
        inter_motion_differs(&n, mi)
    }

    /// Decode an inter (or skip) coding unit: partition, per-PU motion, MC, and
    /// (for non-skip) the inter residual. Prototype: supports PART_2Nx2N and the
    /// symmetric 2NxN/Nx2N partitions; AMP falls back to 2Nx2N geometry.
    fn decode_inter_cu(&mut self, x0: usize, y0: usize, log2_cb: u32, skip: bool) {
        let cb = 1usize << log2_cb;
        self.cur_cu_inter = true;
        // The coding-block boundary is always a transform edge (§8.7.2, mirrored
        // from de265's root markTransformBlockBoundary call): this covers skip
        // CUs and rqt_root_cbf=0 CUs, for which no transform_unit runs.
        self.mark_tu_edges(x0, y0, cb);
        for cells in grid_rect_rows(self.grid_w, self.grid_h, x0, y0, cb, cb) {
            if let Some(row) = self.cu_skip_map.get_mut(cells) {
                row.fill(skip);
            }
        }

        if skip {
            // Skip: single 2Nx2N merge PU, no residual.
            let geom = crate::ibc::PuGeometry {
                cu_x: x0,
                cu_y: y0,
                cu_size: cb,
                pu_x: x0,
                pu_y: y0,
                pu_w: cb,
                pu_h: cb,
                pb_span_w: cb,
                pb_span_h: cb,
            };
            let mut mi = self.decode_merge_pu(geom, 0);
            self.predict_pu(geom, &mut mi);
            self.store_motion(x0, y0, cb, cb, mi);
            self.finish_inter_cu(x0, y0, cb);
            return;
        }

        // Inter part_mode (§7.4.9.5 / 9.3.4.2). Determines PU geometry.
        let part = self.decode_part_mode_inter(log2_cb);
        let pus = part.pu_rects(x0, y0, cb);
        let (pb_span_w, pb_span_h) = part.ibc_spans(cb);
        // Mark the internal prediction-unit split boundaries so their boundary
        // strength is evaluated even when they don't coincide with a TU edge
        // (§8.7.2.4 applies at PU *and* TU edges).
        for &(px, py, pw, ph) in pus.iter() {
            if px > x0 {
                self.mark_pu_edge_v(px, py, ph);
            }
            if py > y0 {
                self.mark_pu_edge_h(px, py, pw);
            }
        }
        // Decode, predict, and publish each PU in coding order. Motion from a
        // previous PU in the same CU is available to later merge/AMVP
        // derivation through §6.4.2, but the picture-level decoded map must not
        // be marked until reconstruction (including residuals) is complete.
        for (i, &(px, py, pw, ph)) in pus.iter().enumerate() {
            let geom = crate::ibc::PuGeometry {
                cu_x: x0,
                cu_y: y0,
                cu_size: cb,
                pu_x: px,
                pu_y: py,
                pu_w: pw,
                pu_h: ph,
                pb_span_w,
                pb_span_h,
            };
            let mut mi = self.decode_prediction_unit(geom, i);
            for list in 0..2 {
                if mi.pred_used(list) && mi.ref_poc[list] == self.cur_poc {
                    mi.mv[list] = crate::ibc::integerize_bv(mi.mv[list]);
                }
            }
            self.predict_pu(geom, &mut mi);
            self.store_motion(px, py, pw, ph, mi);
        }

        // rqt_root_cbf (§7.3.8.5): decoded unless the CU is a 2Nx2N merge, in
        // which case it is inferred = true (a 2Nx2N merge with no residual would
        // have been signaled as SKIP instead, so residual must be present).
        let is_2nx2n_merge = part == InterPartMode::P2Nx2N && self.last_pu_merge;
        let rqt_root_cbf = if is_2nx2n_merge {
            true
        } else {
            self.cab.decode_bin(&mut self.ctx.rqt_root_cbf) != 0
        };
        if rqt_root_cbf {
            // MaxTrafoDepth for inter (§7.4.9.8): max_transform_hierarchy_depth_inter
            // plus interSplitFlag (1 when the residual tree must split because the
            // partition is not 2Nx2N and the hierarchy depth is 0).
            let inter_split_flag = (self.sps.max_transform_hierarchy_inter == 0
                && part != InterPartMode::P2Nx2N) as u32;
            let max_depth = self.sps.max_transform_hierarchy_inter + inter_split_flag;
            // Reuse the transform tree; inter uses no intra prediction (modes
            // unused), residual added on top of the MC prediction already in
            // the planes. intra_split=false; the interSplitFlag rule (part!=2Nx2N
            // forcing a split at depth 0) is approximated via max_depth.
            self.transform_tree(
                x0,
                y0,
                x0,
                y0,
                log2_cb,
                0,
                0,
                &[MODE_DC; 4],
                MODE_DC,
                inter_split_flag != 0,
                max_depth,
                [false; 2],
                [false; 2],
            );
        }

        self.finish_inter_cu(x0, y0, cb);
    }

    /// Decode inter `part_mode` (§9.3.4.2.4). Returns the partition shape.
    fn decode_part_mode_inter(&mut self, log2_cb: u32) -> InterPartMode {
        let bit0 = self.cab.decode_bin(&mut self.ctx.part_mode[0]) != 0;
        if bit0 {
            return InterPartMode::P2Nx2N;
        }
        let bit1 = self.cab.decode_bin(&mut self.ctx.part_mode[1]) != 0;
        if log2_cb > self.log2_min_cb {
            if !self.sps.amp_enabled {
                return if bit1 {
                    InterPartMode::P2NxN
                } else {
                    InterPartMode::PNx2N
                };
            }
            let bit3 = self.cab.decode_bin(&mut self.ctx.part_mode[3]) != 0;
            if bit3 {
                return if bit1 {
                    InterPartMode::P2NxN
                } else {
                    InterPartMode::PNx2N
                };
            }
            let bit4 = self.cab.decode_bypass() != 0;
            match (bit1, bit4) {
                (true, true) => InterPartMode::P2NxnD,
                (true, false) => InterPartMode::P2NxnU,
                (false, false) => InterPartMode::PnLx2N,
                (false, true) => InterPartMode::PnRx2N,
            }
        } else {
            if bit1 {
                return InterPartMode::P2NxN;
            }
            if log2_cb == 3 {
                return InterPartMode::PNx2N;
            }
            let bit2 = self.cab.decode_bin(&mut self.ctx.part_mode[2]) != 0;
            if bit2 {
                InterPartMode::PNx2N
            } else {
                InterPartMode::PNxN
            }
        }
    }

    /// Common post-CU bookkeeping shared with the intra path.
    fn finish_inter_cu(&mut self, x0: usize, y0: usize, cb: usize) {
        self.cur_cu_inter = false;
        self.mark_decoded(x0, y0, cb);
        let cur_qp = clamp_qpy(self.cur_qp, self.bd);
        self.qp_y_prev = cur_qp;
        self.cur_qp = cur_qp;
        self.set_qp(x0, y0, cb, cur_qp);
    }

    /// Build the merge candidate list and select `merge_idx` for a skip/merge PU.
    fn decode_merge_pu(
        &mut self,
        geom: crate::ibc::PuGeometry,
        part_idx: usize,
    ) -> crate::inter::MotionInfo {
        let merge_idx = self.decode_merge_idx();
        self.derive_pu_merge(geom, part_idx, merge_idx)
    }

    fn decode_merge_idx(&mut self) -> usize {
        if self.max_num_merge_cand <= 1 {
            return 0;
        }
        // TR-coded: first bin context, rest bypass, cMax = max_num_merge_cand-1.
        if self.cab.decode_bin(&mut self.ctx.merge_idx) == 0 {
            return 0;
        }
        let mut idx = 1usize;
        while idx < self.max_num_merge_cand - 1 && self.cab.decode_bypass() != 0 {
            idx += 1;
        }
        idx
    }

    /// TwoVersionsOfCurrDecPicFlag from equation 7-40. This is a PPS/SPS
    /// capability flag; it must not be derived from the per-slice decision to
    /// disable SAO or override deblocking.
    #[inline]
    fn two_versions_of_current_picture(&self) -> bool {
        self.pps.curr_pic_ref_enabled
            && (self.sps.sao_enabled
                || !self.pps.deblocking_filter_disabled
                || self.pps.deblocking_filter_override_enabled)
    }

    /// Apply the SCC bi-prediction restriction from §8.5.3.2.1 to either
    /// merge or explicit-AMVP motion. The test is on nPbSw/nPbSh, not the
    /// current PU dimensions: 16x4/16x12 and 4x16/12x16 AMP partitions also
    /// have 8x8 partition spans.
    fn restrict_scc_bipred(&self, pu_w: usize, pu_h: usize, mi: &mut MotionInfo) {
        // x265 is8x8BipredRestriction + restrictBipredMergeCand: the size test
        // is on the PU dimensions (getPartIndexAndSize), width<=8 && height<=8
        // — NOT on partition spans. 16x4 AMP PUs are NOT restricted.
        if !mi.pred.l0
            || !mi.pred.l1
            || pu_w > 8
            || pu_h > 8
            || !self.two_versions_of_current_picture()
        {
            return;
        }
        let frac0 = (mi.mv[0].x & 3) != 0 || (mi.mv[0].y & 3) != 0;
        let frac1 = (mi.mv[1].x & 3) != 0 || (mi.mv[1].y & 3) != 0;
        let identical = mi.mv[0] == mi.mv[1] && mi.ref_poc[0] == mi.ref_poc[1];
        if frac0 && frac1 && !identical {
            mi.pred.l1 = false;
            mi.ref_idx[1] = -1;
            mi.mv[1] = crate::inter::Mv::default();
            mi.ref_poc[1] = 0;
            mi.ref_lt[1] = false;
        }
    }

    fn derive_pu_merge(
        &self,
        geom: crate::ibc::PuGeometry,
        part_idx: usize,
        merge_idx: usize,
    ) -> MotionInfo {
        let crate::ibc::PuGeometry {
            cu_x: cux,
            cu_y: cuy,
            cu_size: cuw,
            pu_x: px,
            pu_y: py,
            pu_w: pw,
            pu_h: ph,
            pb_span_w: _,
            pb_span_h: _,
        } = geom;
        let cuh = cuw;
        let nb = self.neighbors();
        let par_mrg_level = self.pps.log2_parallel_merge_level;
        // singleMCLFlag (§8.5.3.2.1): for 8×8 CUs with a parallel merge level > 2
        // every PU derives its merge list as if it were the whole 2Nx2N CU.
        let single_mcl = par_mrg_level > 2 && cuw == 8;
        // §8.5.3.2.1: an 8×4 / 4×8 PU must not be bi-predicted; a bi-pred merge
        // candidate is converted to uni-L0. Uses the ORIGINAL PU size, before
        // any singleMCLFlag substitution below.
        let no_bi = pw + ph == 12;
        let (orig_pw, orig_ph) = (pw, ph);
        let (px, py, pw, ph, part_idx) = if single_mcl {
            (cux, cuy, cuw, cuh, 0)
        } else {
            (px, py, pw, ph, part_idx)
        };
        let pu = crate::motion::PuGeom {
            x: px,
            y: py,
            w: pw,
            h: ph,
            cu_x: cux,
            cu_y: cuy,
            is_b: self.slice_type == crate::inter::SLICE_B,
            part_idx,
            cu_w: cuw,
            cu_h: cuh,
            par_mrg_level,
            curr_pic_ref: self.pps.curr_pic_ref_enabled,
        };
        let cand = crate::motion::derive_merge(
            &nb,
            &pu,
            merge_idx,
            self.max_num_merge_cand,
            self.temporal_mvp,
            &self.ref_list0,
            &self.ref_list1,
        );
        let mut mi = self.cand_to_motion(&cand);
        let convert = mi.pred.l0 && mi.pred.l1 && no_bi;
        // §8.5.3.2.1: an 8×4 / 4×8 PU is never bi-predicted; a bi-predictive
        // merge candidate is used as uni-L0.
        if convert {
            mi.pred.l1 = false;
            mi.ref_idx[1] = -1;
            mi.mv[1] = crate::inter::Mv::default();
            mi.ref_poc[1] = 0;
            mi.ref_lt[1] = false;
        }
        // Merge candidates are rounded to integer luma-sample precision when
        // use_integer_mv_flag is set, and always when they reference CurrPic
        // (§8.5.3.2.2, equations 8-124/8-125). The SCC bi-prediction
        // restriction is evaluated after this rounding.
        for list in 0..2 {
            if mi.pred_used(list) && (self.use_integer_mv || mi.ref_poc[list] == self.cur_poc) {
                mi.mv[list] = crate::ibc::integerize_bv(mi.mv[list]);
            }
        }
        self.restrict_scc_bipred(orig_pw, orig_ph, &mut mi);
        mi
    }

    fn cand_to_motion(&self, c: &crate::motion::MergeCand) -> MotionInfo {
        let mut mi = MotionInfo {
            pred: c.pred,
            mv: c.mv,
            ref_idx: c.ref_idx,
            ..Default::default()
        };
        if c.pred.l0 && (c.ref_idx[0] as usize) < self.ref_list0.len() {
            mi.ref_poc[0] = self.ref_list0[c.ref_idx[0] as usize].poc;
            mi.ref_lt[0] = self.ref_list0[c.ref_idx[0] as usize].long_term;
        }
        if c.pred.l1 && (c.ref_idx[1] as usize) < self.ref_list1.len() {
            mi.ref_poc[1] = self.ref_list1[c.ref_idx[1] as usize].poc;
            mi.ref_lt[1] = self.ref_list1[c.ref_idx[1] as usize].long_term;
        }
        mi
    }

    fn neighbors(&self) -> DecoderNeighbors<'_> {
        DecoderNeighbors {
            motion: self.motion.whole(),
            log2_ctb: self.log2_ctb,
            decoded: &self.decoded,
            slice_idx: &self.slice_idx,
            cur_slice: self.cur_slice_idx,
            grid_w: self.grid_w,
            w: self.w,
            h: self.h,
            cur_poc: self.cur_poc,
            ref_frames: &self.ref_frames,
            ref_list0: &self.ref_list0,
            ref_list1: &self.ref_list1,
            collocated_from_l0: self.collocated_from_l0,
            collocated_ref_idx: self.collocated_ref_idx,
            cur_tile: self.cur_tile,
        }
    }

    /// Decode a non-merge prediction unit: merge_flag, then either merge or the
    /// AMVP path (inter_pred_idc, ref_idx, mvd, mvp_flag).
    fn decode_prediction_unit(
        &mut self,
        geom: crate::ibc::PuGeometry,
        part_idx: usize,
    ) -> MotionInfo {
        let crate::ibc::PuGeometry {
            cu_x,
            cu_y,
            cu_size: cuw,
            pu_x: px,
            pu_y: py,
            pu_w: pw,
            pu_h: ph,
            ..
        } = geom;
        let cuh = cuw;
        let merge = self.cab.decode_bin(&mut self.ctx.merge_flag) != 0;
        self.last_pu_merge = merge;
        if merge {
            return self.decode_merge_pu(geom, part_idx);
        }
        let is_b = self.slice_type == crate::inter::SLICE_B;
        // inter_pred_idc: PRED_L0 / PRED_L1 / PRED_BI.
        let (use_l0, use_l1) = if is_b {
            let ct_depth = self.log2_ctb.saturating_sub(cuw.trailing_zeros()) as usize;
            self.decode_inter_pred_idc(pw, ph, ct_depth)
        } else {
            (true, false)
        };

        let mut mi = MotionInfo {
            pred: crate::inter::PredFlags {
                l0: use_l0,
                l1: use_l1,
            },
            ..Default::default()
        };

        if use_l0 {
            let (mv, ridx, poc) =
                self.decode_mvd_amvp(px, py, pw, ph, cu_x, cu_y, cuw, cuh, part_idx, 0, false);
            mi.mv[0] = mv;
            mi.ref_idx[0] = ridx as i8;
            mi.ref_poc[0] = poc;
            mi.ref_lt[0] = self
                .ref_list0
                .get(ridx)
                .map(|r| r.long_term)
                .unwrap_or(false);
        } else {
            mi.ref_idx[0] = -1;
        }
        if use_l1 {
            let zero = self.mvd_l1_zero && use_l0;
            let (mv, ridx, poc) =
                self.decode_mvd_amvp(px, py, pw, ph, cu_x, cu_y, cuw, cuh, part_idx, 1, zero);
            mi.mv[1] = mv;
            mi.ref_idx[1] = ridx as i8;
            mi.ref_poc[1] = poc;
            mi.ref_lt[1] = self
                .ref_list1
                .get(ridx)
                .map(|r| r.long_term)
                .unwrap_or(false);
        } else {
            mi.ref_idx[1] = -1;
        }
        // NOTE: the SCC 8×8 bi-pred restriction (§8.5.3.2.1) is part of the
        // MERGE derivation only. For explicitly coded (AMVP) motion it is a
        // bitstream conformance constraint on the encoder, not a decoder-side
        // conversion — x265's reconstruction keeps explicitly coded BI as BI.
        mi
    }

    fn decode_inter_pred_idc(&mut self, pw: usize, ph: usize, ct_depth: usize) -> (bool, bool) {
        // §7.3.8.6 / §9.3.4.2.2: for an 8×4 or 4×8 PU (nPbW+nPbH == 12) bi-
        // prediction is disallowed, so only the L0/L1 selection bin (ctx 4) is
        // coded. Otherwise the first bin (ctx = CtDepth of the CU) chooses BI vs
        // uni; on uni, ctx 4 selects the list.
        if pw + ph == 12 {
            let l1 = self.cab.decode_bin(&mut self.ctx.inter_pred_idc[4]) != 0;
            return if l1 { (false, true) } else { (true, false) };
        }
        let bi = self
            .cab
            .decode_bin(&mut self.ctx.inter_pred_idc[ct_depth.min(4)])
            != 0;
        if bi {
            return (true, true);
        }
        let l1 = self.cab.decode_bin(&mut self.ctx.inter_pred_idc[4]) != 0;
        if l1 { (false, true) } else { (true, false) }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_mvd_amvp(
        &mut self,
        px: usize,
        py: usize,
        pw: usize,
        ph: usize,
        cu_x: usize,
        cu_y: usize,
        cuw: usize,
        cuh: usize,
        part_idx: usize,
        list: usize,
        mvd_zero: bool,
    ) -> (crate::inter::Mv, usize, i32) {
        let list_len = if list == 0 {
            self.ref_list0.len()
        } else {
            self.ref_list1.len()
        };
        let ref_idx = self.decode_ref_idx(list_len);
        let mvd = if mvd_zero {
            crate::inter::Mv::default()
        } else {
            self.decode_mvd()
        };
        let mvp_flag = self.cab.decode_bin(&mut self.ctx.mvp_flag) != 0;

        let ref_poc = if list == 0 {
            self.ref_list0
                .get(ref_idx)
                .map(|r| r.poc)
                .unwrap_or(self.cur_poc)
        } else {
            self.ref_list1
                .get(ref_idx)
                .map(|r| r.poc)
                .unwrap_or(self.cur_poc)
        };
        let nb = self.neighbors();
        let pu = crate::motion::PuGeom {
            x: px,
            y: py,
            w: pw,
            h: ph,
            cu_x,
            cu_y,
            is_b: self.slice_type == crate::inter::SLICE_B,
            part_idx,
            cu_w: cuw,
            cu_h: cuh,
            par_mrg_level: self.pps.log2_parallel_merge_level,
            curr_pic_ref: self.pps.curr_pic_ref_enabled,
        };
        let preds = crate::motion::derive_amvp(
            &nb,
            &pu,
            list,
            ref_poc,
            self.temporal_mvp,
            &self.ref_list0,
            &self.ref_list1,
        );
        let mvp = preds[mvp_flag as usize];
        let integer = self.use_integer_mv || ref_poc == self.cur_poc;
        let mv = crate::inter::Mv::new(
            combine_mvp_mvd(mvp.x, mvd.x, integer),
            combine_mvp_mvd(mvp.y, mvd.y, integer),
        );
        (mv, ref_idx, ref_poc)
    }

    fn decode_ref_idx(&mut self, list_len: usize) -> usize {
        if list_len <= 1 {
            return 0;
        }
        if self.cab.decode_bin(&mut self.ctx.ref_idx[0]) == 0 {
            return 0;
        }
        if list_len == 2 {
            return 1;
        }
        let mut idx = 1usize;
        if self.cab.decode_bin(&mut self.ctx.ref_idx[1]) == 0 {
            return idx;
        }
        idx = 2;
        // Remaining bins are bypass (TR), cMax = list_len-1.
        while idx < list_len - 1 && self.cab.decode_bypass() != 0 {
            idx += 1;
        }
        idx
    }

    /// Decode a motion vector difference (§7.3.8.9).
    fn decode_mvd(&mut self) -> crate::inter::Mv {
        let g0x = self.cab.decode_bin(&mut self.ctx.abs_mvd_greater01[0]) != 0;
        let g0y = self.cab.decode_bin(&mut self.ctx.abs_mvd_greater01[0]) != 0;
        let g1x = if g0x {
            self.cab.decode_bin(&mut self.ctx.abs_mvd_greater01[1]) != 0
        } else {
            false
        };
        let g1y = if g0y {
            self.cab.decode_bin(&mut self.ctx.abs_mvd_greater01[1]) != 0
        } else {
            false
        };
        let x = self.decode_mvd_component(g0x, g1x);
        let y = self.decode_mvd_component(g0y, g1y);
        crate::inter::Mv::new(x as i16, y as i16)
    }

    fn decode_mvd_component(&mut self, greater0: bool, greater1: bool) -> i32 {
        if !greater0 {
            return 0;
        }
        let mut abs = 1i32;
        if greater1 {
            // abs_mvd_minus2 EG1-coded (bypass).
            abs = 2 + self.decode_eg1_bypass() as i32;
        }
        let sign = self.cab.decode_bypass();
        if sign != 0 { -abs } else { abs }
    }

    /// Exp-Golomb order-1 bypass decode (used for abs_mvd_minus2).
    fn decode_eg1_bypass(&mut self) -> u32 {
        let k = 1u32; // order 1
        let mut value = 0u32;
        // prefix: count leading 1s
        let mut lead = 0u32;
        while self.cab.decode_bypass() != 0 {
            lead += 1;
            if lead > 30 {
                break;
            }
        }
        let total = lead + k;
        for _ in 0..total {
            value = (value << 1) | self.cab.decode_bypass() as u32;
        }
        // Guard the shifts: a CABAC desync can drive `total` up to the cap, and
        // `1 << 32` is UB/panics. Saturate instead of overflowing.
        let hi = 1u32.checked_shl(total).unwrap_or(0);
        let lo = 1u32 << k;
        value.wrapping_add(hi.wrapping_sub(lo))
    }

    /// Motion-compensate a PU into the reconstruction planes.
    /// Return the active weighted-prediction table iff the PPS enables it for
    /// this slice type (weighted_pred for P, weighted_bipred for B). Otherwise
    /// default (non-weighted) averaging is used.
    fn luma_weighted(&self) -> Option<&crate::inter::PredWeightTable> {
        let enabled = match self.slice_type {
            crate::inter::SLICE_P => self.pps.weighted_pred,
            crate::inter::SLICE_B => self.pps.weighted_bipred,
            _ => false,
        };
        if enabled {
            self.pred_weights.as_ref()
        } else {
            None
        }
    }

    fn motion_compensate(&mut self, geom: crate::ibc::PuGeometry, mi: &MotionInfo) {
        let (x0, y0, w, h) = (geom.pu_x, geom.pu_y, geom.pu_w, geom.pu_h);
        let bd = self.bd;
        let bd_c = self.bd_c;
        let weighted = self.luma_weighted().cloned();
        let current_mv0 = (mi.pred.l0
            && mi.ref_idx[0] >= 0
            && self
                .ref_list0
                .get(mi.ref_idx[0] as usize)
                .is_some_and(|reference| reference.poc == self.cur_poc))
        .then(|| crate::ibc::integerize_bv(mi.mv[0]));
        let current_mv1 = (mi.pred.l1
            && mi.ref_idx[1] >= 0
            && self
                .ref_list1
                .get(mi.ref_idx[1] as usize)
                .is_some_and(|reference| reference.poc == self.cur_poc))
        .then(|| crate::ibc::integerize_bv(mi.mv[1]));
        // Keep address safety separate from the normative BV conformance
        // checker. A conservative checker false-negative must not replace a
        // safely readable current-picture reference with mid-grey. The boolean
        // is retained for diagnostics/tests but does not gate reconstruction.
        let current_src0 = current_mv0.and_then(|mv| {
            crate::ibc::source_origin(x0, y0, w, h, mv, self.w, self.h)
                .map(|origin| (origin, self.ibc_bv_valid(geom, mv)))
        });
        let current_src1 = current_mv1.and_then(|mv| {
            crate::ibc::source_origin(x0, y0, w, h, mv, self.w, self.h)
                .map(|origin| (origin, self.ibc_bv_valid(geom, mv)))
        });

        let len = w.saturating_mul(h);
        if len != 0 {
            self.mc_pred0.resize(len, 0);
            self.mc_pred1.resize(len, 0);

            let luma0 = if let Some(((sx, sy), _conforming)) = current_src0 {
                crate::ibc::load_internal_block(
                    self.y.whole(),
                    self.w,
                    sx,
                    sy,
                    w,
                    h,
                    bd,
                    &mut self.mc_pred0[..len],
                )
            } else if mi.pred.l0 {
                if let Some(frame) = ref_frame_for_lists(
                    &self.ref_frames,
                    &self.ref_list0,
                    &self.ref_list1,
                    mi.ref_idx[0],
                    0,
                ) {
                    let rp = crate::mc::RefPlane {
                        data: &frame.planes.y,
                        stride: frame.planes.width,
                        width: frame.planes.width,
                        height: frame.planes.height,
                    };
                    let ix = x0 as isize + (mi.mv[0].x >> 2) as isize;
                    let iy = y0 as isize + (mi.mv[0].y >> 2) as isize;
                    let fx = (mi.mv[0].x & 3) as usize;
                    let fy = (mi.mv[0].y & 3) as usize;
                    (self.exec.motion_luma_interp)(
                        &rp,
                        ix,
                        iy,
                        fx,
                        fy,
                        w,
                        h,
                        bd,
                        &mut self.mc_pred0[..len],
                        &mut self.mc_tmp,
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            };

            let luma1 = if let Some(((sx, sy), _conforming)) = current_src1 {
                crate::ibc::load_internal_block(
                    self.y.whole(),
                    self.w,
                    sx,
                    sy,
                    w,
                    h,
                    bd,
                    &mut self.mc_pred1[..len],
                )
            } else if mi.pred.l1 {
                if let Some(frame) = ref_frame_for_lists(
                    &self.ref_frames,
                    &self.ref_list0,
                    &self.ref_list1,
                    mi.ref_idx[1],
                    1,
                ) {
                    let rp = crate::mc::RefPlane {
                        data: &frame.planes.y,
                        stride: frame.planes.width,
                        width: frame.planes.width,
                        height: frame.planes.height,
                    };
                    let ix = x0 as isize + (mi.mv[1].x >> 2) as isize;
                    let iy = y0 as isize + (mi.mv[1].y >> 2) as isize;
                    let fx = (mi.mv[1].x & 3) as usize;
                    let fy = (mi.mv[1].y & 3) as usize;
                    (self.exec.motion_luma_interp)(
                        &rp,
                        ix,
                        iy,
                        fx,
                        fy,
                        w,
                        h,
                        bd,
                        &mut self.mc_pred1[..len],
                        &mut self.mc_tmp,
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if x0 < self.w && y0 < self.h {
                let valid_w = w.min(self.w - x0);
                let valid_h = h.min(self.h - y0);
                let dst_off = y0 * self.w + x0;
                let dst_stride = self.w;
                let uni_mc = self.exec.motion_uni_mc;
                let bi_mc = self.exec.motion_bi_mc;
                let uni_mc_weighted = self.exec.motion_uni_mc_weighted;
                let bi_mc_weighted = self.exec.motion_bi_mc_weighted;
                let dst = &mut self.y.whole_mut()[dst_off..];

                match (luma0, luma1) {
                    (true, true) => {
                        if let Some(wt) = &weighted {
                            let (w0, o0) = wt.luma(0, mi.ref_idx[0]);
                            let (w1, o1) = wt.luma(1, mi.ref_idx[1]);
                            bi_mc_weighted(
                                &self.mc_pred0[..len],
                                &self.mc_pred1[..len],
                                w,
                                h,
                                valid_w,
                                valid_h,
                                bd,
                                w0,
                                o0,
                                w1,
                                o1,
                                wt.luma_log2_denom,
                                dst,
                                dst_stride,
                            );
                        } else {
                            bi_mc(
                                &self.mc_pred0[..len],
                                &self.mc_pred1[..len],
                                w,
                                h,
                                valid_w,
                                valid_h,
                                bd,
                                dst,
                                dst_stride,
                            );
                        }
                    }
                    (true, false) | (false, true) => {
                        let (list, ridx, src) = if luma0 {
                            (0, mi.ref_idx[0], &self.mc_pred0[..len])
                        } else {
                            (1, mi.ref_idx[1], &self.mc_pred1[..len])
                        };
                        if let Some(wt) = &weighted {
                            let (wgt, off) = wt.luma(list, ridx);
                            uni_mc_weighted(
                                src,
                                w,
                                h,
                                valid_w,
                                valid_h,
                                bd,
                                wgt,
                                off,
                                wt.luma_log2_denom,
                                dst,
                                dst_stride,
                            );
                        } else {
                            uni_mc(src, w, h, valid_w, valid_h, bd, dst, dst_stride);
                        }
                    }
                    (false, false) => {
                        // No usable reference (e.g. a reference missing during
                        // random access). Write the defined mid-grey
                        // "unavailable reference" value (§8.3.3) instead of
                        // leaving stale/zero luma so output is deterministic.
                        let gray = 1u16 << bd.saturating_sub(1);
                        for r in 0..valid_h {
                            let row = r * dst_stride;
                            for c in 0..valid_w {
                                dst[row + c] = gray;
                            }
                        }
                    }
                }
            }
        }

        // Chroma motion compensation (chroma MV derived per SubWidthC/SubHeightC).
        if !self.sps.chroma.is_monochrome() {
            let cw = w / self.sub_w;
            let ch = h / self.sub_h;
            let clen = cw.saturating_mul(ch);
            if clen == 0 {
                return;
            }
            let cx = x0 / self.sub_w;
            let cy = y0 / self.sub_h;
            self.mc_pred0.resize(clen, 0);
            self.mc_pred1.resize(clen, 0);

            for plane in 0..2 {
                let c0 = if let Some(mv) = current_mv0 {
                    if current_src0.is_some() {
                        // A current-picture BV is integer in luma units, but it
                        // can still be fractional on a subsampled chroma grid
                        // (for example an odd luma BV in 4:2:0). Use the normal
                        // chroma interpolation kernel against the live,
                        // pre-filter current picture rather than truncating the
                        // chroma source coordinate.
                        let data = if plane == 0 {
                            self.cb.whole()
                        } else {
                            self.cr.whole()
                        };
                        let rp = crate::mc::RefPlane {
                            data,
                            stride: self.cw,
                            width: self.cw,
                            height: self.ch,
                        };
                        let mvcx = mv.x as isize * 2 / self.sub_w as isize;
                        let mvcy = mv.y as isize * 2 / self.sub_h as isize;
                        let ix = cx as isize + (mvcx >> 3);
                        let iy = cy as isize + (mvcy >> 3);
                        let fx = (mvcx & 7) as usize;
                        let fy = (mvcy & 7) as usize;
                        (self.exec.motion_chroma_interp)(
                            &rp,
                            ix,
                            iy,
                            fx,
                            fy,
                            cw,
                            ch,
                            bd_c,
                            &mut self.mc_pred0[..clen],
                            &mut self.mc_tmp,
                        );
                        true
                    } else {
                        false
                    }
                } else if mi.pred.l0 {
                    if let Some(frame) = ref_frame_for_lists(
                        &self.ref_frames,
                        &self.ref_list0,
                        &self.ref_list1,
                        mi.ref_idx[0],
                        0,
                    ) {
                        let data = if plane == 0 {
                            &frame.planes.cb
                        } else {
                            &frame.planes.cr
                        };
                        let rp = crate::mc::RefPlane {
                            data,
                            stride: frame.cw,
                            width: frame.cw,
                            height: frame.ch,
                        };
                        let mvcx = mi.mv[0].x as isize * 2 / self.sub_w as isize;
                        let mvcy = mi.mv[0].y as isize * 2 / self.sub_h as isize;
                        let ix = cx as isize + (mvcx >> 3);
                        let iy = cy as isize + (mvcy >> 3);
                        let fx = (mvcx & 7) as usize;
                        let fy = (mvcy & 7) as usize;
                        (self.exec.motion_chroma_interp)(
                            &rp,
                            ix,
                            iy,
                            fx,
                            fy,
                            cw,
                            ch,
                            bd_c,
                            &mut self.mc_pred0[..clen],
                            &mut self.mc_tmp,
                        );
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };

                let c1 = if let Some(mv) = current_mv1 {
                    if current_src1.is_some() {
                        let data = if plane == 0 {
                            self.cb.whole()
                        } else {
                            self.cr.whole()
                        };
                        let rp = crate::mc::RefPlane {
                            data,
                            stride: self.cw,
                            width: self.cw,
                            height: self.ch,
                        };
                        let mvcx = mv.x as isize * 2 / self.sub_w as isize;
                        let mvcy = mv.y as isize * 2 / self.sub_h as isize;
                        let ix = cx as isize + (mvcx >> 3);
                        let iy = cy as isize + (mvcy >> 3);
                        let fx = (mvcx & 7) as usize;
                        let fy = (mvcy & 7) as usize;
                        (self.exec.motion_chroma_interp)(
                            &rp,
                            ix,
                            iy,
                            fx,
                            fy,
                            cw,
                            ch,
                            bd_c,
                            &mut self.mc_pred1[..clen],
                            &mut self.mc_tmp,
                        );
                        true
                    } else {
                        false
                    }
                } else if mi.pred.l1 {
                    if let Some(frame) = ref_frame_for_lists(
                        &self.ref_frames,
                        &self.ref_list0,
                        &self.ref_list1,
                        mi.ref_idx[1],
                        1,
                    ) {
                        let data = if plane == 0 {
                            &frame.planes.cb
                        } else {
                            &frame.planes.cr
                        };
                        let rp = crate::mc::RefPlane {
                            data,
                            stride: frame.cw,
                            width: frame.cw,
                            height: frame.ch,
                        };
                        let mvcx = mi.mv[1].x as isize * 2 / self.sub_w as isize;
                        let mvcy = mi.mv[1].y as isize * 2 / self.sub_h as isize;
                        let ix = cx as isize + (mvcx >> 3);
                        let iy = cy as isize + (mvcy >> 3);
                        let fx = (mvcx & 7) as usize;
                        let fy = (mvcy & 7) as usize;
                        (self.exec.motion_chroma_interp)(
                            &rp,
                            ix,
                            iy,
                            fx,
                            fy,
                            cw,
                            ch,
                            bd_c,
                            &mut self.mc_pred1[..clen],
                            &mut self.mc_tmp,
                        );
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };

                if cx >= self.cw || cy >= self.ch {
                    continue;
                }
                let valid_w = cw.min(self.cw - cx);
                let valid_h = ch.min(self.ch - cy);
                let c_stride = self.cw;
                let dst_off = cy * c_stride + cx;
                let uni_mc = self.exec.motion_uni_mc;
                let bi_mc = self.exec.motion_bi_mc;
                let uni_mc_weighted = self.exec.motion_uni_mc_weighted;
                let bi_mc_weighted = self.exec.motion_bi_mc_weighted;
                let dst = if plane == 0 {
                    &mut self.cb.whole_mut()[dst_off..]
                } else {
                    &mut self.cr.whole_mut()[dst_off..]
                };

                match (c0, c1) {
                    (true, true) => {
                        if let Some(wt) = &weighted {
                            let (w0, o0) = wt.chroma(0, mi.ref_idx[0], plane);
                            let (w1, o1) = wt.chroma(1, mi.ref_idx[1], plane);
                            bi_mc_weighted(
                                &self.mc_pred0[..clen],
                                &self.mc_pred1[..clen],
                                cw,
                                ch,
                                valid_w,
                                valid_h,
                                bd_c,
                                w0,
                                o0,
                                w1,
                                o1,
                                wt.chroma_log2_denom,
                                dst,
                                c_stride,
                            );
                        } else {
                            bi_mc(
                                &self.mc_pred0[..clen],
                                &self.mc_pred1[..clen],
                                cw,
                                ch,
                                valid_w,
                                valid_h,
                                bd_c,
                                dst,
                                c_stride,
                            );
                        }
                    }
                    (true, false) | (false, true) => {
                        let (list, ridx, src) = if c0 {
                            (0, mi.ref_idx[0], &self.mc_pred0[..clen])
                        } else {
                            (1, mi.ref_idx[1], &self.mc_pred1[..clen])
                        };
                        if let Some(wt) = &weighted {
                            let (wgt, off) = wt.chroma(list, ridx, plane);
                            uni_mc_weighted(
                                src,
                                cw,
                                ch,
                                valid_w,
                                valid_h,
                                bd_c,
                                wgt,
                                off,
                                wt.chroma_log2_denom,
                                dst,
                                c_stride,
                            );
                        } else {
                            uni_mc(src, cw, ch, valid_w, valid_h, bd_c, dst, c_stride);
                        }
                    }
                    (false, false) => {
                        // Missing chroma reference: defined mid-grey (§8.3.3).
                        let gray = 1u16 << bd_c.saturating_sub(1);
                        for r in 0..valid_h {
                            let row = r * c_stride;
                            for cc in 0..valid_w {
                                dst[row + cc] = gray;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Predict one PU. Current-picture references are loaded unfiltered into
    /// the same internal-precision buffers as ordinary references, which also
    /// supports L1 and bi-predictive current-picture use.
    fn predict_pu(&mut self, geom: crate::ibc::PuGeometry, mi: &mut MotionInfo) {
        self.motion_compensate(geom, mi);
    }

    /// Inject the current picture's inter state (POC + reference lists + frames)
    /// before decoding. Called by the video driver after DPB list construction.
    pub(crate) fn set_inter_state(
        &mut self,
        cur_poc: i32,
        ref_list0: Vec<crate::dpb::RefEntry>,
        ref_list1: Vec<crate::dpb::RefEntry>,
        ref_frames: Vec<Arc<RefFramePlanes>>,
    ) {
        self.cur_poc = cur_poc;
        self.ref_list0 = ref_list0;
        self.ref_list1 = ref_list1;
        self.ref_frames = ref_frames;
    }

    /// Extract the coded picture's motion field and grid dimensions for storage
    /// in the DPB (temporal MV prediction of later pictures).
    pub(crate) fn take_motion(&mut self) -> Result<(Vec<MotionInfo>, usize, usize), DecodeError> {
        self.ensure_motion()?;
        Ok((self.motion.take_vec(), self.grid_w, self.grid_h))
    }

    /// Allocate the inter-only maps once, when the first P/B slice starts.
    /// Any earlier I slices already wrote their strengths directly. Their
    /// remaining cells start with intra motion, no skip and no inter edges.
    fn ensure_inter_maps(&mut self) -> Result<(), DecodeError> {
        self.ensure_motion()?;
        if self.may_have_inter {
            return Ok(());
        }
        let cells = self.grid_w * self.grid_h;
        self.nz_coeff = Plane::owned(try_vec![false; cells, "decoder block map"]);
        self.tu_edge_v = Plane::owned(try_vec![false; cells, "decoder block map"]);
        self.tu_edge_h = Plane::owned(try_vec![false; cells, "decoder block map"]);
        self.pu_edge_v = Plane::owned(try_vec![false; cells, "decoder block map"]);
        self.pu_edge_h = Plane::owned(try_vec![false; cells, "decoder block map"]);
        self.cu_skip_map = try_vec![false; cells, "CU skip map"];
        self.may_have_inter = true;
        Ok(())
    }

    /// Build the motion field, every block intra, unless it already exists.
    /// An all-intra picture needs it only if it enters the DPB.
    fn ensure_motion(&mut self) -> Result<(), DecodeError> {
        let cells = self.grid_w * self.grid_h;
        if self.motion.len() != cells {
            self.motion = crate::plane::Plane::owned(try_vec![
                MotionInfo::intra();
                cells,
                "motion map"
            ]);
        }
        Ok(())
    }

    /// Whether 4×4 grid cell `cell` is intra-coded. Without P/B slices every
    /// cell is, and the motion field does not exist.
    #[inline]
    fn cell_is_intra(&self, cell: usize) -> bool {
        !self.may_have_inter || self.motion.get(cell).is_some_and(|motion| motion.is_intra)
    }
}

/// Combine one AMVP predictor component with its coded MVD. For integer-MV
/// slices and current-picture references the MVD is expressed in integer luma
/// samples, while the stored MV remains in quarter-sample units (§8.5.3.2.1).
#[inline]
fn combine_mvp_mvd(pred: i16, diff: i16, integer: bool) -> i16 {
    if integer {
        (pred >> 2).wrapping_add(diff).wrapping_mul(4)
    } else {
        pred.wrapping_add(diff)
    }
}

#[inline]
fn ref_frame_for_lists<'a>(
    ref_frames: &'a [Arc<RefFramePlanes>],
    ref_list0: &[crate::dpb::RefEntry],
    ref_list1: &[crate::dpb::RefEntry],
    ref_idx: i8,
    list: usize,
) -> Option<&'a RefFramePlanes> {
    if ref_idx < 0 {
        return None;
    }
    let entry = if list == 0 {
        ref_list0.get(ref_idx as usize)
    } else {
        ref_list1.get(ref_idx as usize)
    }?;
    ref_frames
        .iter()
        .map(Arc::as_ref)
        .find(|f| f.poc == entry.poc)
}

#[inline]
fn add_residual_into_i32(
    exec: &ExecContext,
    dst: &mut BlockMut<'_, u16>,
    pred: &[u16],
    res: &[i32],
    n: usize,
    bit_depth: u8,
) {
    if !crate::reconstruct::can_reconstruct_full_block(dst, pred, res, n, bit_depth) {
        crate::reconstruct::add_residual_into_scalar(dst, pred, res, n, bit_depth);
        return;
    }
    (exec.reconstruct)(dst, pred, res, n, bit_depth);
}

#[inline]
fn add_residual_into_i16(
    exec: &ExecContext,
    dst: &mut BlockMut<'_, u16>,
    pred: &[u16],
    res: &[i16],
    n: usize,
    bit_depth: u8,
) {
    if !crate::reconstruct::can_reconstruct_full_block(dst, pred, res, n, bit_depth) {
        crate::reconstruct::add_residual_into_scalar16(dst, pred, res, n, bit_depth);
        return;
    }
    (exec.reconstruct16)(dst, pred, res, n, bit_depth);
}

/// Chroma QP mapping (Table 8-10). The input qPi is a nominal signed QP, so
/// high-bit-depth streams may legitimately pass negative values. The returned
/// QpC is still nominal/signed; callers add QpBdOffsetC with `qp_prime`.
pub(crate) fn qpc(qpi: i32, chroma_idc: u8, bit_depth: u8) -> i32 {
    let qpi = qpi.clamp(-qp_bd_offset(bit_depth), 57);
    if chroma_idc != 1 {
        // 4:2:2 / 4:4:4: QpC = min(qPi, 51), preserving negative QP.
        return qpi.min(51);
    }
    if qpi < 30 {
        qpi
    } else if qpi > 43 {
        qpi - 6
    } else {
        const T: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
        T[(qpi - 30) as usize]
    }
}

/// Parsed slice-segment header fields the reconstruction path needs.
#[derive(Clone, Debug)]
pub(crate) struct SliceHeader {
    /// SliceQpY = init_qp + slice_qp_delta.
    pub(crate) slice_qp: i32,
    /// Per-slice SAO enable for luma / chroma.
    pub(crate) sao_luma: bool,
    pub(crate) sao_chroma: bool,
    /// Byte offset in the RBSP where CABAC slice data begins.
    pub(crate) cabac_offset: usize,
    /// slice_cb_qp_offset / slice_cr_qp_offset (0 when not present). Added to the
    /// PPS chroma offsets during chroma QP derivation.
    pub(crate) cb_qp_offset: i32,
    pub(crate) cr_qp_offset: i32,
    /// cu_chroma_qp_offset_enabled_flag from the slice header.
    pub(crate) cu_chroma_qp_offset_enabled: bool,
    /// slice_act_y/cb/cr_qp_offset (0 when not present); added to the PPS ACT
    /// offsets for the residual colour transform (§7.4.7.1).
    pub(crate) act_y_qp_offset: i32,
    pub(crate) act_cb_qp_offset: i32,
    pub(crate) act_cr_qp_offset: i32,
    /// Effective deblocking state for this slice: the PPS values unless the slice
    /// header overrides them (`deblocking_filter_override_flag`).
    pub(crate) deblocking_disabled: bool,
    pub(crate) beta_offset_div2: i32,
    pub(crate) tc_offset_div2: i32,
    /// CTB raster address where this slice segment starts (0 for the first).
    pub(crate) slice_segment_address: usize,
    /// True when this is the first slice segment of the picture.
    pub(crate) first_slice_in_pic: bool,
    /// no_output_of_prior_pics_flag (IRAP only): when set, pictures still pending
    /// output in the DPB are discarded rather than emitted (§C.5.2.2).
    pub(crate) no_output_of_prior_pics: bool,
    /// True for a dependent slice segment (inherits the previous segment's
    /// header state and CABAC contexts rather than re-initialising).
    pub(crate) dependent_slice_segment: bool,
    /// 0 = B, 1 = P, 2 = I (matches HEVC `slice_type`).
    pub(crate) slice_type: u8,
    /// Picture order count LSB (`slice_pic_order_cnt_lsb`); 0 for IDR.
    pub(crate) poc_lsb: i32,
    /// Resolved short-term RPS for the current picture (from SPS or inline).
    pub(crate) cur_rps: crate::rps::ShortTermRps,
    /// Long-term reference POCs for this picture. Each is (poc_or_lsb,
    /// used_by_curr, has_msb): when `has_msb` the value is a full POC, otherwise
    /// only the POC LSB is known and matching is by LSB.
    pub(crate) lt_refs: Vec<(i32, bool, bool, i32)>,
    /// num_ref_idx_l0/l1 active minus nothing (already the active counts).
    pub(crate) num_ref_idx_l0: usize,
    pub(crate) num_ref_idx_l1: usize,
    /// Reference list modification indices (empty = identity mapping).
    pub(crate) list_mod_l0: Vec<u32>,
    pub(crate) list_mod_l1: Vec<u32>,
    /// mvd_l1_zero_flag: L1 MVDs are inferred zero for bi-pred.
    pub(crate) mvd_l1_zero: bool,
    /// cabac_init_flag: swap P/B context init tables.
    pub(crate) cabac_init: bool,
    /// slice_temporal_mvp_enabled_flag.
    pub(crate) temporal_mvp: bool,
    /// collocated_from_l0_flag and collocated_ref_idx.
    pub(crate) collocated_from_l0: bool,
    pub(crate) collocated_ref_idx: usize,
    /// five_minus_max_num_merge_cand -> MaxNumMergeCand.
    pub(crate) max_num_merge_cand: usize,
    /// Effective use_integer_mv_flag. When the syntax element is absent this is
    /// inferred from motion_vector_resolution_control_idc.
    pub(crate) use_integer_mv: bool,
    /// Weighted-prediction table (luma/chroma weights+offsets), if present.
    pub(crate) pred_weights: Option<crate::inter::PredWeightTable>,
    /// slice_loop_filter_across_slices_enabled_flag (inherits the PPS default
    /// when absent). Controls whether the in-loop filters cross this slice's
    /// boundaries.
    pub(crate) slice_loop_filter_across_slices: bool,
    /// pic_output_flag: false suppresses this picture from output.
    pub(crate) pic_output_flag: bool,
    /// WPP/tiles entry-point sub-stream byte lengths, i.e.
    /// `entry_point_offset_minus1[i] + 1` for each `i`. For WPP these are the
    /// byte lengths of every CTB-row sub-stream except the last (whose length is
    /// implied by the end of the CABAC payload). Empty when the stream carries
    /// no entry points. Used to position an independent CABAC engine per row for
    /// the parallel wavefront decode.
    pub(crate) entry_points: Vec<u32>,
}

/// Read just the leading fields of a slice segment header to recover the
/// pic_parameter_set_id it activates, so the caller can select the matching
/// PPS/SPS before the full parse (§7.3.6.1). Returns None on a short read.
pub(crate) fn peek_slice_pps_id(rbsp: &[u8], nal_type: u8) -> Option<u32> {
    let mut r = crate::bitreader::BitReader::new(rbsp);
    r.read_bits(16).ok()?; // NAL header
    r.read_flag().ok()?; // first_slice_segment_in_pic_flag
    if (16..=23).contains(&nal_type) {
        r.read_flag().ok()?; // no_output_of_prior_pics_flag
    }
    r.read_ue().ok()
}

/// Parse a slice header from the RBSP (after 2-byte NAL header has been consumed
/// by the caller or is still in the byte slice — we consume it here).
pub(crate) fn parse_slice_header_full(
    rbsp: &[u8],
    sps: &Sps,
    pps: &Pps,
    nal_type: u8,
) -> Result<SliceHeader, DecodeError> {
    let mut r = crate::bitreader::BitReader::new(rbsp);
    let e = |s: &'static str| DecodeError::Bitstream(s.into());
    r.read_bits(16).map_err(|_| e("NAL header"))?; // consume 2-byte NAL header
    let first_slice = r.read_flag().map_err(|_| e("first_slice"))?;
    let is_irap = (16..=23).contains(&nal_type);
    let mut no_output_of_prior_pics = false;
    if is_irap {
        no_output_of_prior_pics = r.read_flag().map_err(|_| e("no_prior_pics"))?;
    }
    let _pps_id = r.read_ue().map_err(|_| e("pps_id"))?;

    // Number of CTBs in the picture, used to size slice_segment_address.
    let ctb = 1usize << sps.log2_ctb;
    let ctb_cols = (sps.width as usize).div_ceil(ctb);
    let ctb_rows = (sps.height as usize).div_ceil(ctb);
    let pic_size_in_ctbs = ctb_cols * ctb_rows;

    let mut dependent_slice_segment = false;
    let mut slice_segment_address = 0usize;
    if !first_slice {
        if pps.dependent_slice_segments_enabled {
            dependent_slice_segment = r.read_flag().map_err(|_| e("dep_slice_flag"))?;
        }
        // slice_segment_address is Ceil(Log2(PicSizeInCtbsY)) bits.
        let addr_bits = ceil_log2(pic_size_in_ctbs as u64);
        slice_segment_address = r.read_bits(addr_bits).map_err(|_| e("slice_addr"))? as usize;
    }

    // A dependent slice segment inherits all header state from the preceding
    // independent segment; its header carries only the (optional) extension and
    // the byte-alignment. The reconstruction fields returned here are filled by
    // the caller from the retained independent-segment header.
    if dependent_slice_segment {
        // Entry-point offsets are present for a dependent segment too whenever
        // tiles or WPP are enabled (§7.3.6.1); they precede the header extension
        // and byte alignment. Skipping them left CABAC substreams starting at
        // the wrong byte for dependent segments combined with tiles/WPP.
        let mut dep_entry_points: Vec<u32> = Vec::new();
        if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
            let n = r.read_ue().map_err(|_| e("num_entry_points"))?;
            if n > 0 {
                let len = r.read_ue().map_err(|_| e("offset_len"))? + 1;
                dep_entry_points.reserve(n as usize);
                for _ in 0..n {
                    let off = r.read_bits(len).map_err(|_| e("entry_point"))?;
                    dep_entry_points.push(off + 1);
                }
            }
        }
        if pps.slice_segment_header_extension_present {
            let l = r.read_ue().map_err(|_| e("ext_len"))?;
            for _ in 0..l {
                r.read_bits(8).map_err(|_| e("ext_byte"))?;
            }
        }
        r.read_bit().map_err(|_| e("alignment_bit"))?;
        while !(r.bit_pos()).is_multiple_of(8) {
            r.read_bit().map_err(|_| e("alignment_pad"))?;
        }
        return Ok(SliceHeader {
            slice_qp: clamp_qpy(pps.init_qp, sps.bit_depth_luma),
            sao_luma: false,
            sao_chroma: false,
            cabac_offset: r.bit_pos() / 8,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            cu_chroma_qp_offset_enabled: false,
            act_y_qp_offset: 0,
            act_cb_qp_offset: 0,
            act_cr_qp_offset: 0,
            deblocking_disabled: pps.deblocking_filter_disabled,
            beta_offset_div2: pps.beta_offset_div2,
            tc_offset_div2: pps.tc_offset_div2,
            slice_segment_address,
            first_slice_in_pic: false,
            no_output_of_prior_pics: false,
            dependent_slice_segment: true,
            entry_points: dep_entry_points,
            slice_type: crate::inter::SLICE_I,
            poc_lsb: 0,
            cur_rps: crate::rps::ShortTermRps::default(),
            lt_refs: Vec::new(),
            num_ref_idx_l0: 0,
            num_ref_idx_l1: 0,
            list_mod_l0: Vec::new(),
            list_mod_l1: Vec::new(),
            mvd_l1_zero: false,
            cabac_init: false,
            temporal_mvp: false,
            collocated_from_l0: true,
            collocated_ref_idx: 0,
            max_num_merge_cand: 5,
            use_integer_mv: false,
            pred_weights: None,
            slice_loop_filter_across_slices: pps.loop_filter_across_slices,
            pic_output_flag: true,
        });
    }

    for _ in 0..pps.num_extra_slice_header_bits {
        r.read_bit().map_err(|_| e("extra_bits"))?;
    }
    let slice_type = r.read_ue().map_err(|_| e("slice_type"))? as u8;
    // pic_output_flag: when 0 the picture is decoded but not output (§7.4.7.1).
    let mut pic_output_flag = true;
    if pps.output_flag_present {
        pic_output_flag = r.read_flag().map_err(|_| e("pic_output_flag"))?;
    }
    if sps.separate_color_plane {
        r.read_bits(2).map_err(|_| e("color_plane"))?;
    }
    let is_idr = crate::demux::nal::is_idr(nal_type);
    let is_irap = crate::demux::nal::is_irap(nal_type);

    // POC LSB + reference picture set (§7.3.6.1). IDR pictures have POC 0 and no RPS.
    let mut poc_lsb = 0i32;
    let mut cur_rps = crate::rps::ShortTermRps::default();
    let mut lt_refs: Vec<(i32, bool, bool, i32)> = Vec::new();
    if !is_idr {
        poc_lsb = r
            .read_bits(sps.log2_max_poc_lsb)
            .map_err(|_| e("poc_lsb"))? as i32;
        let short_term_sps_flag = r.read_flag().map_err(|_| e("short_term_rps_sps_flag"))?;
        if !short_term_sps_flag {
            // Inline RPS: index equals num sets in SPS.
            let n = sps.short_term_rps.len();
            cur_rps = crate::rps::parse_short_term_rps(&mut r, n, n, &sps.short_term_rps)?;
        } else {
            let num_sets = sps.short_term_rps.len();
            if num_sets > 1 {
                let bits = ceil_log2(num_sets as u64);
                let idx = r.read_bits(bits).map_err(|_| e("short_term_rps_idx"))? as usize;
                cur_rps = sps.short_term_rps.get(idx).cloned().unwrap_or_default();
            } else if num_sets == 1 {
                cur_rps = sps.short_term_rps[0].clone();
            }
        }
        // long_term reference pictures (§7.3.6.1). Collect each LT ref's POC
        // (or POC LSB when the MSB delta is not signaled) and used_by_curr flag.
        if long_term_ref_pics_present(sps) {
            let num_lt_sps = if !sps.lt_ref_poc_lsb.is_empty() {
                r.read_ue().map_err(|_| e("num_lt_sps"))? as usize
            } else {
                0
            };
            let num_lt_pics = r.read_ue().map_err(|_| e("num_lt_pics"))? as usize;
            let num_lt = num_lt_sps + num_lt_pics;
            let mut prev_delta_msb = 0i32;
            for i in 0..num_lt {
                let (poc_lsb_lt, used) = if i < num_lt_sps {
                    let idx = if sps.lt_ref_poc_lsb.len() > 1 {
                        let bits = ceil_log2(sps.lt_ref_poc_lsb.len() as u64);
                        r.read_bits(bits).map_err(|_| e("lt_idx_sps"))? as usize
                    } else {
                        0
                    };
                    (
                        *sps.lt_ref_poc_lsb.get(idx).unwrap_or(&0) as i32,
                        *sps.lt_used_by_curr.get(idx).unwrap_or(&false),
                    )
                } else {
                    let lsb = r
                        .read_bits(sps.log2_max_poc_lsb)
                        .map_err(|_| e("poc_lsb_lt"))? as i32;
                    let used = r.read_flag().map_err(|_| e("used_by_curr_lt"))?;
                    (lsb, used)
                };
                let delta_msb_present = r.read_flag().map_err(|_| e("delta_msb_present"))?;
                if delta_msb_present {
                    let delta_msb = r.read_ue().map_err(|_| e("delta_poc_msb_cycle_lt"))? as i32;
                    // delta_poc_msb_cycle_lt is delta-coded for entries past the
                    // first in each group (§7.4.8).
                    let cycle = if i == 0 || i == num_lt_sps {
                        delta_msb
                    } else {
                        delta_msb + prev_delta_msb
                    };
                    prev_delta_msb = cycle;
                    // The full long-term POC (§8.3.2) needs the current
                    // picture's full POC, which is not known at parse time; only
                    // the LSB is. Carry poc_lsb_lt and the delta MSB cycle so the
                    // DPB can resolve it once the current POC is derived.
                    lt_refs.push((poc_lsb_lt, used, true, cycle));
                } else {
                    // No MSB: only the LSB is known; match references by LSB.
                    lt_refs.push((poc_lsb_lt, used, false, 0));
                }
            }
        }
    }

    // slice_temporal_mvp_enabled_flag.
    let mut temporal_mvp = false;
    if sps.temporal_mvp_enabled && !is_idr {
        temporal_mvp = r.read_flag().map_err(|_| e("slice_temporal_mvp"))?;
    }

    let mut sao_luma = false;
    let mut sao_chroma = false;
    if sps.sao_enabled {
        sao_luma = r.read_flag().map_err(|_| e("sao_luma"))?;
        if !sps.chroma.is_monochrome() {
            sao_chroma = r.read_flag().map_err(|_| e("sao_chroma"))?;
        }
    }

    // Reference list configuration for P/B slices (§7.3.6.1).
    let mut num_ref_idx_l0 = pps.num_ref_idx_l0_default;
    let mut num_ref_idx_l1 = pps.num_ref_idx_l1_default;
    let mut list_mod_l0 = Vec::new();
    let mut list_mod_l1 = Vec::new();
    let mut mvd_l1_zero = false;
    let mut cabac_init = false;
    let mut collocated_from_l0 = true;
    let mut collocated_ref_idx = 0usize;
    let mut max_num_merge_cand = 5usize;
    // When not explicitly present, use_integer_mv_flag is inferred equal to
    // motion_vector_resolution_control_idc (valid inferred values are 0 or 1).
    let mut use_integer_mv = sps.motion_vector_resolution_control_idc == 1;
    let mut pred_weights = None;
    let is_inter = slice_type == crate::inter::SLICE_P || slice_type == crate::inter::SLICE_B;
    let is_b = slice_type == crate::inter::SLICE_B;
    if is_inter {
        let num_ref_override = r.read_flag().map_err(|_| e("num_ref_idx_override"))?;
        if num_ref_override {
            num_ref_idx_l0 = r.read_ue().map_err(|_| e("num_ref_l0"))? as usize + 1;
            if is_b {
                num_ref_idx_l1 = r.read_ue().map_err(|_| e("num_ref_l1"))? as usize + 1;
            }
        }
        if !is_b {
            num_ref_idx_l1 = 0;
        }
        // NumPicTotalCurr (§7.4.7.2): the number of reference pictures marked
        // used_by_curr_pic — the short-term S0/S1 entries whose used flag is set
        // plus the long-term entries used by the current picture. This (not the
        // total delta-POC count) sizes the list_entry_lX fixed-length codes.
        let num_pics_total = cur_rps.used_s0.iter().filter(|&&u| u).count()
            + cur_rps.used_s1.iter().filter(|&&u| u).count()
            + lt_refs.iter().filter(|&&(_, used, _, _)| used).count()
            + usize::from(pps.curr_pic_ref_enabled);
        if pps.lists_modification_present && num_pics_total > 1 {
            let bits = ceil_log2(num_pics_total as u64);
            if r.read_flag().map_err(|_| e("ref_pic_list_mod_l0"))? {
                for _ in 0..num_ref_idx_l0 {
                    list_mod_l0.push(r.read_bits(bits).map_err(|_| e("list_entry_l0"))?);
                }
            }
            if is_b && r.read_flag().map_err(|_| e("ref_pic_list_mod_l1"))? {
                for _ in 0..num_ref_idx_l1 {
                    list_mod_l1.push(r.read_bits(bits).map_err(|_| e("list_entry_l1"))?);
                }
            }
        }
        if is_b {
            mvd_l1_zero = r.read_flag().map_err(|_| e("mvd_l1_zero"))?;
        }
        if pps.cabac_init_present {
            cabac_init = r.read_flag().map_err(|_| e("cabac_init_flag"))?;
        }
        if temporal_mvp {
            if is_b {
                collocated_from_l0 = r.read_flag().map_err(|_| e("collocated_from_l0"))?;
            }
            let active = if collocated_from_l0 {
                num_ref_idx_l0
            } else {
                num_ref_idx_l1
            };
            if active > 1 {
                collocated_ref_idx = r.read_ue().map_err(|_| e("collocated_ref_idx"))? as usize;
            }
        }
        let weighted = (slice_type == crate::inter::SLICE_P && pps.weighted_pred)
            || (is_b && pps.weighted_bipred);
        if weighted {
            // SCC (§7.3.6.3): weight flags are skipped for list entries whose
            // reference is the current picture. Reconstruct which active slots
            // hold it: the current picture is the LAST of the NumPicTotalCurr
            // temp-list entries (§8.3.4), lists fill cyclically, explicit
            // list_entry_lX overrides, and with implicit ordering and more temp
            // entries than active ones it lands in the final active slot (8-9).
            let curr_mask = |num_active: usize, mods: &[u32], is_l0: bool| -> Vec<bool> {
                let mut m = vec![false; num_active];
                if pps.curr_pic_ref_enabled && num_pics_total > 0 {
                    let curr_idx = num_pics_total - 1;
                    for (i, dst) in m.iter_mut().enumerate() {
                        let idx = mods
                            .get(i)
                            .map(|&v| v as usize)
                            .unwrap_or(i % num_pics_total);
                        *dst = idx == curr_idx;
                    }
                    // Equation 8-9 (current picture forced into the final
                    // active slot) applies to reference list 0 only.
                    if is_l0 && mods.is_empty() && num_active != 0 && num_pics_total > num_active {
                        m[num_active - 1] = true;
                    }
                }
                m
            };
            let mask0 = curr_mask(num_ref_idx_l0, &list_mod_l0, true);
            let mask1 = if is_b {
                curr_mask(num_ref_idx_l1, &list_mod_l1, false)
            } else {
                Vec::new()
            };
            pred_weights = Some(crate::inter::PredWeightTable::parse(
                &mut r,
                [num_ref_idx_l0, num_ref_idx_l1],
                is_b,
                !sps.chroma.is_monochrome(),
                sps.bit_depth_luma,
                sps.bit_depth_chroma,
                sps.high_precision_offsets_enabled,
                [&mask0, &mask1],
            )?);
        }
        let five_minus = r.read_ue().map_err(|_| e("five_minus_max_merge"))? as usize;
        max_num_merge_cand = 5usize.saturating_sub(five_minus);
        if sps.motion_vector_resolution_control_idc == 2 {
            use_integer_mv = r.read_flag().map_err(|_| e("use_integer_mv_flag"))?;
        }
    }
    let _ = is_irap;
    let slice_qp_delta = r.read_se().map_err(|_| e("qp_delta"))?;
    let slice_qp = clamp_qpy(
        pps.init_qp.saturating_add(slice_qp_delta),
        sps.bit_depth_luma,
    );
    // slice_cb_qp_offset / slice_cr_qp_offset (§7.3.6.1): added to the PPS-level
    // offsets when deriving chroma QP. Previously parsed and dropped.
    let mut cb_qp_offset = 0;
    let mut cr_qp_offset = 0;
    if pps.slice_chroma_qp_offsets_present {
        cb_qp_offset = r.read_se().map_err(|_| e("cb_qp_off"))?;
        cr_qp_offset = r.read_se().map_err(|_| e("cr_qp_off"))?;
    }
    // slice_act_y/cb/cr_qp_offset (§7.3.6.1), present when the PPS SCC extension
    // signals slice-level ACT QP overrides.
    let mut act_y_qp_offset = 0;
    let mut act_cb_qp_offset = 0;
    let mut act_cr_qp_offset = 0;
    if pps.pps_slice_act_qp_offsets_present {
        act_y_qp_offset = r.read_se().map_err(|_| e("slice_act_y"))?;
        act_cb_qp_offset = r.read_se().map_err(|_| e("slice_act_cb"))?;
        act_cr_qp_offset = r.read_se().map_err(|_| e("slice_act_cr"))?;
    }
    // The PPS range extension only signals that the per-slice gate is present.
    // Omitting this one header bit shifts byte_alignment and the entire CABAC
    // payload for every stream using CU chroma-QP offsets.
    let cu_chroma_qp_offset_enabled = if pps.chroma_qp_offset_list_enabled {
        r.read_flag()
            .map_err(|_| e("cu_chroma_qp_offset_enabled"))?
    } else {
        false
    };
    // Deblocking: default to the PPS state, overridden per-slice if signaled.
    let mut deblocking_disabled = pps.deblocking_filter_disabled;
    let mut beta_offset_div2 = pps.beta_offset_div2;
    let mut tc_offset_div2 = pps.tc_offset_div2;
    let mut deblock_override = false;
    if pps.deblocking_filter_override_enabled {
        deblock_override = r.read_flag().map_err(|_| e("deblock_override"))?;
    }
    if deblock_override {
        deblocking_disabled = r.read_flag().map_err(|_| e("deblock_disabled"))?;
        if !deblocking_disabled {
            beta_offset_div2 = r.read_se().map_err(|_| e("beta_off"))?;
            tc_offset_div2 = r.read_se().map_err(|_| e("tc_off"))?;
        }
    }
    // slice_loop_filter_across_slices_enabled_flag: per-slice override of the
    // PPS default; when absent it inherits the PPS value (§7.4.7.1).
    let mut slice_loop_filter_across_slices = pps.loop_filter_across_slices;
    if pps.loop_filter_across_slices && (sao_luma || sao_chroma || !deblocking_disabled) {
        slice_loop_filter_across_slices = r
            .read_flag()
            .map_err(|_| e("loop_filter_across_slices_flag"))?;
    }
    let mut entry_points: Vec<u32> = Vec::new();
    if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
        let n = r.read_ue().map_err(|_| e("num_entry_points"))?;
        if n > 0 {
            let len = r.read_ue().map_err(|_| e("offset_len"))? + 1;
            entry_points.reserve(n as usize);
            for _ in 0..n {
                // entry_point_offset_minus1[i] → sub-stream byte length.
                let off = r.read_bits(len).map_err(|_| e("entry_point"))?;
                entry_points.push(off + 1);
            }
        }
    }
    if pps.slice_segment_header_extension_present {
        let l = r.read_ue().map_err(|_| e("ext_len"))?;
        for _ in 0..l {
            r.read_bits(8).map_err(|_| e("ext_byte"))?;
        }
    }
    r.read_bit().map_err(|_| e("alignment_bit"))?;
    while !(r.bit_pos()).is_multiple_of(8) {
        r.read_bit().map_err(|_| e("alignment_pad"))?;
    }
    Ok(SliceHeader {
        slice_qp,
        sao_luma,
        sao_chroma,
        cabac_offset: r.bit_pos() / 8,
        cb_qp_offset,
        cr_qp_offset,
        cu_chroma_qp_offset_enabled,
        act_y_qp_offset,
        act_cb_qp_offset,
        act_cr_qp_offset,
        deblocking_disabled,
        beta_offset_div2,
        tc_offset_div2,
        slice_segment_address,
        first_slice_in_pic: first_slice,
        no_output_of_prior_pics,
        dependent_slice_segment: false,
        entry_points,
        slice_type,
        poc_lsb,
        cur_rps,
        lt_refs,
        num_ref_idx_l0,
        num_ref_idx_l1,
        list_mod_l0,
        list_mod_l1,
        mvd_l1_zero,
        cabac_init,
        temporal_mvp,
        collocated_from_l0,
        collocated_ref_idx,
        max_num_merge_cand,
        use_integer_mv,
        pred_weights,
        slice_loop_filter_across_slices,
        pic_output_flag,
    })
}

/// Whether the SPS signals long-term reference pictures (a non-empty SPS LT set
/// or the presence flag). Used to decide if the slice header carries LT syntax.
fn long_term_ref_pics_present(sps: &Sps) -> bool {
    sps.long_term_ref_pics_present
}

/// Ceil(log2(n)) — the number of bits needed to represent values 0..n-1.
/// Returns 0 for n <= 1 (a single-CTB picture needs no address bits).
fn ceil_log2(n: u64) -> u32 {
    if n <= 1 {
        0
    } else {
        64 - (n - 1).leading_zeros()
    }
}

#[cfg(test)]
mod tests {
    use super::InterPartMode;
    use super::Plane;
    use super::{
        ceil_log2, clamp_qpy, combine_mvp_mvd, derive_qpy_from_delta, fill_slice_owner_rect,
        gather_chroma_primary_edge, gather_intra_refs, inter_motion_differs,
        load_plane_block_clipped, peek_slice_pps_id, promote_first_slice_owners, qp_prime, qpc,
        qpy_min, sao_offset_abs_max, sao_offset_scale_is_valid, scale_sao_offsets,
        scaling_matrix_from_lists,
    };
    use crate::config::ScalingList;
    use crate::inter::{MotionInfo, Mv, PredFlags};

    #[test]
    fn first_inter_slice_allocates_maps_once() {
        use crate::inter::{SLICE_B, SLICE_I, SLICE_P};
        // Minimal 32x16 4:2:0 SPS and I slice. Only the slice type changes
        // for this test of picture allocation and subsequent slice entry.
        let sps = crate::config::parse_sps(&[
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xa0, 0x42, 0x11, 0x77, 0xab, 0xc2, 0x08,
        ])
        .unwrap();
        let pps = crate::config::Pps::test_default();
        let mut hdr =
            super::parse_slice_header_full(&[0x26, 1, 0xaf, 0x80], &sps, &pps, 19).unwrap();
        assert_eq!(hdr.slice_type, SLICE_I);
        let new = |hdr: &super::SliceHeader| {
            super::FullDecoder::new(&[0; 4], sps.clone(), pps.clone(), hdr).unwrap()
        };
        let lengths = |d: &super::FullDecoder<'_>| {
            [
                d.nz_coeff.len(),
                d.tu_edge_v.len(),
                d.tu_edge_h.len(),
                d.pu_edge_v.len(),
                d.pu_edge_h.len(),
                d.cu_skip_map.len(),
            ]
        };
        // The DPB can request motion even for an all-intra picture.
        let mut intra = new(&hdr);
        assert_eq!(intra.motion.len(), 0);
        assert_eq!(intra.take_motion().unwrap().0.len(), 32);
        assert_eq!(lengths(&intra), [0; 6]);

        let mut d = new(&hdr);
        assert_eq!(lengths(&d), [0; 6]);
        hdr.slice_type = SLICE_P;
        d.enter_independent_slice(&hdr).unwrap();
        assert_eq!(lengths(&d), [32; 6]);
        assert_eq!(d.motion.len(), 32);
        assert!(d.motion.whole().iter().all(|mi| mi.is_intra));
        d.nz_coeff[0] = true;
        d.cu_skip_map[1] = true;
        for kind in [SLICE_I, SLICE_B] {
            hdr.slice_type = kind;
            d.enter_independent_slice(&hdr).unwrap();
            assert!(d.nz_coeff[0] && d.cu_skip_map[1]);
        }
        assert_eq!(lengths(&new(&hdr)), [32; 6]);
    }

    #[test]
    fn rext_rdpcm_preserves_rotation_order_and_block_bounds() {
        let input: [i16; 17] = std::array::from_fn(|i| i as i16 + 1);
        let mut horizontal = input;
        super::apply_rext_residual_ops(&mut horizontal, 4, false, Some(0));
        assert_eq!(
            horizontal,
            [
                1, 3, 6, 10, 5, 11, 18, 26, 9, 19, 30, 42, 13, 27, 42, 58, 17
            ],
        );

        let mut vertical = input.map(i32::from);
        super::apply_rext_residual_ops(&mut vertical, 4, true, Some(1));
        assert_eq!(
            vertical,
            [
                16, 15, 14, 13, 28, 26, 24, 22, 36, 33, 30, 27, 40, 36, 32, 28, 17
            ],
        );
    }

    #[test]
    fn interior_references_match_cell_by_cell_gather_in_z_order() {
        for shift in [1u32, 2] {
            // Cover full CTBs and a partial final CTB on both axes, for
            // luma (4 samples per grid cell) and 4:2:0 chroma (2 samples).
            let cell = 1usize << shift;
            let ctb = 16 * cell;
            let (w, h) = (2 * ctb + 13, 2 * ctb + 7);
            let stride = w.div_ceil(cell);
            let index = |x: usize, y: usize| (y >> shift) * stride + (x >> shift);
            let mut ranks = vec![];
            for y in (0..h).step_by(cell) {
                for x in (0..w).step_by(cell) {
                    let rs = (y / ctb) * w.div_ceil(ctb) + x / ctb;
                    let (lx, ly) = (x / cell * 4, y / cell * 4);
                    ranks.push(crate::ibc::min_tb_addr_zs(lx, ly, 6, 2, rs).unwrap());
                }
            }
            let plane = Plane::owned((0..w * h).map(|i| (i * 721) as u16).collect());
            let mut decoded = vec![false; ranks.len()];
            for n in [4usize, 8, 16, 32] {
                let mut above = vec![0; 2 * n + 1];
                let mut left = above.clone();
                let mut full_above = above.clone();
                let mut full_left = above.clone();
                for y in (0..h).step_by(n) {
                    for x in (0..w).step_by(n) {
                        let rank = ranks[index(x, y)];
                        for (done, &other) in decoded.iter_mut().zip(&ranks) {
                            *done = other < rank;
                        }
                        let gathered = super::gather_interior_refs(
                            plane.whole(),
                            (w, h),
                            (x, y),
                            n,
                            shift,
                            stride,
                            &decoded,
                            &mut above,
                            &mut left,
                        );
                        assert_eq!(gathered, x > 0 && y > 0 && x + n <= w && y + n <= h);
                        if !gathered {
                            continue;
                        }
                        gather_intra_refs(
                            &plane,
                            (w, h),
                            (x, y),
                            (cell, cell),
                            &mut full_above,
                            &mut full_left,
                            128,
                            |i, j| decoded[index(i, j)],
                        );
                        assert_eq!(above, full_above, "above at ({x}, {y}), n={n}");
                        assert_eq!(left, full_left, "left at ({x}, {y}), n={n}");
                    }
                }
            }
        }
    }

    #[test]
    fn interior_references_require_alignment_and_primary_neighbors() {
        let gather = |origin, map: &[bool]| {
            super::gather_interior_refs(
                &[0; 16 * 16],
                (16, 16),
                origin,
                8,
                2,
                4,
                map,
                &mut [0; 17],
                &mut [0; 17],
            )
        };
        assert!(!gather((4, 8), &[true; 16]));
        assert!(!gather((8, 4), &[true; 16]));
        // The corner, first cell above, and first cell to the left.
        for missing in [5, 6, 9] {
            let mut map = [true; 16];
            map[missing] = false;
            assert!(!gather((8, 8), &map));
        }
    }

    #[test]
    fn primary_chroma_edge_matches_full_reference_prediction() {
        use crate::intra::{INTRA_PRED_ANGLE, predict_into_scalar, resolve_predict};

        for (shift_x, shift_y) in [(1u32, 1u32), (1, 2), (2, 2)] {
            for n in [2usize, 4, 8, 16, 32] {
                for mode in (2..=10).chain(26..=34) {
                    let vertical = mode >= 26;
                    let angle = INTRA_PRED_ANGLE[usize::from(mode) - 2] as usize;
                    let count = n + (n * angle).div_ceil(32);
                    let (x0, y0) = (3, 3);
                    // The required primary span just fits, even when extending
                    // the edge to its full 2n samples would leave the picture.
                    let (w, h) = (x0 + count, y0 + count);
                    let grid_w = w.div_ceil(1 << shift_x);
                    let mut decoded = Plane::owned(vec![true; grid_w * h.div_ceil(1 << shift_y)]);

                    for bit_depth in [8, 10, 16] {
                        let max = (1u32 << bit_depth) - 1;
                        let plane = Plane::owned(
                            (0..w * h)
                                .map(|i| (i as u32 * 38317 & max) as u16)
                                .collect(),
                        );
                        let mut full_above = vec![0; 2 * n + 1];
                        let mut full_left = vec![0; 2 * n + 1];
                        gather_intra_refs(
                            &plane,
                            (w, h),
                            (x0, y0),
                            (1 << shift_x, 1 << shift_y),
                            &mut full_above,
                            &mut full_left,
                            1 << (bit_depth - 1),
                            |_, _| true,
                        );

                        // Poison the ignored prefix, tail and opposite edge.
                        let mut above = vec![u16::MAX; 2 * n + 1];
                        let mut left = vec![u16::MAX; 2 * n + 1];
                        let refs = if vertical { &mut above } else { &mut left };
                        assert!(gather_chroma_primary_edge(
                            &plane,
                            (w, h),
                            (x0, y0),
                            (shift_x, shift_y),
                            grid_w,
                            &decoded,
                            vertical,
                            &mut refs[1..=count],
                        ));

                        let mut expected = vec![0; n * n];
                        let mut actual = vec![0; n * n];
                        let mut angular = vec![0; 3 * n + 1];
                        for predict in [resolve_predict(), predict_into_scalar] {
                            predict(
                                mode,
                                &full_above,
                                &full_left,
                                n,
                                false,
                                bit_depth,
                                &mut expected,
                                &mut angular,
                            );
                            predict(
                                mode,
                                &above,
                                &left,
                                n,
                                false,
                                bit_depth,
                                &mut actual,
                                &mut angular,
                            );
                            assert_eq!(
                                actual, expected,
                                "mode {mode}, size {n}, depth {bit_depth}"
                            );
                        }
                    }

                    let (ref_x, ref_y) = if vertical { (x0, y0 - 1) } else { (x0 - 1, y0) };
                    decoded[(ref_y >> shift_y) * grid_w + (ref_x >> shift_x)] = false;
                    assert!(!gather_chroma_primary_edge(
                        &Plane::owned(vec![0; w * h]),
                        (w, h),
                        (x0, y0),
                        (shift_x, shift_y),
                        grid_w,
                        &decoded,
                        vertical,
                        &mut vec![0; count],
                    ));
                }
            }
        }
    }

    #[test]
    fn gather_intra_refs_checks_each_above_group_once() {
        let plane = Plane::owned((0..37).collect());
        let mut above = [0; 41];
        let mut left = [0; 41];
        let visited = std::cell::RefCell::new(Vec::new());
        gather_intra_refs(
            &plane,
            (37, 1),
            (4, 1),
            (4, 4),
            &mut above,
            &mut left,
            128,
            |x, y| {
                visited.borrow_mut().push((x, y));
                matches!(x / 4, 3 | 4 | 7..=9)
            },
        );

        assert_eq!(
            visited.into_inner(),
            [
                (3, 0),
                (4, 0),
                (8, 0),
                (12, 0),
                (16, 0),
                (20, 0),
                (24, 0),
                (28, 0),
                (32, 0),
                (36, 0)
            ],
        );
        assert_eq!(left, [12; 41]);
        assert_eq!(above[..9], [12; 9]);
        assert_eq!(above[9..17], [12, 13, 14, 15, 16, 17, 18, 19]);
        assert_eq!(above[17..25], [19; 8]);
        assert_eq!(above[25..34], [28, 29, 30, 31, 32, 33, 34, 35, 36]);
        assert_eq!(above[34..], [36; 7]);
    }

    #[test]
    fn gather_intra_refs_fills_gaps_in_scan_order() {
        let plane = Plane::owned((0..48).collect());
        let mut above = [u16::MAX; 9];
        let mut left = [u16::MAX; 9];

        // The left edge stops at the last coded row and the corner is missing.
        gather_intra_refs(
            &plane,
            (8, 6),
            (4, 4),
            (4, 4),
            &mut above,
            &mut left,
            128,
            |x, y| x >= 4 || y >= 4,
        );
        assert_eq!(above, [35, 28, 29, 30, 31, 31, 31, 31, 31]);
        assert_eq!(left, [35, 35, 43, 43, 43, 43, 43, 43, 43]);

        // A zero-valued first sample substitutes the whole unavailable left edge.
        gather_intra_refs(
            &plane,
            (8, 6),
            (0, 1),
            (4, 4),
            &mut above,
            &mut left,
            128,
            |_, _| true,
        );
        assert_eq!(above, [0, 0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(left, [0; 9]);

        gather_intra_refs(
            &plane,
            (8, 6),
            (4, 4),
            (4, 4),
            &mut above,
            &mut left,
            128,
            |_, _| false,
        );
        assert_eq!(above, [128; 9]);
        assert_eq!(left, [128; 9]);
    }

    /// Reference sample gathering equals the per-sample substitution process
    /// of §8.4.4.2.2 for random and for realistic availability patterns,
    /// aligned and unaligned origins, and blocks hanging over the picture edge.
    #[test]
    fn gather_intra_refs_matches_per_sample_substitution() {
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..20_000 {
            let n = 4usize << (next() % 4);
            let (cell_w, cell_h) = [(4, 4), (2, 2), (2, 4), (1, 1)][(next() % 4) as usize];
            let width = 8 + (next() % 90) as usize;
            let height = 8 + (next() % 90) as usize;
            let aligned = next() % 4 != 0;
            let mut origin = |limit: usize, cell: usize| {
                let v = (next() % limit as u64) as usize;
                if aligned { v / cell * cell } else { v }
            };
            let (x0, y0) = (origin(width, cell_w), origin(height, cell_h));
            let plane = Plane::owned((0..width * height).map(|_| next() as u16).collect());
            let grid_w = width.div_ceil(cell_w);
            let cells = grid_w * height.div_ceil(cell_h);
            let pattern = next() % 5;
            let cut = (next() % (cells as u64 + 1)) as usize;
            let coded: Vec<bool> = (0..cells)
                .map(|cell| match pattern {
                    0 => next() % 2 == 0,
                    1 => next() % 8 != 0,
                    2 => true,
                    3 => false,
                    // Everything before some cell in raster order.
                    _ => cell < cut,
                })
                .collect();
            let available = |x: usize, y: usize| coded[(y / cell_h) * grid_w + x / cell_w];

            // One sample at a time, in substitution order: up the left edge,
            // the corner, then along the top.
            let sample = |x: Option<usize>, y: Option<usize>| -> Option<u16> {
                let (x, y) = (x?, y?);
                (x < width && y < height && available(x, y)).then(|| plane[y * width + x])
            };
            let mut scan: Vec<Option<u16>> = (0..2 * n)
                .rev()
                .map(|i| sample(x0.checked_sub(1), Some(y0 + i)))
                .collect();
            scan.push(sample(x0.checked_sub(1), y0.checked_sub(1)));
            scan.extend((0..2 * n).map(|i| sample(Some(x0 + i), y0.checked_sub(1))));
            let neutral = 512;
            let mut carry = scan.iter().flatten().next().copied().unwrap_or(neutral);
            let filled: Vec<u16> = scan
                .iter()
                .map(|s| {
                    carry = s.unwrap_or(carry);
                    carry
                })
                .collect();
            let corner = filled[2 * n];
            let mut expected_left = vec![corner];
            expected_left.extend(filled[..2 * n].iter().rev());
            let mut expected_above = vec![corner];
            expected_above.extend(&filled[2 * n + 1..]);

            let mut above = vec![0xaaaa; 2 * n + 1];
            let mut left = vec![0xaaaa; 2 * n + 1];
            gather_intra_refs(
                &plane,
                (width, height),
                (x0, y0),
                (cell_w, cell_h),
                &mut above,
                &mut left,
                neutral,
                available,
            );
            let case = format!(
                "round {round}: n {n} at ({x0},{y0}) in {width}x{height}, cell {cell_w}x{cell_h}, pattern {pattern}"
            );
            assert_eq!(left, expected_left, "left, {case}");
            assert_eq!(above, expected_above, "above, {case}");
        }
    }

    // Build a slice-header prefix: 2-byte NAL header, first_slice flag,
    // [no_output_of_prior_pics if IRAP], then pps_id as ue(v). Values are packed
    // MSB-first to mirror the bitstream.
    fn slice_prefix(is_irap: bool, first_slice: bool, pps_id_ue_bits: &[u8]) -> Vec<u8> {
        let mut bits: Vec<u8> = Vec::new();
        for _ in 0..16 {
            bits.push(0);
        } // NAL header (value irrelevant to peek)
        bits.push(first_slice as u8);
        if is_irap {
            bits.push(0);
        } // no_output_of_prior_pics_flag
        bits.extend_from_slice(pps_id_ue_bits);
        // pack to bytes
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, b) in bits.iter().enumerate() {
            if *b != 0 {
                out[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        out
    }

    #[test]
    fn peek_pps_id_zero() {
        // ue(0) = '1'
        let buf = slice_prefix(false, true, &[1]);
        assert_eq!(peek_slice_pps_id(&buf, 1), Some(0));
    }

    #[test]
    fn peek_pps_id_nonzero_and_irap_offset() {
        // ue(1) = '0 1 0'; with an IRAP the extra no_output flag must be skipped.
        let buf = slice_prefix(true, true, &[0, 1, 0]);
        assert_eq!(peek_slice_pps_id(&buf, 19), Some(1)); // 19 = IDR_W_RADL
        // ue(2) = '0 1 1'
        let buf2 = slice_prefix(false, false, &[0, 1, 1]);
        assert_eq!(peek_slice_pps_id(&buf2, 1), Some(2));
    }

    #[test]
    fn ceil_log2_matches_slice_address_widths() {
        // Bits needed to hold values 0..n-1 (== slice_segment_address width).
        assert_eq!(ceil_log2(0), 0);
        assert_eq!(ceil_log2(1), 0); // single CTB: no address bits
        assert_eq!(ceil_log2(2), 1); // 0..1
        assert_eq!(ceil_log2(3), 2); // 0..2 needs 2 bits
        assert_eq!(ceil_log2(4), 2);
        assert_eq!(ceil_log2(5), 3);
        assert_eq!(ceil_log2(8), 3);
        assert_eq!(ceil_log2(9), 4);
        assert_eq!(ceil_log2(1023), 10);
        assert_eq!(ceil_log2(1024), 10);
        assert_eq!(ceil_log2(1025), 11);
    }

    #[test]
    fn scaling_list_selection_uses_prediction_mode_and_ts_size() {
        let lists = ScalingList::test_constant_lists([10, 20, 30, 40, 50, 60]);

        let intra_cb = scaling_matrix_from_lists(None, Some(&lists), 1, 8, false, false).unwrap();
        let inter_cb = scaling_matrix_from_lists(None, Some(&lists), 1, 8, true, false).unwrap();
        assert_eq!(intra_cb.coeff(0), 20);
        assert_eq!(inter_cb.coeff(0), 50);
        assert_eq!(intra_cb.max_coeff(), 20);
        assert_eq!(inter_cb.max_coeff(), 50);

        assert!(scaling_matrix_from_lists(None, Some(&lists), 0, 4, false, true).is_some());
        assert!(scaling_matrix_from_lists(None, Some(&lists), 0, 8, false, true).is_none());
        assert!(scaling_matrix_from_lists(None, Some(&lists), 0, 32, true, true).is_none());
    }

    #[test]
    fn sao_rext_offset_scaling_uses_component_bit_depth() {
        assert_eq!(sao_offset_abs_max(8), 7);
        assert_eq!(sao_offset_abs_max(10), 31);
        assert_eq!(sao_offset_abs_max(12), 31);

        let mut offsets = [31, -31, 1, -1];
        scale_sao_offsets(&mut offsets, 2);
        assert_eq!(offsets, [124, -124, 4, -4]);
    }

    #[test]
    fn sao_rext_offset_scale_range_tracks_each_component() {
        assert!(sao_offset_scale_is_valid(8, 0));
        assert!(!sao_offset_scale_is_valid(8, 1));
        assert!(sao_offset_scale_is_valid(10, 0));
        assert!(!sao_offset_scale_is_valid(10, 1));
        assert!(sao_offset_scale_is_valid(12, 2));
        assert!(!sao_offset_scale_is_valid(12, 3));
    }

    #[test]
    fn qp_prime_preserves_negative_high_bit_depth_qp() {
        assert_eq!(qp_prime(-12, 10), 0);
        assert_eq!(qp_prime(-24, 12), 0);
        assert_eq!(qp_prime(0, 10), 12);
        assert_eq!(qp_prime(51, 12), 75);
    }

    #[test]
    fn chroma_qpc_preserves_negative_high_bit_depth_qp() {
        assert_eq!(qpc(-12, 1, 10), -12);
        assert_eq!(qpc(-24, 1, 12), -24);
        assert_eq!(qp_prime(qpc(-12, 1, 10), 10), 0);
        assert_eq!(qp_prime(qpc(-24, 3, 12), 12), 0);
    }

    #[test]
    fn luma_qpy_clamp_uses_bit_depth_offset() {
        assert_eq!(clamp_qpy(-1, 8), 0);
        assert_eq!(clamp_qpy(-12, 10), -12);
        assert_eq!(clamp_qpy(-13, 10), -12);
        assert_eq!(clamp_qpy(-24, 12), -24);
        assert_eq!(clamp_qpy(90, 12), 51);
    }

    #[test]
    fn luma_qpy_delta_derivation_is_overflow_hardened() {
        assert_eq!(derive_qpy_from_delta(51, 0, 8), 51);
        assert!((qpy_min(12)..=51).contains(&derive_qpy_from_delta(i32::MAX, i32::MAX, 12)));
        assert!((qpy_min(12)..=51).contains(&derive_qpy_from_delta(i32::MIN, i32::MIN, 12)));
    }

    #[test]
    fn plane_prediction_load_copies_rows_and_zero_pads_edges() {
        let plane = Plane::owned((0..20).collect());

        let mut full = [u16::MAX; 9];
        load_plane_block_clipped(&plane, 5, 5, 4, 1, 1, 3, &mut full);
        assert_eq!(full, [6, 7, 8, 11, 12, 13, 16, 17, 18]);

        let mut clipped = [u16::MAX; 16];
        load_plane_block_clipped(&plane, 5, 5, 4, 3, 2, 4, &mut clipped);
        assert_eq!(
            clipped,
            [13, 14, 0, 0, 18, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn second_slice_ctb_is_owned_before_cu_completion() {
        // 8x4 metadata cells represent a 32x16 picture. Pretend the left half
        // already belongs to slice 1, then pre-tag the right CTB for slice 2.
        // Intra PU mode derivation inside that CTB must see owner 2 even though
        // no CU has been marked decoded yet.
        let mut owners = Plane::owned(vec![1u16; 8 * 4]);
        fill_slice_owner_rect(&mut owners, 8, 4, 16, 0, 16, 16, 2);

        for row in owners.whole().chunks_exact(8) {
            assert_eq!(&row[..4], &[1, 1, 1, 1]);
            assert_eq!(&row[4..], &[2, 2, 2, 2]);
        }
    }

    #[test]
    fn second_slice_promotes_only_decoded_first_slice_cells() {
        let decoded = [true, false, true, true];
        let mut owners = [0, 0, 0, 7];
        promote_first_slice_owners(&decoded, &mut owners);
        assert_eq!(owners, [1, 0, 1, 7]);
    }

    #[test]
    fn ibc_partition_spans_follow_npbsw_npbsh() {
        assert_eq!(InterPartMode::P2Nx2N.ibc_spans(16), (16, 16));
        assert_eq!(InterPartMode::P2NxN.ibc_spans(16), (16, 8));
        assert_eq!(InterPartMode::PNx2N.ibc_spans(16), (8, 16));
        assert_eq!(InterPartMode::PNxN.ibc_spans(16), (8, 8));
        // AMP dimensions are not their nPbSw/nPbSh values: every 16x4/16x12
        // and 4x16/12x16 partition still uses an 8x8 span in equation 8-106.
        assert_eq!(InterPartMode::P2NxnU.ibc_spans(16), (8, 8));
        assert_eq!(InterPartMode::P2NxnD.ibc_spans(16), (8, 8));
        assert_eq!(InterPartMode::PnLx2N.ibc_spans(16), (8, 8));
        assert_eq!(InterPartMode::PnRx2N.ibc_spans(16), (8, 8));
    }

    #[test]
    fn current_picture_mvd_is_in_integer_sample_units() {
        // Quarter-sample path keeps the full predictor precision.
        assert_eq!(combine_mvp_mvd(5, 0, false), 5);
        // Integer/current-picture path first rounds the predictor down to an
        // integer sample, adds the integer MVD, then restores quarter units.
        assert_eq!(combine_mvp_mvd(5, 0, true), 4);
        assert_eq!(combine_mvp_mvd(-5, 1, true), -4);
        assert_eq!(combine_mvp_mvd(4, -2, true), -4);
    }

    #[test]
    fn deblock_motion_compares_l1_and_crossed_lists() {
        let l1_a = MotionInfo {
            pred: PredFlags {
                l0: false,
                l1: true,
            },
            mv: [Mv::default(), Mv::new(4, 0)],
            ref_idx: [-1, 0],
            ref_poc: [0, -1],
            ..Default::default()
        };
        let l1_b = MotionInfo {
            mv: [Mv::default(), Mv::new(8, 0)],
            ..l1_a
        };
        assert!(inter_motion_differs(&l1_a, &l1_b));

        // The same valid POC (-1) may appear in opposite lists. It must not be
        // confused with an unused-list sentinel, and equal crossed motion is bS 0.
        let l0 = MotionInfo {
            pred: PredFlags {
                l0: true,
                l1: false,
            },
            mv: [Mv::new(4, 0), Mv::default()],
            ref_idx: [0, -1],
            ref_poc: [-1, 0],
            ..Default::default()
        };
        assert!(!inter_motion_differs(&l0, &l1_a));
    }
}

/// Apply RExt residual rotation (reverse the 4×4 block) and/or RDPCM
/// accumulation (§8.6.4 residual modification): vertical adds the row above,
/// horizontal adds the sample to the left. Runs on the dequantized residual,
/// which is equivalent to the spec's coefficient-domain ordering because both
/// operations commute with the flat per-block transform-skip scaling.
fn apply_rext_residual_ops<T>(res: &mut [T], n: usize, rotate: bool, rdpcm: Option<u8>)
where
    T: Copy + core::ops::Add<Output = T>,
{
    if n < 2 {
        return;
    }
    if rotate {
        res[..n * n].reverse();
    }
    match rdpcm {
        Some(1) => {
            let (first, rest) = res[..n * n].split_at_mut(n);
            let mut previous: &[T] = first;
            for row in rest.chunks_exact_mut(n) {
                for (sample, &above) in row.iter_mut().zip(previous) {
                    *sample = *sample + above;
                }
                previous = row;
            }
        }
        Some(_) => {
            for row in res[..n * n].chunks_exact_mut(n) {
                let mut previous = row[0];
                for sample in &mut row[1..] {
                    previous = *sample + previous;
                    *sample = previous;
                }
            }
        }
        None => {}
    }
}
