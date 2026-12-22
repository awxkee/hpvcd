/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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

//! Decoding the tiles of an intra slice segment on several threads.
//!
//! Up to the in-loop filters, tiles do not depend on one another: entropy
//! coding restarts at each, and neither prediction nor context selection
//! reaches across a tile boundary. A slice segment that carries several tiles
//! names where the sub-stream of each begins, so the tiles can be parsed and
//! reconstructed at the same time, each by a decoder of its own that writes
//! into the picture's shared buffers, as the row decoders of the wavefront do.
//!
//! Each tile is decoded by the loop that decodes it serially, started at the
//! tile and stopped at its end, so a conforming segment decodes to the serial
//! result. A segment whose entry points disagree with where its tiles end is
//! malformed, and there the two differ: the serial decoder stops at the first
//! CTB that ends the segment and otherwise carries on past the last entry
//! point, while this one decodes exactly the tiles the entry points name.

use super::{FullDecoder, RowFactory};
use crate::cabac::{ContextSet, IntraModeContexts, PaletteContexts};
use crate::error::DecodeError;
use crate::palette::PalettePredictor;
use crate::threadpool::ThreadPool;
use crate::tiles::TileGrid;
use std::sync::{Arc, OnceLock};

/// One tile of a slice segment.
struct TileJob {
    /// Raster address of the tile's first CTB.
    start_ctb: usize,
    /// Tile-scan address one past the tile's last CTB.
    end_ts: usize,
    /// Index of the tile's first sub-stream among the segment's.
    first_substream: usize,
}

/// What a tile's decoder hands back to the decoder of the picture.
struct TileEnd {
    /// The tile held the CTB that ends the slice segment.
    terminated: bool,
    ctx: ContextSet,
    ictx: IntraModeContexts,
    pctx: PaletteContexts,
    palette_predictor: PalettePredictor,
    qp_y_prev: i32,
    cur_qp: i32,
    cu_qp_delta_val: i32,
    is_cu_qp_delta_coded: bool,
    cur_tile: crate::tiles::TileArea,
}

type InitialContexts = (
    ContextSet,
    IntraModeContexts,
    PaletteContexts,
    PalettePredictor,
);

impl<'cab> FullDecoder<'cab> {
    /// Decode the slice segment the engine holds, which starts at CTB
    /// `start_ctb` in raster scan, with one decoder per tile on the threads of
    /// `pool`. Returns `Ok(false)`, having decoded nothing, if the segment is
    /// not one that can be decoded this way.
    pub(super) fn try_decode_tiles_in_parallel(
        &mut self,
        start_ctb: usize,
        sub_starts: Option<&[usize]>,
        pool: &ThreadPool,
    ) -> Result<bool, DecodeError> {
        let Some(jobs) = self.plan_parallel_tiles(start_ctb, sub_starts, pool) else {
            return Ok(false);
        };
        let (Some(grid), Some(sub_starts)) = (self.tiles.clone(), sub_starts) else {
            return Ok(false);
        };

        // The tile decoders mark their blocks in this decoder's maps.
        self.split_maps_outdated();
        let contexts = self.init_contexts_pub();
        let cur_slice_idx = self.cur_slice_idx;
        // `&mut self` is taken here and not again until the scope has ended.
        let factory = self.row_factory();
        let payload = self.cab.payload();

        let ends: Vec<OnceLock<Result<TileEnd, DecodeError>>> =
            jobs.iter().map(|_| OnceLock::new()).collect();
        pool.scope(|scope| {
            for (job, end) in jobs.iter().zip(&ends) {
                let (factory, grid, contexts) = (&factory, &grid, &contexts);
                scope.spawn(move || {
                    let _ = end.set(decode_tile(
                        factory,
                        payload,
                        grid,
                        contexts,
                        job,
                        sub_starts,
                        cur_slice_idx,
                    ));
                });
            }
        });

        // Leave this decoder as the serial loop leaves it: in the state of
        // the tile that ended the segment, or of the last one.
        let mut last = None;
        for end in ends {
            let Some(end) = end.into_inner() else {
                return Err(DecodeError::Bitstream("tile was not decoded".into()));
            };
            let end = end?;
            let terminated = end.terminated;
            last = Some(end);
            if terminated {
                break;
            }
        }
        if let Some(end) = last {
            self.ctx = end.ctx;
            self.ictx = end.ictx;
            self.pctx = end.pctx;
            self.palette_predictor = end.palette_predictor;
            self.qp_y_prev = end.qp_y_prev;
            self.cur_qp = end.cur_qp;
            self.cu_qp_delta_val = end.cu_qp_delta_val;
            self.is_cu_qp_delta_coded = end.is_cu_qp_delta_coded;
            self.cur_tile = end.cur_tile;
        }
        Ok(true)
    }

    /// The tiles of the slice segment about to be decoded, if they can be
    /// decoded independently of one another and there is more than one.
    ///
    /// That needs an intra slice (the decoders sharing the picture's buffers
    /// do not carry inter state) and entry points that name every sub-stream
    /// of whole tiles. There is no lower bound on the size of the segment:
    /// measured, pictures of 28 tiles in 350 bytes still decoded faster this
    /// way.
    fn plan_parallel_tiles(
        &self,
        start_ctb: usize,
        sub_starts: Option<&[usize]>,
        pool: &ThreadPool,
    ) -> Option<Vec<TileJob>> {
        let grid = self.tiles.as_ref()?;
        let sub_starts = sub_starts?;
        let payload_len = self.cab.payload().len();
        let total = self.ctb_cols * self.ctb_rows;
        if pool.threads() <= 1
            || self.deferred.is_some()
            || self.slice_type != crate::inter::SLICE_I
            || self.may_have_inter
            || sub_starts.len() < 2
            || start_ctb >= total
            || !grid.is_tile_start_rs(start_ctb)
        {
            return None;
        }
        // The serial decoder carries on in the previous sub-stream where it
        // cannot start the engine at an entry point.
        if sub_starts
            .iter()
            .any(|&start| payload_len.saturating_sub(start) < 2)
        {
            return None;
        }

        // Without wavefront sub-streams a tile is one sub-stream; with them,
        // one for each of its CTB rows.
        let wavefront = self.pps.entropy_coding_sync_enabled;
        let mut jobs = Vec::new();
        let mut ts = grid.rs_to_ts(start_ctb);
        let mut substream = 0;
        while substream < sub_starts.len() {
            if ts >= total {
                return None;
            }
            let rs = grid.ts_to_rs(ts);
            let width = *grid.col_width.get(grid.col_of(rs % self.ctb_cols))?;
            let height = *grid.row_height.get(grid.row_of(rs / self.ctb_cols))?;
            let end_ts = ts + width * height;
            jobs.push(TileJob {
                start_ctb: rs,
                end_ts,
                first_substream: substream,
            });
            ts = end_ts;
            substream += if wavefront { height } else { 1 };
        }
        (substream == sub_starts.len() && jobs.len() > 1).then_some(jobs)
    }
}

/// Decode one tile with a decoder of its own.
fn decode_tile(
    factory: &RowFactory,
    payload: &[u8],
    grid: &Arc<TileGrid>,
    contexts: &InitialContexts,
    job: &TileJob,
    sub_starts: &[usize],
    cur_slice_idx: u16,
) -> Result<TileEnd, DecodeError> {
    // SAFETY: the buffers the factory points into belong to the decoder of the
    // picture, which outlives the scope this runs in and does not touch them
    // meanwhile. The decoders of two tiles write disjoint parts of them: each
    // writes the samples and map cells of its own CTBs only, and reads those
    // of a neighbouring block only after finding it in its own tile.
    let mut decoder = unsafe {
        factory.make(
            payload,
            contexts.0.clone(),
            contexts.1,
            contexts.2,
            contexts.3.clone(),
        )
    }?;
    decoder.tiles = Some(grid.clone());
    decoder.cur_slice_idx = cur_slice_idx;
    // The engine starts at the segment's first sub-stream.
    if job.first_substream != 0 {
        let start = sub_starts.get(job.first_substream).copied().unwrap_or(0);
        decoder.cab.seek(start)?;
    }
    let terminated = decoder.decode_tile_scan(
        grid,
        job.start_ctb,
        job.end_ts,
        job.first_substream,
        sub_starts,
    );
    Ok(TileEnd {
        terminated,
        ctx: decoder.ctx,
        ictx: decoder.ictx,
        pctx: decoder.pctx,
        palette_predictor: decoder.palette_predictor,
        qp_y_prev: decoder.qp_y_prev,
        cur_qp: decoder.cur_qp,
        cu_qp_delta_val: decoder.cu_qp_delta_val,
        is_cu_qp_delta_coded: decoder.is_cu_qp_delta_coded,
        cur_tile: decoder.cur_tile,
    })
}
