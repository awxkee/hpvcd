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

//! Parsing and reconstruction of an intra slice on two threads.
//!
//! Entropy decoding is serial by construction and takes most of the time of a
//! slice segment, so a picture cannot use a second core for it unless the
//! sample work moves off the parsing thread. In an intra slice nothing the
//! parser reads depends on reconstructed samples: prediction, dequantization,
//! the inverse transform and the residual add only consume what was parsed.
//!
//! While a slice segment is decoded this way, the parsing decoder keeps every
//! syntax map and records, for each block it would have reconstructed, one
//! [`BlockCommand`] plus the levels of the block's coded groups. Commands
//! travel in batches of a few CTBs to a second [`FullDecoder`] that owns the
//! sample planes and its own neighbor availability maps, and replays them in
//! decoding order through the same reconstruction functions the serial path
//! calls. The output is therefore the serial output; only the thread differs.
//!
//! The sample planes are moved into the reconstructing decoder for the length
//! of the segment and moved back afterwards, so no memory is shared between
//! the two sides apart from the queue. Its availability maps are replayed
//! copies of the parser's: which blocks are decoded, and from the picture's
//! second slice on, which slice owns them. They stay with the picture between
//! segments ([`Retained`]) so that a picture of many slices does not copy
//! them for each one.

use super::FullDecoder;
use crate::error::DecodeError;
use crate::plane::Plane;
use crate::threadpool::ThreadPool;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError};

/// Keeps thumbnail-sized pictures off the pool. The split still pays at
/// 416×240, the smallest size measured; this bound is below that and untuned.
const SPLIT_MIN_LUMA_SAMPLES: usize = 128 * 128;

/// Smallest CABAC payload of a slice segment worth a second thread. Each
/// segment hands a job to the pool and joins it again, which costs about what
/// parsing 2 to 3 KB does; measured, 2 KB segments lost a few percent and 4 KB
/// segments gained a few.
const SPLIT_MIN_PAYLOAD_BYTES: usize = 4 * 1024;

/// A batch is handed over at the end of the first CTB that fills it to its
/// level bound, or to one command per [`LEVELS_PER_COMMAND`] of that bound.
///
/// Every hand-over wakes the reconstructing thread, which is the faster of
/// the two and goes back to sleep in between, so a large picture wants large
/// batches; a small picture wants reconstruction to start before parsing is
/// nearly over, and so does a short slice segment, because the parser waits
/// at its end for the batches still to be replayed. The bound is therefore
/// one [`BATCHES_PER_PICTURE`]th of the picture's luma samples or, if less,
/// one [`BATCHES_PER_SEGMENT`]th of the levels expected from the segment's
/// payload, within these limits. (Tests use small batches and a short queue
/// so that small pictures exercise every hand-over path.)
const MIN_BATCH_LEVELS: usize = if cfg!(test) { 256 } else { 8 * 1024 };
const MAX_BATCH_LEVELS: usize = 128 * 1024;
const BATCHES_PER_PICTURE: usize = 128;
const BATCHES_PER_SEGMENT: usize = 16;
/// Levels recorded per payload byte; 4 to 6 in the pictures measured.
const LEVELS_PER_PAYLOAD_BYTE: usize = 5;
const LEVELS_PER_COMMAND: usize = 32;

/// Batches the parser may run ahead of reconstruction before it waits.
const MAX_PENDING_BATCHES: usize = if cfg!(test) { 3 } else { 16 };

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    /// Start of a coding tree block: the blocks that follow belong to its
    /// tile and to the current slice. Recorded only where reconstruction
    /// needs either, in pictures with tiles or a second slice.
    CodingTree,
    /// Luma transform block with coded levels.
    Luma,
    /// Luma transform block without residual.
    LumaPrediction,
    /// Chroma transform block with coded levels.
    Chroma,
    /// Chroma transform block whose only residual is the cross-component term.
    ChromaCrossComponent,
    /// Chroma transform block without residual.
    ChromaPrediction,
    /// I_PCM coding unit; its samples travel in place of levels.
    Pcm,
}

const FLAG_TRANSFORM_SKIP: u8 = 1;
/// The luma residual is kept for cross-component prediction of the chroma
/// blocks that follow it.
const FLAG_CROSS_COMPONENT: u8 = 2;
const FLAG_TRANSQUANT_BYPASS: u8 = 4;
const FLAG_CB: u8 = 8;

/// Everything reconstruction needs to know about one block besides its levels.
#[derive(Clone, Copy)]
struct BlockCommand {
    coded_groups: u64,
    /// Top-left sample, in the block's own plane.
    x: u32,
    y: u32,
    /// QpY for luma, Qp′C for chroma.
    qp: i32,
    max_abs_level: i32,
    kind: BlockKind,
    log2_size: u8,
    mode: u8,
    /// Columns that may hold a nonzero level.
    nx: u8,
    res_scale: i8,
    flags: u8,
}

#[derive(Default)]
struct Batch {
    commands: Vec<BlockCommand>,
    /// Levels of the commands' coded groups (PCM samples for
    /// [`BlockKind::Pcm`]), concatenated in command order.
    levels: Vec<i32>,
}

impl Batch {
    fn is_full(&self, level_bound: usize) -> bool {
        self.levels.len() >= level_bound || self.commands.len() >= level_bound / LEVELS_PER_COMMAND
    }

    fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    fn clear(&mut self) {
        self.commands.clear();
        self.levels.clear();
    }
}

#[derive(Default)]
struct Queue {
    pending: VecDeque<Batch>,
    /// Emptied batches, kept so steady state does not allocate.
    spare: Vec<Batch>,
    /// The parser has handed over its last batch.
    closed: bool,
    /// Reconstruction panicked; nothing drains `pending` any more.
    failed: bool,
}

/// The reconstructing side of the queue.
trait Replay {
    /// Reconstruct the blocks of `batch` in the order they were parsed.
    fn replay(&mut self, batch: &Batch);
}

impl Replay for FullDecoder<'static> {
    fn replay(&mut self, batch: &Batch) {
        self.replay_blocks(batch);
    }
}

/// What the parsing decoder and the reconstructing job share.
struct Shared<R> {
    queue: Mutex<Queue>,
    /// Signalled when a batch is queued or the queue closes.
    ready: Condvar,
    /// Signalled when the queue drops back under its bound, or fails.
    space: Condvar,
    /// The decoder replaying the commands. Whoever holds this lock is the one
    /// reconstructing, so batches are replayed in queue order by construction.
    reconstructor: Mutex<R>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

impl<R: Replay> Shared<R> {
    fn new(reconstructor: R) -> Self {
        Shared {
            queue: Mutex::new(Queue::default()),
            ready: Condvar::new(),
            space: Condvar::new(),
            reconstructor: Mutex::new(reconstructor),
        }
    }

    /// Queue `batch` and return an empty one to fill next. Waits while the
    /// parser is too far ahead.
    fn submit(&self, batch: Batch) -> Batch {
        let mut queue = lock(&self.queue);
        queue.pending.push_back(batch);
        self.ready.notify_one();
        while queue.pending.len() > MAX_PENDING_BATCHES && !queue.failed {
            match self.reconstructor.try_lock() {
                // No pool thread has picked the reconstructing job up yet:
                // they are all busy with other work. Reconstruct here instead
                // of waiting for one, which also rules out waiting forever.
                Ok(mut reconstructor) => {
                    while let Some(mut batch) = queue.pending.pop_front() {
                        drop(queue);
                        reconstructor.replay(&batch);
                        batch.clear();
                        queue = lock(&self.queue);
                        queue.spare.push(batch);
                    }
                }
                // The job holds it, so the queue is draining.
                Err(TryLockError::WouldBlock) => {
                    queue = self
                        .space
                        .wait(queue)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
                Err(TryLockError::Poisoned(_)) => break,
            }
        }
        queue.spare.pop().unwrap_or_default()
    }

    /// Queue the parser's last batch and let the reconstructing job finish.
    fn close(&self, last: Option<Batch>) {
        let mut queue = lock(&self.queue);
        if let Some(batch) = last
            && !batch.is_empty()
        {
            queue.pending.push_back(batch);
        }
        queue.closed = true;
        self.ready.notify_all();
    }

    fn next_batch(&self) -> Option<Batch> {
        let mut queue = lock(&self.queue);
        loop {
            if let Some(batch) = queue.pending.pop_front() {
                if queue.pending.len() == MAX_PENDING_BATCHES {
                    self.space.notify_one();
                }
                return Some(batch);
            }
            if queue.closed {
                return None;
            }
            queue = self
                .ready
                .wait(queue)
                .unwrap_or_else(|poison| poison.into_inner());
        }
    }

    /// The reconstructing job: replay batches until the parser closes the
    /// queue and it is empty.
    fn reconstruct_until_closed(&self) {
        /// Releases a parser waiting for room if reconstruction panics; the
        /// pool re-raises the panic once the parser has returned.
        struct FailOnUnwind<'a, R>(&'a Shared<R>);
        impl<R> Drop for FailOnUnwind<'_, R> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    lock(&self.0.queue).failed = true;
                    self.0.space.notify_all();
                }
            }
        }

        let mut reconstructor = lock(&self.reconstructor);
        let _fail = FailOnUnwind(self);
        while let Some(mut batch) = self.next_batch() {
            reconstructor.replay(&batch);
            batch.clear();
            lock(&self.queue).spare.push(batch);
        }
    }
}

/// Recording state of a decoder whose reconstruction runs elsewhere.
pub(super) struct Deferred {
    shared: Arc<Shared<FullDecoder<'static>>>,
    /// The batch being filled.
    batch: Batch,
    /// Levels a batch holds before it is handed over.
    batch_levels: usize,
    /// Record a [`BlockKind::CodingTree`] for every CTB.
    coding_trees: bool,
}

/// What a picture keeps from one slice segment decoded this way to the next.
#[derive(Default)]
pub(super) struct Retained {
    /// The reconstructing decoder's map of decoded blocks.
    decoded: Vec<bool>,
    /// Its map of slice owners. As in the parsing decoder, only a picture's
    /// second and later slices write and read it.
    slice_idx: Vec<u16>,
    /// `decoded` holds what the parsing decoder's map holds, outside
    /// `serial_rows`.
    decoded_current: bool,
    /// `slice_idx` holds what the parsing decoder's map holds, outside
    /// `serial_rows`.
    owners_current: bool,
    /// First and last CTB row of the CTBs decoded since without being
    /// replayed: slice segments too short to be worth a second thread.
    serial_rows: Option<(usize, usize)>,
    /// Emptied batches.
    spare: Vec<Batch>,
}

fn copy_map<T: Copy>(dst: &mut Vec<T>, src: &[T]) -> Result<(), DecodeError> {
    dst.clear();
    dst.try_reserve_exact(src.len())
        .map_err(|_| DecodeError::AllocationFailed {
            what: "reconstruction availability map",
            bytes: std::mem::size_of_val(src),
        })?;
    dst.extend_from_slice(src);
    Ok(())
}

impl<'cab> FullDecoder<'cab> {
    /// Decode the slice segment the engine holds, from CTB `start_ctb` in
    /// raster scan. With a `pool`, a segment of several tiles is decoded one
    /// tile per thread where it allows that, and any other is reconstructed
    /// on a second thread while this one parses, where it allows that.
    ///
    /// `sub_starts[i]` is the byte offset of sub-stream `i` (a tile, or a CTB
    /// row with wavefront parallel processing) within the CABAC payload the
    /// engine holds, when the slice segment header carries entry points.
    pub(crate) fn decode_slice_ctx_with(
        &mut self,
        start_ctb: usize,
        sub_starts: Option<&[usize]>,
        pool: Option<&ThreadPool>,
    ) -> Result<(), DecodeError> {
        if let Some(pool) = pool {
            if self.try_decode_tiles_in_parallel(start_ctb, sub_starts, pool)? {
                return Ok(());
            }
            if self.can_split_reconstruction(pool) {
                return self.decode_slice_split(start_ctb, sub_starts, pool);
            }
        }
        self.decode_slice_ctx(start_ctb, sub_starts)
    }

    /// The retained maps of the reconstructing decoder no longer follow this
    /// decoder's: something other than this decoder's own CTB decoding is
    /// about to write them.
    pub(super) fn split_maps_outdated(&mut self) {
        if let Some(retained) = self.split_retained.as_mut() {
            retained.decoded_current = false;
            retained.owners_current = false;
        }
    }

    /// As [`Self::split_maps_outdated`], for the slice owner map alone.
    pub(super) fn split_owner_map_outdated(&mut self) {
        if let Some(retained) = self.split_retained.as_mut() {
            retained.owners_current = false;
        }
    }

    /// The cells of the 4×4 maps that CTB rows `first..=last` cover.
    fn map_cells_of_ctb_rows(&self, (first, last): (usize, usize)) -> std::ops::Range<usize> {
        let cell_rows_per_ctb = (1usize << self.log2_ctb) / 4;
        let cell = |ctb_row: usize| {
            ctb_row
                .saturating_mul(cell_rows_per_ctb)
                .min(self.grid_h)
                .saturating_mul(self.grid_w)
                .min(self.decoded.len())
        };
        cell(first)..cell(last.saturating_add(1))
    }

    /// Whether the slice segment about to be decoded can be reconstructed from
    /// recorded commands alone, and is worth it.
    ///
    /// That needs an intra slice whose blocks all go through the transform-unit
    /// path (palette, intra block copy and the adaptive colour transform read
    /// or write samples while parsing), and neighbour availability that the
    /// reconstructing decoder can track by itself: decoded blocks, tiles and
    /// slice owners, but not constrained intra prediction, which consults the
    /// motion field.
    fn can_split_reconstruction(&self, pool: &ThreadPool) -> bool {
        pool.threads() > 1
            && self.deferred.is_none()
            && self.slice_type == crate::inter::SLICE_I
            && !self.may_have_inter
            && !self.pps._constrained_intra_pred
            && !self.sps.palette_mode_enabled
            && !self._curr_pic_ref_active
            && !self.pps.residual_adaptive_colour_transform_enabled
            && self.w * self.h >= SPLIT_MIN_LUMA_SAMPLES
            && self.cab.payload().len() >= SPLIT_MIN_PAYLOAD_BYTES
            && matches!(self.y, Plane::Owned(_))
            && matches!(self.cb, Plane::Owned(_))
            && matches!(self.cr, Plane::Owned(_))
    }

    fn decode_slice_split(
        &mut self,
        start_ctb: usize,
        sub_starts: Option<&[usize]>,
        pool: &ThreadPool,
    ) -> Result<(), DecodeError> {
        // Dropped if the segment cannot start or reconstruction panics; the
        // next segment then starts from copies of this decoder's maps.
        let mut retained = self.split_retained.take().unwrap_or_default();
        let multi_slice = self.cur_slice_idx > 1;
        let reconstructor = self.make_reconstructor(&mut retained)?;
        let shared = Arc::new(Shared::new(reconstructor));
        lock(&shared.queue).spare = std::mem::take(&mut retained.spare);
        self.deferred = Some(Box::new(Deferred {
            shared: Arc::clone(&shared),
            batch: Batch::default(),
            batch_levels: (self.w * self.h / BATCHES_PER_PICTURE)
                .min(self.cab.payload().len() * LEVELS_PER_PAYLOAD_BYTE / BATCHES_PER_SEGMENT)
                .clamp(MIN_BATCH_LEVELS, MAX_BATCH_LEVELS),
            coding_trees: multi_slice || self.tiles.is_some(),
        }));

        /// Closes the queue when parsing ends, by returning or by unwinding,
        /// so the reconstructing job always ends and the scope can join it.
        struct CloseOnDrop<'a>(&'a Shared<FullDecoder<'static>>);
        impl Drop for CloseOnDrop<'_> {
            fn drop(&mut self) {
                self.0.close(None);
            }
        }

        let result = pool.scope(|scope| {
            let job = Arc::clone(&shared);
            scope.spawn(move || job.reconstruct_until_closed());
            let _close = CloseOnDrop(&shared);
            let result = self.decode_slice_ctx(start_ctb, sub_starts);
            // A segment that fails to parse still reconstructs what it parsed,
            // as the serial decoder has by the time it reports the error.
            let last = self.deferred.take().map(|deferred| deferred.batch);
            shared.close(last);
            result
        });

        // The scope has joined the job, so every batch has been replayed.
        let mut reconstructor = lock(&shared.reconstructor);
        self.y = Plane::owned(reconstructor.y.take_vec());
        self.cb = Plane::owned(reconstructor.cb.take_vec());
        self.cr = Plane::owned(reconstructor.cr.take_vec());

        // Having replayed every block this decoder parsed, the reconstructing
        // decoder's maps hold what this decoder's hold.
        retained.decoded = reconstructor.decoded.take_vec();
        retained.decoded_current = true;
        debug_assert!(retained.decoded[..] == *self.decoded.whole());
        if multi_slice {
            retained.slice_idx = reconstructor.slice_idx.take_vec();
            debug_assert!(retained.slice_idx[..] == *self.slice_idx.whole());
        }
        retained.owners_current = multi_slice;
        retained.spare = std::mem::take(&mut lock(&shared.queue).spare);
        self.split_retained = Some(retained);
        result
    }

    /// Build the decoder that replays this one's commands, and move the sample
    /// planes and the `retained` availability maps into it.
    fn make_reconstructor(
        &mut self,
        retained: &mut Retained,
    ) -> Result<FullDecoder<'static>, DecodeError> {
        // The reconstructor never reads the bitstream.
        static NO_BITS: [u8; 4] = [0; 4];

        // Where the retained maps follow this decoder's, only the CTB rows
        // decoded serially since have to be brought up to date.
        let serial_cells = retained
            .serial_rows
            .take()
            .map(|rows| self.map_cells_of_ctb_rows(rows));
        if !retained.decoded_current || retained.decoded.len() != self.decoded.len() {
            copy_map(&mut retained.decoded, self.decoded.whole())?;
        } else if let Some(cells) = serial_cells.clone() {
            retained.decoded[cells.clone()].copy_from_slice(&self.decoded[cells]);
        }
        // The first slice of a picture leaves the owner map untouched, here
        // and in the reconstructing decoder; the second one starts by
        // rewriting it for the blocks decoded so far.
        let multi_slice = self.cur_slice_idx > 1;
        if multi_slice {
            if !retained.owners_current || retained.slice_idx.len() != self.slice_idx.len() {
                copy_map(&mut retained.slice_idx, self.slice_idx.whole())?;
            } else if let Some(cells) = serial_cells {
                retained.slice_idx[cells.clone()].copy_from_slice(&self.slice_idx[cells]);
            }
        }

        let factory = self.row_factory();
        // SAFETY: the factory hands out views aliasing this decoder's buffers.
        // Each of them is replaced below, before the new decoder is used or
        // can be reached by another thread: the sample planes by the planes
        // themselves, the availability maps by the retained copies, the
        // remaining maps (which reconstruction does not consult) by empty
        // ones.
        let mut reconstructor = unsafe {
            factory.make(
                &NO_BITS,
                self.ctx.clone(),
                self.ictx,
                self.pctx,
                self.palette_predictor.clone(),
            )
        }?;
        reconstructor.decoded = Plane::owned(std::mem::take(&mut retained.decoded));
        reconstructor.slice_idx = Plane::owned(if multi_slice {
            std::mem::take(&mut retained.slice_idx)
        } else {
            Vec::new()
        });
        reconstructor.cur_slice_idx = self.cur_slice_idx;
        reconstructor.tiles = self.tiles.clone();
        reconstructor.mode_y = Plane::owned(Vec::new());
        reconstructor.tqb = Plane::owned(Vec::new());
        reconstructor.pcm = Plane::owned(Vec::new());
        reconstructor.edge_v = Plane::owned(Vec::new());
        reconstructor.edge_h = Plane::owned(Vec::new());
        reconstructor.bs_v = Plane::owned(Vec::new());
        reconstructor.bs_h = Plane::owned(Vec::new());
        reconstructor.nz_coeff = Plane::owned(Vec::new());
        reconstructor.tu_edge_v = Plane::owned(Vec::new());
        reconstructor.tu_edge_h = Plane::owned(Vec::new());
        reconstructor.ct_depth = Plane::owned(Vec::new());
        reconstructor.qp_y_map = Plane::owned(Vec::new());
        reconstructor.sao = Plane::owned(Vec::new());
        reconstructor.motion = Plane::owned(Vec::new());
        reconstructor.y = Plane::owned(self.y.take_vec());
        reconstructor.cb = Plane::owned(self.cb.take_vec());
        reconstructor.cr = Plane::owned(self.cr.take_vec());
        Ok(reconstructor)
    }

    /// Note the start of the CTB at luma sample `(x0, y0)` for the
    /// reconstructing decoder: record it, where that decoder has to follow
    /// tiles or slice owners, or remember that it will not see this CTB.
    #[inline]
    pub(super) fn begin_deferred_ctb(&mut self, x0: usize, y0: usize) {
        let Some(deferred) = self.deferred.as_mut() else {
            if let Some(retained) = self.split_retained.as_mut() {
                let row = y0 >> self.log2_ctb;
                retained.serial_rows = Some(match retained.serial_rows {
                    Some((first, last)) => (first.min(row), last.max(row)),
                    None => (row, row),
                });
            }
            return;
        };
        if deferred.coding_trees {
            deferred.batch.commands.push(BlockCommand {
                coded_groups: 0,
                x: x0 as u32,
                y: y0 as u32,
                qp: 0,
                max_abs_level: 0,
                kind: BlockKind::CodingTree,
                log2_size: self.log2_ctb as u8,
                mode: 0,
                nx: 0,
                res_scale: 0,
                flags: 0,
            });
        }
    }

    /// Hand the batch over once a CTB has filled it.
    #[inline]
    pub(super) fn end_deferred_ctb(&mut self) {
        if let Some(deferred) = self.deferred.as_mut()
            && deferred.batch.is_full(deferred.batch_levels)
        {
            let batch = std::mem::take(&mut deferred.batch);
            deferred.batch = deferred.shared.submit(batch);
        }
    }

    #[inline]
    fn transquant_bypass_flag(&self) -> u8 {
        if self.cu_tqb {
            FLAG_TRANSQUANT_BYPASS
        } else {
            0
        }
    }

    /// Reconstruct, or record, a luma transform block whose levels
    /// `residual_coding` just left in the coefficient scratch.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn luma_block(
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
        let tqb = self.transquant_bypass_flag();
        let Some(deferred) = self.deferred.as_mut() else {
            self.reconstruct_luma(
                x0,
                y0,
                log2_ts,
                mode,
                nx,
                coded_groups,
                max_abs_level,
                transform_skip,
                capture_cross_comp,
            );
            return;
        };
        self.coeff_scratch.export_groups(&mut deferred.batch.levels);
        deferred.batch.commands.push(BlockCommand {
            coded_groups,
            x: x0 as u32,
            y: y0 as u32,
            qp: self.cur_qp,
            max_abs_level,
            kind: BlockKind::Luma,
            log2_size: log2_ts as u8,
            mode,
            nx: nx as u8,
            res_scale: 0,
            flags: tqb
                | if transform_skip {
                    FLAG_TRANSFORM_SKIP
                } else {
                    0
                }
                | if capture_cross_comp {
                    FLAG_CROSS_COMPONENT
                } else {
                    0
                },
        });
        self.mark_decoded(x0, y0, 1 << log2_ts);
    }

    /// Reconstruct, or record, a luma transform block without residual.
    #[inline]
    pub(super) fn luma_prediction_block(&mut self, x0: usize, y0: usize, log2_ts: u32, mode: u8) {
        let tqb = self.transquant_bypass_flag();
        let Some(deferred) = self.deferred.as_mut() else {
            self.predict_only_luma(x0, y0, log2_ts, mode);
            return;
        };
        deferred.batch.commands.push(BlockCommand {
            coded_groups: 0,
            x: x0 as u32,
            y: y0 as u32,
            qp: 0,
            max_abs_level: 0,
            kind: BlockKind::LumaPrediction,
            log2_size: log2_ts as u8,
            mode,
            nx: 0,
            res_scale: 0,
            flags: tqb,
        });
        self.mark_decoded(x0, y0, 1 << log2_ts);
    }

    /// Reconstruct, or record, a chroma transform block whose levels
    /// `residual_coding` just left in the coefficient scratch.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn chroma_block(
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
        let tqb = self.transquant_bypass_flag();
        let Some(deferred) = self.deferred.as_mut() else {
            self.reconstruct_chroma(
                is_cb,
                cx0,
                cy0,
                n,
                mode,
                qp_prime,
                nx,
                coded_groups,
                max_abs_level,
                transform_skip,
                res_scale,
            );
            return;
        };
        self.coeff_scratch.export_groups(&mut deferred.batch.levels);
        deferred.batch.commands.push(BlockCommand {
            coded_groups,
            x: cx0 as u32,
            y: cy0 as u32,
            qp: qp_prime,
            max_abs_level,
            kind: BlockKind::Chroma,
            log2_size: n.trailing_zeros() as u8,
            mode,
            nx: nx as u8,
            res_scale: res_scale as i8,
            flags: tqb
                | if is_cb { FLAG_CB } else { 0 }
                | if transform_skip {
                    FLAG_TRANSFORM_SKIP
                } else {
                    0
                },
        });
    }

    /// Reconstruct, or record, a chroma transform block without coded levels
    /// but with a cross-component residual.
    #[inline]
    pub(super) fn chroma_cross_component_block(
        &mut self,
        is_cb: bool,
        cx0: usize,
        cy0: usize,
        n: usize,
        mode: u8,
        res_scale: i32,
    ) {
        let tqb = self.transquant_bypass_flag();
        let Some(deferred) = self.deferred.as_mut() else {
            self.reconstruct_cross_comp_only(is_cb, cx0, cy0, n, mode, res_scale);
            return;
        };
        deferred.batch.commands.push(BlockCommand {
            coded_groups: 0,
            x: cx0 as u32,
            y: cy0 as u32,
            qp: 0,
            max_abs_level: 0,
            kind: BlockKind::ChromaCrossComponent,
            log2_size: n.trailing_zeros() as u8,
            mode,
            nx: 0,
            res_scale: res_scale as i8,
            flags: tqb | if is_cb { FLAG_CB } else { 0 },
        });
    }

    /// Reconstruct, or record, a chroma transform block without residual.
    #[inline]
    pub(super) fn chroma_prediction_block(
        &mut self,
        is_cb: bool,
        cx0: usize,
        cy0: usize,
        n: usize,
        mode: u8,
    ) {
        let tqb = self.transquant_bypass_flag();
        let Some(deferred) = self.deferred.as_mut() else {
            self.predict_only_chroma(is_cb, cx0, cy0, n, mode);
            return;
        };
        deferred.batch.commands.push(BlockCommand {
            coded_groups: 0,
            x: cx0 as u32,
            y: cy0 as u32,
            qp: 0,
            max_abs_level: 0,
            kind: BlockKind::ChromaPrediction,
            log2_size: n.trailing_zeros() as u8,
            mode,
            nx: 0,
            res_scale: 0,
            flags: tqb | if is_cb { FLAG_CB } else { 0 },
        });
    }

    /// Number of samples an I_PCM coding unit of `n` luma samples a side
    /// carries: the luma block, then both chroma blocks.
    fn pcm_sample_count(&self, n: usize) -> usize {
        let chroma = if self.sps.chroma.is_monochrome() {
            0
        } else {
            2 * (n / self.sub_w) * (n / self.sub_h)
        };
        n * n + chroma
    }

    /// Read the samples of an I_PCM coding unit into the batch instead of the
    /// planes. Returns `false`, having read nothing, when reconstruction is
    /// not deferred.
    pub(super) fn defer_pcm_samples(&mut self, x0: usize, y0: usize, log2_cb: u32) -> bool {
        let n = 1usize << log2_cb;
        let chroma_samples = self.pcm_sample_count(n) - n * n;
        let Some(deferred) = self.deferred.as_mut() else {
            return false;
        };
        let levels = &mut deferred.batch.levels;
        levels.reserve(n * n + chroma_samples);

        let depth_y = u32::from(self.sps.pcm_bit_depth_luma).min(u32::from(self.bd));
        let shift_y = u32::from(self.bd) - depth_y;
        for _ in 0..n * n {
            let sample = self.cab.read_pcm_bits(depth_y);
            levels.push(i32::from((sample << shift_y) as u16));
        }
        let depth_c = u32::from(self.sps.pcm_bit_depth_chroma).min(u32::from(self.bd_c));
        let shift_c = u32::from(self.bd_c) - depth_c;
        for _ in 0..chroma_samples {
            let sample = self.cab.read_pcm_bits(depth_c);
            levels.push(i32::from((sample << shift_c) as u16));
        }

        deferred.batch.commands.push(BlockCommand {
            coded_groups: 0,
            x: x0 as u32,
            y: y0 as u32,
            qp: 0,
            max_abs_level: 0,
            kind: BlockKind::Pcm,
            log2_size: log2_cb as u8,
            mode: 0,
            nx: 0,
            res_scale: 0,
            flags: 0,
        });
        true
    }

    /// Write the samples [`FullDecoder::defer_pcm_samples`] recorded.
    fn write_pcm_samples(&mut self, x0: usize, y0: usize, n: usize, samples: &[i32]) {
        let (luma, chroma) = samples.split_at(n * n);
        let (w, h) = (self.w, self.h);
        for (yy, row) in luma.chunks_exact(n).enumerate() {
            let py = y0 + yy;
            if py >= h {
                break;
            }
            for (xx, &sample) in row.iter().enumerate() {
                let px = x0 + xx;
                if px < w {
                    self.y[py * w + px] = sample as u16;
                }
            }
        }
        if !chroma.is_empty() {
            let cn_w = n / self.sub_w;
            let cn_h = n / self.sub_h;
            let cx0 = x0 / self.sub_w;
            let cy0 = y0 / self.sub_h;
            let (cw, ch) = (self.cw, self.ch);
            let (cb, cr) = chroma.split_at(cn_w * cn_h);
            for (plane, samples) in [(&mut self.cb, cb), (&mut self.cr, cr)] {
                for (yy, row) in samples.chunks_exact(cn_w).enumerate() {
                    let py = cy0 + yy;
                    if py >= ch {
                        break;
                    }
                    for (xx, &sample) in row.iter().enumerate() {
                        let px = cx0 + xx;
                        if px < cw {
                            plane[py * cw + px] = sample as u16;
                        }
                    }
                }
            }
        }
        self.mark_decoded(x0, y0, n);
    }

    /// Reconstruct the blocks of `batch` in the order they were parsed.
    fn replay_blocks(&mut self, batch: &Batch) {
        let mut levels = &batch.levels[..];
        for command in &batch.commands {
            let x = command.x as usize;
            let y = command.y as usize;
            let log2_size = u32::from(command.log2_size);
            let n = 1usize << log2_size;
            let is_cb = command.flags & FLAG_CB != 0;
            let transform_skip = command.flags & FLAG_TRANSFORM_SKIP != 0;
            self.cu_tqb = command.flags & FLAG_TRANSQUANT_BYPASS != 0;
            match command.kind {
                // As the parsing decoder at the start of a CTB.
                BlockKind::CodingTree => {
                    self.set_slice_idx(x, y, n);
                    self.enter_tile_of_ctb(x >> log2_size, y >> log2_size);
                }
                BlockKind::Luma => {
                    let used =
                        self.coeff_scratch
                            .import_groups(log2_size, command.coded_groups, levels);
                    levels = &levels[used..];
                    self.cur_qp = command.qp;
                    self.reconstruct_luma(
                        x,
                        y,
                        log2_size,
                        command.mode,
                        usize::from(command.nx),
                        command.coded_groups,
                        command.max_abs_level,
                        transform_skip,
                        command.flags & FLAG_CROSS_COMPONENT != 0,
                    );
                }
                BlockKind::LumaPrediction => {
                    self.predict_only_luma(x, y, log2_size, command.mode);
                }
                BlockKind::Chroma => {
                    let used =
                        self.coeff_scratch
                            .import_groups(log2_size, command.coded_groups, levels);
                    levels = &levels[used..];
                    self.reconstruct_chroma(
                        is_cb,
                        x,
                        y,
                        n,
                        command.mode,
                        command.qp,
                        usize::from(command.nx),
                        command.coded_groups,
                        command.max_abs_level,
                        transform_skip,
                        i32::from(command.res_scale),
                    );
                }
                BlockKind::ChromaCrossComponent => {
                    self.reconstruct_cross_comp_only(
                        is_cb,
                        x,
                        y,
                        n,
                        command.mode,
                        i32::from(command.res_scale),
                    );
                }
                BlockKind::ChromaPrediction => {
                    self.predict_only_chroma(is_cb, x, y, n, command.mode);
                }
                BlockKind::Pcm => {
                    let (samples, rest) = levels.split_at(self.pcm_sample_count(n));
                    levels = rest;
                    self.write_pcm_samples(x, y, n, samples);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc;

    /// Records the `x` of every command it is asked to replay.
    #[derive(Default)]
    struct Recorder {
        seen: Vec<u32>,
        panic_at: Option<u32>,
    }

    impl Replay for Recorder {
        fn replay(&mut self, batch: &Batch) {
            for command in &batch.commands {
                assert_ne!(
                    Some(command.x),
                    self.panic_at,
                    "reconstruction failure under test"
                );
                self.seen.push(command.x);
            }
        }
    }

    fn batch_of(first: u32, count: u32) -> Batch {
        let mut batch = Batch::default();
        for x in first..first + count {
            batch.commands.push(BlockCommand {
                coded_groups: 0,
                x,
                y: 0,
                qp: 0,
                max_abs_level: 0,
                kind: BlockKind::LumaPrediction,
                log2_size: 2,
                mode: 0,
                nx: 0,
                res_scale: 0,
                flags: 0,
            });
        }
        batch
    }

    #[test]
    fn a_pool_thread_replays_batches_in_order() {
        let pool = ThreadPool::new(2);
        let shared = Arc::new(Shared::new(Recorder::default()));
        pool.scope(|scope| {
            let job = Arc::clone(&shared);
            scope.spawn(move || job.reconstruct_until_closed());
            let mut next = batch_of(0, 3);
            for round in 1..400 {
                let mut spare = shared.submit(next);
                assert!(spare.is_empty(), "a recycled batch must come back cleared");
                spare.commands.extend(batch_of(round * 3, 3).commands);
                next = spare;
            }
            shared.close(Some(next));
        });
        let seen = &lock(&shared.reconstructor).seen;
        assert!(
            seen.iter().copied().eq(0..1200),
            "every command once, in order"
        );
    }

    #[test]
    fn the_parser_reconstructs_when_no_pool_thread_is_free() {
        let pool = ThreadPool::new(1);
        let shared = Arc::new(Shared::new(Recorder::default()));
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        pool.scope(|outer| {
            // Occupy the only worker for as long as the parser is submitting.
            outer.spawn(move || {
                started_tx.send(()).unwrap();
                let _ = release_rx.recv();
            });
            started_rx.recv().unwrap();

            pool.scope(|scope| {
                let job = Arc::clone(&shared);
                scope.spawn(move || job.reconstruct_until_closed());
                let rounds = (MAX_PENDING_BATCHES * 4) as u32;
                for round in 0..rounds {
                    // Must come back although nothing is draining the queue.
                    shared.submit(batch_of(round, 1));
                }
                let replayed = lock(&shared.reconstructor).seen.len();
                assert!(replayed > 0, "the parser replayed the backlog itself");
                assert!(lock(&shared.queue).pending.len() <= MAX_PENDING_BATCHES);
                shared.close(Some(batch_of(rounds, 1)));
                // Leaving the scope runs the still-queued job on this thread.
            });
            let seen = &lock(&shared.reconstructor).seen;
            let expected = 0..(MAX_PENDING_BATCHES * 4 + 1) as u32;
            assert!(
                seen.iter().copied().eq(expected),
                "every command once, in order"
            );
            release_tx.send(()).unwrap();
        });
    }

    #[test]
    fn a_reconstruction_panic_releases_the_parser_and_propagates() {
        let pool = ThreadPool::new(2);
        let shared = Arc::new(Shared::new(Recorder {
            seen: Vec::new(),
            panic_at: Some(5),
        }));
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|scope| {
                let job = Arc::clone(&shared);
                scope.spawn(move || job.reconstruct_until_closed());
                // Let the job take the reconstructor, so that the failure
                // happens on its thread and not in a backlog replayed here.
                while !matches!(
                    shared.reconstructor.try_lock(),
                    Err(TryLockError::WouldBlock)
                ) {
                    std::thread::yield_now();
                }
                // Far more than the queue holds: without the failure flag the
                // parser would wait for room that never comes.
                for round in 0..(MAX_PENDING_BATCHES * 50) as u32 {
                    shared.submit(batch_of(round, 1));
                }
                shared.close(None);
            });
        }));
        assert!(
            outcome.is_err(),
            "the scope re-raises the reconstruction panic"
        );
        assert!(lock(&shared.queue).failed);
    }
}
