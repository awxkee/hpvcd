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

//! WPP (wavefront parallel processing) support for HEIC still images.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::threadpool::ProgressGate;

use crate::bitreader::RbspOffsetMap;
use crate::cabac::{ContextSet, IntraModeContexts, PaletteContexts};
use crate::decode::FullDecoder;
use crate::error::DecodeError;
use crate::palette::PalettePredictor;
use crate::threadpool::ThreadPool;

/// Byte range `[start, end)` of one CTB-row sub-stream within the unescaped
/// RBSP CABAC payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowSubstream {
    pub start: usize,
    pub end: usize,
}

/// Compute per-row sub-stream byte ranges inside the unescaped RBSP.
///
/// * `offsets` — byte offset map for the whole NAL.
/// * `cabac_rbsp_off` — RBSP byte offset where CABAC slice data begins
///   (`SliceHeader::cabac_offset`).
/// * `entry_points` — `entry_point_offset_minus1[i] + 1` values (NAL byte
///   lengths of sub-streams `0..n-1`; the last row's length is implied).
/// * `rbsp_len` — total length of the unescaped RBSP.
/// * `ctb_rows` — number of CTB rows (== number of WPP sub-streams).
///
/// Returns `None` when the geometry is inconsistent (e.g. entry-point count does
/// not match `ctb_rows - 1`, or offsets run past the payload), signalling the
/// caller to fall back to the serial decode.
pub(crate) fn row_substreams(
    offsets: &RbspOffsetMap,
    cabac_rbsp_off: usize,
    entry_points: &[u32],
    rbsp_len: usize,
    ctb_rows: usize,
) -> Option<Vec<RowSubstream>> {
    // WPP emits exactly one sub-stream per CTB row, so there must be
    // `ctb_rows - 1` entry points (the final row's end is the payload end).
    if ctb_rows == 0 {
        return None;
    }
    if entry_points.len() + 1 != ctb_rows {
        return None;
    }
    if cabac_rbsp_off > rbsp_len {
        return None;
    }

    // NAL byte offset where CABAC data begins.
    // CABAC data cannot start at the RBSP end (empty payload).
    let nal_data_start = offsets.to_nal(cabac_rbsp_off)?;

    let mut rows = Vec::with_capacity(ctb_rows);
    // Cumulative NAL offset of each sub-stream boundary.
    let mut nal_cursor = nal_data_start;
    let mut rbsp_start = cabac_rbsp_off;
    for (i, _) in (0..ctb_rows).enumerate() {
        let rbsp_end = if i + 1 < ctb_rows {
            nal_cursor += entry_points[i] as usize;
            let e = offsets.to_rbsp(nal_cursor);
            e.min(rbsp_len)
        } else {
            rbsp_len
        };
        if rbsp_end < rbsp_start {
            return None;
        }
        rows.push(RowSubstream {
            start: rbsp_start,
            end: rbsp_end,
        });
        rbsp_start = rbsp_end;
    }
    Some(rows)
}

/// One CTB row of a wavefront.
pub(crate) struct WavefrontRow<'a> {
    /// The row's sub-stream.
    pub cabac: &'a [u8],
    /// Whether the row continues the slice of the row above. It then starts
    /// from the contexts that row had after its second CTB and stays two CTBs
    /// behind it; a row that begins a slice depends on no other row.
    pub follows_row_above: bool,
    /// Whether the row's slice segment names no sub-streams, so that after a
    /// row that does not end the segment the serial decoder reads
    /// `end_of_subset_one_bit` to go on in the same payload, and fails if it
    /// is not set. The row is then held to the same.
    pub checks_end_of_substream: bool,
}

/// CPUs this process may run on, read once.
fn available_cpus() -> usize {
    static CPUS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CPUS.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Run the WPP wavefront over `template`'s picture, whose CTB rows are `rows`.
/// On success `template`'s planes/grids hold the fully reconstructed
/// (pre-loop-filter) picture.
///
/// `prepare` is given each row's decoder, as built from `template`, and the
/// row's index before the row is decoded, to put the decoder on the slice of
/// that row where the picture has more than the one `template` is on.
pub(crate) fn run_wavefront(
    template: &mut FullDecoder<'_>,
    rows: &[WavefrontRow<'_>],
    pool: &ThreadPool,
    prepare: &(dyn Fn(&mut FullDecoder<'_>, usize) -> Result<(), DecodeError> + Sync),
) -> Result<(), DecodeError> {
    let ctb_rows = rows.len();
    debug_assert_eq!(ctb_rows, template.ctb_rows_pub());

    // Per-row completed-column gates and context-snapshot hand-off slots.
    let progress: Vec<ProgressGate> = (0..ctb_rows).map(|_| ProgressGate::new()).collect();
    let snapshots: Vec<
        OnceLock<(
            ContextSet,
            IntraModeContexts,
            PaletteContexts,
            PalettePredictor,
        )>,
    > = (0..ctb_rows).map(|_| OnceLock::new()).collect();

    let (init_ctx, init_ictx, init_pctx, init_palette) = template.init_contexts_pub();

    // One factory: `&mut template` taken exactly here, never during worker runs.
    let factory = template.row_factory();

    let first_err: OnceLock<DecodeError> = OnceLock::new();

    // Shared row dispatcher: each runner claims the next row via fetch_add.
    let next_row = AtomicUsize::new(0);

    // One runner for each thread of the pool. The thread that waits for the
    // scope runs its jobs too, so where the machine has a CPU the pool leaves
    // free it gets a runner of its own. Where it has none, a further runner
    // only contends with the others: measured on 2 CPUs with a pool of 2, a
    // third made the decode 4-8% slower.
    let threads = pool.threads().max(1);
    let spare = usize::from(available_cpus() > threads);
    let n_runners = (threads + spare).min(ctb_rows);

    pool.scope(|scope| {
        for _ in 0..n_runners {
            let progress_ref = &progress;
            let snapshots_ref = &snapshots;
            let first_err_ref = &first_err;
            let factory_ref = &factory;
            let next_row_ref = &next_row;
            let init_ctx = init_ctx.clone();
            let init_palette = init_palette.clone();

            scope.spawn(move || {
                let decode_row = |ry: usize| -> Result<(), DecodeError> {
                    // Built before the wait below, so that making the row's
                    // decoder is not added to the time the rows under it wait.
                    //
                    // SAFETY: disjointness upheld by the 2-CTB lag within a
                    // slice, and between slices by each row keeping to its own
                    // CTBs; buffers live for the whole scope (template
                    // outlives it).
                    let mut row = unsafe {
                        factory_ref.make(
                            rows[ry].cabac,
                            init_ctx.clone(),
                            init_ictx,
                            init_pctx,
                            init_palette.clone(),
                        )
                    }?;
                    prepare(&mut row, ry)?;

                    // Seed contexts. A row that begins a slice keeps the
                    // slice's initial ones; any other row waits for the row
                    // above to publish its post-CTB-1 snapshot. The row above
                    // has a smaller index, hence was claimed earlier and is in
                    // flight; it publishes its snapshot before progress 2, and
                    // every claimed row is released however it ends, so this
                    // wait always resolves. A row given up before its second
                    // CTB leaves no snapshot.
                    let follows_row_above = ry > 0 && rows[ry].follows_row_above;
                    if follows_row_above {
                        progress_ref[ry - 1].wait_at_least(2);
                        let (ctx, ictx, pctx, palette_predictor) = snapshots_ref[ry - 1]
                            .get()
                            .cloned()
                            .unwrap_or_else(default_contexts);
                        row.set_entropy_state(ctx, ictx, pctx, palette_predictor);
                    }

                    let above = follows_row_above.then(|| &progress_ref[ry - 1]);
                    row.decode_wavefront_row(
                        ry,
                        &progress_ref[ry],
                        above,
                        &snapshots_ref[ry],
                        rows[ry].checks_end_of_substream,
                        first_err_ref,
                    )
                };

                loop {
                    // Claim the next row, until all rows are taken.
                    let ry = next_row_ref.fetch_add(1, Ordering::Relaxed);
                    if ry >= ctb_rows {
                        break;
                    }
                    let mut release = RowRelease {
                        progress: &progress_ref[ry],
                        first_err: first_err_ref,
                        unwinding: true,
                    };
                    // Once a row has failed the rest are claimed and released
                    // undecoded, so the wavefront drains instead of spinning.
                    // The rows in flight look for the failure at each CTB.
                    if first_err_ref.get().is_none()
                        && let Err(e) = decode_row(ry)
                    {
                        let _ = first_err_ref.set(e);
                    }
                    release.unwinding = false;
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner() {
        return Err(e);
    }
    Ok(())
}

/// Lets the row below a claimed row go on, whichever way the claimed row ends.
///
/// A row waits on the progress of the row above it, so a row that was claimed
/// and never reported the end of its progress would hold up every row under
/// it, and with them the scope, which joins all its jobs before it returns or
/// passes a panic on. Dropping this reports that end: after the row is
/// decoded, after it fails or is skipped, and when a panic unwinds its worker.
struct RowRelease<'a> {
    progress: &'a ProgressGate,
    first_err: &'a OnceLock<DecodeError>,
    /// Set until the row has ended without a panic.
    unwinding: bool,
}

impl Drop for RowRelease<'_> {
    fn drop(&mut self) {
        if self.unwinding {
            // The rows not yet claimed are then skipped. The scope resumes
            // the panic on the caller, so this error is never returned.
            let _ = self.first_err.set(DecodeError::Bitstream(
                "a wavefront row worker panicked".into(),
            ));
        }
        self.progress.publish(usize::MAX);
    }
}

/// A fresh set of default entropy contexts, for a row whose row above was
/// given up before it left a snapshot, so the wavefront can drain.
fn default_contexts() -> (
    ContextSet,
    IntraModeContexts,
    PaletteContexts,
    PalettePredictor,
) {
    (
        ContextSet::init_islice(26),
        IntraModeContexts::init_islice(26),
        PaletteContexts::init(26),
        PalettePredictor::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::unescape_rbsp;

    #[test]
    fn substreams_without_emulation_bytes() {
        // RBSP == NAL (no 0x00 0x00 03). 3 rows, entry points 4 and 5 bytes.
        let nal = vec![0xAAu8; 20];
        let offsets = RbspOffsetMap::from_nal(&nal);
        // cabac starts at offset 2 (after a 2-byte header, say).
        let rows = row_substreams(&offsets, 2, &[4, 5], 20, 3).unwrap();
        assert_eq!(rows[0], RowSubstream { start: 2, end: 6 });
        assert_eq!(rows[1], RowSubstream { start: 6, end: 11 });
        assert_eq!(rows[2], RowSubstream { start: 11, end: 20 });
    }

    /// The rows of a wavefront as `run_wavefront` hands them out, without the
    /// decoding: row `panics_at` panics, every other row waits for the row
    /// above it. Returns whether the scope passed the panic on, and how many
    /// rows ended without one.
    fn drain_rows_with_a_panic(rows: usize, panics_at: usize) -> (bool, usize) {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let pool = ThreadPool::new(3);
        let progress: Vec<ProgressGate> = (0..rows).map(|_| ProgressGate::new()).collect();
        let first_err: OnceLock<DecodeError> = OnceLock::new();
        let next_row = AtomicUsize::new(0);
        let ended = AtomicUsize::new(0);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|scope| {
                for _ in 0..3 {
                    scope.spawn(|| {
                        loop {
                            let ry = next_row.fetch_add(1, Ordering::Relaxed);
                            if ry >= rows {
                                break;
                            }
                            let mut release = RowRelease {
                                progress: &progress[ry],
                                first_err: &first_err,
                                unwinding: true,
                            };
                            if ry == panics_at {
                                panic!("row worker boom");
                            }
                            if ry > 0 {
                                progress[ry - 1].wait_at_least(2);
                            }
                            release.unwinding = false;
                            ended.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
        }));
        assert!(first_err.get().is_some());
        (outcome.is_err(), ended.load(Ordering::Relaxed))
    }

    #[test]
    fn a_row_worker_panic_releases_the_rows_below() {
        // Without the release the rows below the panic wait forever, so the
        // drain runs on a thread of its own and is given a time limit.
        for panics_at in [0, 1, 5, 7] {
            let (done, result) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = done.send(drain_rows_with_a_panic(8, panics_at));
            });
            let (panicked, ended) = result
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("the wavefront hung after a row worker panicked");
            assert!(panicked, "the panic of row {panics_at} was not passed on");
            assert_eq!(ended, 7);
        }
    }

    #[test]
    fn wrong_entry_point_count_rejected() {
        let nal = vec![0xAAu8; 20];
        let offsets = RbspOffsetMap::from_nal(&nal);
        // 3 rows need 2 entry points; give 1 → None.
        assert!(row_substreams(&offsets, 2, &[4], 20, 3).is_none());
    }

    #[test]
    fn emulation_bytes_shift_rbsp_offsets() {
        // NAL: 00 00 03 00 AA ...  the 03 at index 2 is removed.
        // RBSP indices:        0  1     2  3
        // src_of:              0  1     3  4 ...
        let mut nal = vec![0x00, 0x00, 0x03, 0x00, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
        nal.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        let rbsp = unescape_rbsp(&nal);
        let offsets = RbspOffsetMap::from_nal(&nal);
        // RBSP is one byte shorter than NAL.
        assert_eq!(rbsp.len(), nal.len() - 1);
        // Single row: whole payload from cabac offset 0.
        let rows = row_substreams(&offsets, 0, &[], rbsp.len(), 1).unwrap();
        assert_eq!(
            rows[0],
            RowSubstream {
                start: 0,
                end: rbsp.len()
            }
        );
        // Two rows, first sub-stream 5 NAL bytes long starting at NAL 0.
        // NAL boundary at 5 → RBSP offset: src_of.partition_point(s<5).
        // src_of = [0,1,3,4,5,6,7,8,9,10,11,12] (index 2 removed).
        let rows2 = row_substreams(&offsets, 0, &[5], rbsp.len(), 2).unwrap();
        // NAL offset 5 maps to first RBSP index whose src >= 5 → that's rbsp idx 4.
        assert_eq!(rows2[0].start, 0);
        assert_eq!(rows2[0].end, 4);
        assert_eq!(rows2[1].start, 4);
        assert_eq!(rows2[1].end, rbsp.len());
    }
}

/// Convert tile/WPP `entry_points` (NAL-domain sub-stream byte lengths) into
/// RBSP offsets **relative to the CABAC payload start** (`cabac_rbsp_off`).
/// Sub-stream 0 starts at 0; sub-stream i+1 starts after entry_points[0..=i].
/// Mirrors `row_substreams` but returns starts relative to the slice's CABAC
/// data so the tiled decoder can `reset_with(&cabac[start..])`. Emulation-
/// prevention bytes make the NAL and RBSP domains diverge, so the accumulation
/// must be done in NAL space and mapped back per boundary.
pub(crate) fn substream_starts_rbsp_rel(
    offsets: &RbspOffsetMap,
    cabac_rbsp_off: usize,
    entry_points: &[u32],
    rbsp_len: usize,
) -> Vec<usize> {
    let mut starts = Vec::with_capacity(entry_points.len() + 1);
    starts.push(0usize);
    let Some(nal_data_start) = offsets.to_nal(cabac_rbsp_off) else {
        // No emulation map available; fall back to treating entries as RBSP-rel.
        let mut acc = 0usize;
        for &len in entry_points {
            acc = acc.saturating_add(len as usize);
            starts.push(acc.min(rbsp_len.saturating_sub(cabac_rbsp_off)));
        }
        return starts;
    };
    let mut nal_cursor = nal_data_start;
    for &len in entry_points {
        nal_cursor += len as usize;
        let rbsp_abs = offsets.to_rbsp(nal_cursor).min(rbsp_len);
        starts.push(rbsp_abs.saturating_sub(cabac_rbsp_off));
    }
    starts
}
