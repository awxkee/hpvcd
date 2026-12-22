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

//! Decoding the slices of an intra picture on several threads.
//!
//! Up to the in-loop filters, slices do not depend on one another: entropy
//! coding starts afresh in each, and prediction and context selection treat a
//! block of another slice as unavailable. With every slice segment of the
//! picture at hand, the slices can therefore be parsed and reconstructed at
//! the same time, each by a decoder of its own that writes into the picture's
//! shared buffers. The dependent segments of a slice continue its entropy
//! coding, so they stay with the decoder of their slice, in order.
//!
//! A decoder of a slice cannot tell the blocks of its slice by the owner map
//! or by what has been decoded, as the serial decoder does: other slices are
//! being written to both. It goes by the CTB addresses that its slice covers,
//! from its first segment to the first segment of the next slice, and stops
//! decoding there. In a conforming picture the slice ends there by itself, so
//! the result is that of the serial decoder. A slice that runs on into the
//! next one is malformed, and there the two differ: the serial decoder
//! decodes on and then overwrites those CTBs with the next slice.

use super::{FullDecoder, RowFactory, SliceHeader, promote_first_slice_owners};
use crate::cabac::{CabacDecoder, ContextSet, IntraModeContexts, PaletteContexts};
use crate::error::DecodeError;
use crate::inter::SLICE_I;
use crate::palette::PalettePredictor;
use crate::threadpool::ThreadPool;
use crate::tiles::TileGrid;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// Slices are spread over at most this many jobs per thread, so that a
/// picture of very many small slices does not pay for a decoder per slice.
const JOBS_PER_THREAD: usize = 4;

/// One slice segment of a picture, as its NAL unit gives it.
pub(crate) struct SliceSegment<'a> {
    pub(crate) hdr: &'a SliceHeader,
    /// The CABAC payload: the slice segment data that follows the header.
    pub(crate) cabac: &'a [u8],
    /// Byte offset of each sub-stream within `cabac`, the first being 0;
    /// empty if the header has no entry points.
    pub(crate) sub_starts: Vec<usize>,
}

/// Whether the segments with these headers, in decoding order, may be a
/// picture that [`FullDecoder::try_decode_segments_in_parallel`] can decode:
/// the cheap part of what it asks, to be tested before the segments are
/// prepared for it. That is a picture of intra slices only, with either more
/// than one slice, or CTB rows that can form a wavefront.
pub(crate) fn may_decode_segments_in_parallel<'a>(
    headers: impl IntoIterator<Item = &'a SliceHeader>,
    pps: &crate::config::Pps,
) -> bool {
    let wavefront = pps.entropy_coding_sync_enabled && !pps.tiles_enabled;
    intra_slices(
        headers
            .into_iter()
            .map(|hdr| (hdr.dependent_slice_segment, hdr.slice_type)),
    )
    .is_some_and(|slices| slices > 1 || wavefront)
}

/// Number of slices in segments given as
/// `(dependent_slice_segment_flag, slice_type)`, if all are intra slices.
fn intra_slices(segments: impl Iterator<Item = (bool, u8)>) -> Option<usize> {
    let mut slices = 0usize;
    for (dependent, slice_type) in segments {
        if !dependent {
            if slice_type != SLICE_I {
                return None;
            }
            slices += 1;
        }
    }
    Some(slices)
}

/// One slice: an independent segment and the dependent ones that follow it.
struct Slice {
    /// Its segments, as indices into the picture's.
    segments: Range<usize>,
    /// The CTBs it may cover, as tile-scan addresses: from its first one up
    /// to the first one of the next slice.
    ctbs: (usize, usize),
    /// Bytes of CABAC payload in its segments.
    payload: usize,
}

type InitialContexts = (
    ContextSet,
    IntraModeContexts,
    PaletteContexts,
    PalettePredictor,
);

impl<'cab> FullDecoder<'cab> {
    /// Decode all the slice segments of the picture, `segments`, one slice per
    /// job on the threads of `pool`. This decoder must be the one built for
    /// the first of them, with nothing decoded yet. Returns `Ok(false)`,
    /// having decoded nothing, if the picture is not one that can be decoded
    /// this way; the segments are then to be decoded one after another.
    pub(super) fn try_decode_slices_in_parallel(
        &mut self,
        segments: &[SliceSegment<'_>],
        pool: &ThreadPool,
    ) -> Result<bool, DecodeError> {
        let Some(slices) = self.plan_parallel_slices(segments, pool) else {
            return Ok(false);
        };
        let jobs = slice_jobs(&slices, pool.threads() * JOBS_PER_THREAD);

        // What the loop filters need of each slice; the first one's was
        // recorded when this decoder was built.
        for (index, slice) in slices.iter().enumerate().skip(1) {
            self.cur_slice_idx = slice_number(index);
            self.record_slice_filter_parameters(segments[slice.segments.start].hdr);
        }
        // The slice decoders mark their blocks in this decoder's maps.
        self.split_maps_outdated();
        self.split_owner_map_outdated();
        let contexts = self.init_contexts_pub();
        let grid = self.tiles.clone();
        // `&mut self` is taken here and not again until the scope has ended.
        let factory = self.row_factory();

        let results: Vec<OnceLock<Result<(), DecodeError>>> =
            jobs.iter().map(|_| OnceLock::new()).collect();
        pool.scope(|scope| {
            for (job, result) in jobs.iter().zip(&results) {
                let (factory, slices, grid, contexts) =
                    (&factory, &slices, grid.as_ref(), &contexts);
                scope.spawn(move || {
                    let _ = result.set(decode_slices(
                        factory,
                        segments,
                        slices,
                        job.clone(),
                        grid,
                        contexts,
                    ));
                });
            }
        });

        // The first slice leaves the owner of its blocks implicit, as it does
        // in the serial decoder until a second slice begins.
        promote_first_slice_owners(self.decoded.whole(), self.slice_idx.whole_mut());
        // The serial decoder stops at the first segment that fails.
        for result in results {
            result
                .into_inner()
                .unwrap_or_else(|| Err(DecodeError::Bitstream("slice was not decoded".into())))?;
        }
        // Leave this decoder on the last slice, as the serial decoder is.
        if let Some(last) = slices.last() {
            self.enter_independent_slice(segments[last.segments.start].hdr)?;
        }
        Ok(true)
    }

    /// The slices of the picture, if they can be decoded independently of one
    /// another and that is likely to be the fastest way to decode them.
    ///
    /// That needs a picture of intra slices only (the decoders sharing the
    /// picture's buffers do not carry inter state) whose segments come in
    /// increasing order of address, so that no two slices cover the same CTB.
    fn plan_parallel_slices(
        &self,
        segments: &[SliceSegment<'_>],
        pool: &ThreadPool,
    ) -> Option<Vec<Slice>> {
        let threads = pool.threads();
        if threads <= 1
            || self.deferred.is_some()
            || self.cur_slice_idx != 1
            || self.slice_type != SLICE_I
            || self.may_have_inter
            || self._curr_pic_ref_active
        {
            return None;
        }
        let total = self.ctb_cols * self.ctb_rows;
        let mut slices: Vec<Slice> = Vec::new();
        let mut previous = None;
        for (index, segment) in segments.iter().enumerate() {
            let rs = segment.hdr.slice_segment_address;
            if rs >= total {
                return None;
            }
            let ts = self.tiles.as_ref().map_or(rs, |grid| grid.rs_to_ts(rs));
            if previous.is_some_and(|previous| ts <= previous) {
                return None;
            }
            previous = Some(ts);
            if !segment.hdr.dependent_slice_segment {
                if segment.hdr.slice_type != SLICE_I {
                    return None;
                }
                if let Some(last) = slices.last_mut() {
                    last.segments.end = index;
                    last.ctbs.1 = ts;
                }
                slices.push(Slice {
                    segments: index..segments.len(),
                    ctbs: (ts, total),
                    payload: 0,
                });
            }
            // A picture cannot begin with a dependent segment.
            slices.last_mut()?.payload += segment.cabac.len();
        }
        if slices.len() < 2 || slices.len() >= usize::from(u16::MAX) {
            return None;
        }

        // One slice with nearly all of the picture leaves the others little to
        // do at the same time; decoding it with a second thread for its
        // reconstruction gains more. Measured, the two break even with about
        // nine tenths of the payload in one slice.
        let payload: usize = slices.iter().map(|slice| slice.payload).sum();
        let largest = slices.iter().map(|slice| slice.payload).max()?;
        if largest / 9 > payload / 10 {
            return None;
        }
        // Few slices of many tiles each: the tiles of a segment, decoded at the
        // same time, keep more threads busy than the slices would.
        if self.tiles.is_some()
            && slices.len() < threads
            && segments
                .iter()
                .any(|segment| segment.sub_starts.len() > slices.len())
        {
            return None;
        }
        Some(slices)
    }
}

/// Number of the slice at `index` in decoding order, as the owner map and the
/// per-slice tables count them: from 1.
pub(super) fn slice_number(index: usize) -> u16 {
    u16::try_from(index + 1).unwrap_or(u16::MAX)
}

/// Split the slices into runs of consecutive slices: one slice each if that
/// makes no more than `max_jobs` runs, else about `max_jobs` runs with at
/// least an even share of the payload each.
fn slice_jobs(slices: &[Slice], max_jobs: usize) -> Vec<Range<usize>> {
    if slices.len() <= max_jobs {
        return (0..slices.len()).map(|index| index..index + 1).collect();
    }
    let payload: usize = slices.iter().map(|slice| slice.payload).sum();
    let per_job = payload.div_ceil(max_jobs.max(1)).max(1);
    let mut jobs = Vec::with_capacity(max_jobs);
    let mut first = 0;
    let mut in_job = 0;
    for (index, slice) in slices.iter().enumerate() {
        in_job += slice.payload;
        if in_job >= per_job {
            jobs.push(first..index + 1);
            first = index + 1;
            in_job = 0;
        }
    }
    if first < slices.len() {
        jobs.push(first..slices.len());
    }
    jobs
}

/// Decode the slices `job` of the picture, one after another, with a decoder
/// of their own.
fn decode_slices(
    factory: &RowFactory,
    segments: &[SliceSegment<'_>],
    slices: &[Slice],
    job: Range<usize>,
    grid: Option<&Arc<TileGrid>>,
    contexts: &InitialContexts,
) -> Result<(), DecodeError> {
    let Some(first) = slices
        .get(job.start)
        .and_then(|slice| segments.get(slice.segments.start))
    else {
        return Ok(());
    };
    // A payload too short for the engine is reported as the serial decoder
    // reports it.
    CabacDecoder::new_borrowed(first.cabac)?;
    // SAFETY: the buffers the factory points into belong to the decoder of the
    // picture, which outlives the scope this runs in and does not touch them
    // meanwhile. The decoders of two jobs write disjoint parts of them: each
    // writes the samples and map cells of the CTBs of its slices only, which
    // no other slice covers, and reads those of a neighbouring block only
    // after finding its CTB among those of the slice it is on.
    let mut decoder = unsafe {
        factory.make(
            first.cabac,
            contexts.0.clone(),
            contexts.1,
            contexts.2,
            contexts.3.clone(),
        )
    }?;
    decoder.tiles = grid.cloned();
    for index in job {
        let slice = &slices[index];
        decoder.cur_slice_idx = slice_number(index);
        decoder.own_ctbs = Some(slice.ctbs);
        for segment in &segments[slice.segments.clone()] {
            decoder.cab = CabacDecoder::new_borrowed(segment.cabac)?;
            if !segment.hdr.dependent_slice_segment {
                decoder.enter_independent_slice(segment.hdr)?;
            }
            let starts = (!segment.sub_starts.is_empty()).then_some(&segment.sub_starts[..]);
            decoder.decode_slice_ctx(segment.hdr.slice_segment_address, starts)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slices_of(payloads: &[usize]) -> Vec<Slice> {
        payloads
            .iter()
            .enumerate()
            .map(|(index, &payload)| Slice {
                segments: index..index + 1,
                ctbs: (index, index + 1),
                payload,
            })
            .collect()
    }

    #[test]
    fn few_slices_get_a_job_each() {
        assert_eq!(slice_jobs(&slices_of(&[5, 900, 1]), 8), [0..1, 1..2, 2..3]);
    }

    #[test]
    fn many_slices_share_jobs_by_payload_and_none_is_left_out() {
        let slices = slices_of(&[10, 10, 10, 10, 40, 1, 1, 1, 1, 16]);
        let jobs = slice_jobs(&slices, 4);
        assert!(jobs.len() <= 4);
        assert_eq!(jobs, [0..3, 3..5, 5..10]);
        // Empty payloads still end up in a job.
        let jobs = slice_jobs(&slices_of(&[0; 9]), 2);
        assert_eq!((jobs.len(), jobs.first()), (1, Some(&(0..9))));
    }

    #[test]
    fn intra_slices_counts_independent_segments_and_rejects_inter_ones() {
        let (i, p) = (SLICE_I, crate::inter::SLICE_P);
        let count = |segments: &[(bool, u8)]| intra_slices(segments.iter().copied());
        assert_eq!(count(&[(false, i), (false, i)]), Some(2));
        // A dependent segment takes the type of its slice, whatever it says.
        assert_eq!(count(&[(false, i), (true, p), (false, i)]), Some(2));
        assert_eq!(count(&[(false, i), (true, i)]), Some(1));
        assert_eq!(count(&[(false, i), (false, p)]), None);
        assert_eq!(count(&[]), Some(0));
    }
}
