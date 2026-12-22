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

//! The wavefront over a picture of several slice segments.
//!
//! With entropy coding synchronization, the first CTB of a row takes its
//! contexts from the row above, as they were after that row's second CTB, if
//! the row above is in the same slice, and the slice's initial ones if not.
//! It never takes them from where the previous slice segment ended. So when
//! every slice segment of an intra picture begins at the start of a CTB row
//! and has a sub-stream for each of its rows, the rows of the whole picture
//! can be decoded as one wavefront: each row with a decoder of its own, two
//! CTBs behind the row above within a slice, and free of the row above where
//! a new slice begins. That covers a slice cut into dependent segments, one
//! or more rows each, as well as several slices of several rows each.
//!
//! As in the single-segment wavefront, each row is decoded from its own
//! sub-stream whatever the rows before it did. In a conforming picture that
//! is what the serial decoder arrives at. In a malformed one the two can
//! differ: where a segment ends before its last row, the serial decoder
//! leaves the rest undecoded and this one does not; where a segment runs past
//! its last row, the serial decoder decodes on into the rows of the next
//! segment before that one overwrites them, and this one stops.

use super::parallel_slices::slice_number;
use super::{FullDecoder, SliceHeader, SliceSegment, promote_first_slice_owners};
use crate::error::DecodeError;
use crate::inter::SLICE_I;
use crate::threadpool::ThreadPool;
use crate::wpp::WavefrontRow;

/// Fewest CTB rows of a picture decoded this way. The single-segment
/// wavefront asks for more rows than threads, having a second thread for
/// reconstruction as its alternative; a slice in dependent segments has none
/// that gains as much, and measured, pictures of 8 rows gain from 2 threads
/// to 12.
const MIN_ROWS: usize = 3;

/// One slice of the picture: an independent segment and the dependent ones
/// that follow it.
struct WavefrontSlice<'a> {
    hdr: &'a SliceHeader,
    /// The CTBs it covers, as raster addresses: from its first one up to the
    /// first one of the next slice.
    ctbs: (usize, usize),
}

/// The rows of a picture and the slices they are in.
struct WavefrontPlan<'a> {
    rows: Vec<WavefrontRow<'a>>,
    /// For each row, the index in `slices` of its slice.
    slice_of_row: Vec<usize>,
    slices: Vec<WavefrontSlice<'a>>,
}

impl<'cab> FullDecoder<'cab> {
    /// Decode all the slice segments of the picture, `segments`, on the
    /// threads of `pool`: as one wavefront over its CTB rows if it allows
    /// that, else one slice per job if it allows that. This decoder must be
    /// the one built for the first of them, with nothing decoded yet. Returns
    /// `Ok(false)`, having decoded nothing, if the picture allows neither; the
    /// segments are then to be decoded one after another.
    pub(crate) fn try_decode_segments_in_parallel(
        &mut self,
        segments: &[SliceSegment<'_>],
        pool: &ThreadPool,
    ) -> Result<bool, DecodeError> {
        if self.try_decode_wavefront_over_segments(segments, pool)? {
            return Ok(true);
        }
        self.try_decode_slices_in_parallel(segments, pool)
    }

    /// Decode all the slice segments of the picture as one wavefront over its
    /// CTB rows. Returns `Ok(false)`, having decoded nothing, if the picture
    /// is not one that can be decoded this way.
    fn try_decode_wavefront_over_segments(
        &mut self,
        segments: &[SliceSegment<'_>],
        pool: &ThreadPool,
    ) -> Result<bool, DecodeError> {
        let Some(plan) = self.plan_wavefront_over_segments(segments, pool) else {
            return Ok(false);
        };
        // What the loop filters need of each slice; the first one's was
        // recorded when this decoder was built.
        for (index, slice) in plan.slices.iter().enumerate().skip(1) {
            self.cur_slice_idx = slice_number(index);
            self.record_slice_filter_parameters(slice.hdr);
        }
        // The row decoders mark their blocks in this decoder's maps.
        self.split_maps_outdated();
        self.split_owner_map_outdated();

        // With one slice, rows tell their slice as the rows of the
        // single-segment wavefront do: every block decoded so far is in it.
        let several_slices = plan.slices.len() > 1;
        let result = crate::wpp::run_wavefront(self, &plan.rows, pool, &|row, ry| {
            let index = plan.slice_of_row[ry];
            let slice = &plan.slices[index];
            row.cur_slice_idx = slice_number(index);
            row.own_ctbs = several_slices.then_some(slice.ctbs);
            row.enter_independent_slice(slice.hdr)
        });

        if several_slices {
            // The first slice leaves the owner of its blocks implicit, as it
            // does in the serial decoder until a second slice begins.
            promote_first_slice_owners(self.decoded.whole(), self.slice_idx.whole_mut());
        }
        result?;
        // Leave this decoder on the last slice, as the serial decoder is.
        if let Some(last) = plan.slices.last() {
            self.enter_independent_slice(last.hdr)?;
        }
        Ok(true)
    }

    /// The rows and slices of the picture, if its slice segments can be
    /// decoded as one wavefront.
    ///
    /// That needs a picture of intra slices only (the decoders sharing the
    /// picture's buffers do not carry inter state), without tiles, in which
    /// every segment begins a CTB row and has a sub-stream of its own for
    /// each row down to the next segment.
    fn plan_wavefront_over_segments<'a>(
        &self,
        segments: &'a [SliceSegment<'a>],
        pool: &ThreadPool,
    ) -> Option<WavefrontPlan<'a>> {
        let cols = self.ctb_cols;
        if pool.threads() <= 1
            || segments.len() < 2
            || !self.pps.entropy_coding_sync_enabled
            || self.tiles.is_some()
            // A row of one CTB has no second CTB to take contexts from.
            || cols < 2
            || self.deferred.is_some()
            || self.cur_slice_idx != 1
            || self.slice_type != SLICE_I
            || self.may_have_inter
            || self._curr_pic_ref_active
            || self.ctb_rows < MIN_ROWS
            || cols * self.ctb_rows < super::WAVEFRONT_MIN_CTBS
        {
            return None;
        }
        let total = cols * self.ctb_rows;
        let mut plan = WavefrontPlan {
            rows: Vec::with_capacity(self.ctb_rows),
            slice_of_row: Vec::with_capacity(self.ctb_rows),
            slices: Vec::new(),
        };
        for (index, segment) in segments.iter().enumerate() {
            // The segments are to cover the rows of the picture in order,
            // from the first row.
            let first = segment.hdr.slice_segment_address;
            if first != plan.rows.len() * cols || first >= total {
                return None;
            }
            let end = match segments.get(index + 1) {
                Some(next) => next.hdr.slice_segment_address,
                None => total,
            };
            if end <= first || end > total || end % cols != 0 {
                return None;
            }
            let row_count = (end - first) / cols;

            let begins_slice = !segment.hdr.dependent_slice_segment;
            if begins_slice {
                if segment.hdr.slice_type != SLICE_I {
                    return None;
                }
                if let Some(last) = plan.slices.last_mut() {
                    last.ctbs.1 = first;
                }
                plan.slices.push(WavefrontSlice {
                    hdr: segment.hdr,
                    ctbs: (first, total),
                });
            }
            // A picture cannot begin with a dependent segment.
            let slice = plan.slices.len().checked_sub(1)?;

            // One sub-stream for each row. A segment of one row needs no entry
            // points; one that has more of them than rows (as an encoder may
            // write that lists the rows of the whole slice in its first
            // segment) is decoded from the first ones, as the serial decoder
            // does.
            let single = [0usize];
            let starts: &[usize] = if segment.sub_starts.is_empty() {
                &single
            } else {
                &segment.sub_starts
            };
            let starts = starts.get(..row_count)?;
            for (row, &start) in starts.iter().enumerate() {
                let end = starts.get(row + 1).copied().unwrap_or(segment.cabac.len());
                // The engine needs two bytes to start.
                let cabac = segment
                    .cabac
                    .get(start..end)
                    .filter(|cabac| cabac.len() >= 2)?;
                plan.rows.push(WavefrontRow {
                    cabac,
                    follows_row_above: !(begins_slice && row == 0),
                    checks_end_of_substream: segment.sub_starts.is_empty(),
                });
                plan.slice_of_row.push(slice);
            }
        }
        (plan.rows.len() == self.ctb_rows && plan.slices.len() < usize::from(u16::MAX))
            .then_some(plan)
    }
}
