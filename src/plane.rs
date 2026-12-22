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

//! Storage of one picture buffer: a sample plane or a per-block map.
//!
//! The decoder of a picture owns its buffers ([`Plane::Owned`]). While a
//! picture is decoded on several threads, each worker decoder holds views
//! ([`Plane::Shared`]) of the same buffers instead.

use std::marker::PhantomData;
use std::ops::{Index, IndexMut, Range};

pub(crate) enum Plane<T> {
    Owned(Vec<T>),
    /// `(ptr, len)` viewing a buffer owned by the decoder of the picture. The
    /// pointer is valid for `len` elements for as long as the workers run.
    Shared(*mut T, usize),
}

// SAFETY: a `Shared` plane may go to a worker thread because every thread
// touches only elements no other thread is writing (see the module docs), and
// borrows no more than it touches. `T: Send` lets the elements move.
unsafe impl<T: Send> Send for Plane<T> {}

impl<T> Plane<T> {
    #[inline]
    pub(crate) fn owned(v: Vec<T>) -> Self {
        Plane::Owned(v)
    }

    /// Construct a view of a buffer shared with other threads.
    ///
    /// # Safety
    /// `ptr` must be valid for `len` `T`s for as long as the plane is used,
    /// and its holder must index only elements that no other thread writes
    /// meanwhile, and write only elements that no other thread reads.
    #[inline]
    pub(crate) unsafe fn shared(ptr: *mut T, len: usize) -> Self {
        Plane::Shared(ptr, len)
    }

    /// Take the owned `Vec`, replacing `self` with an empty owned plane. Panics
    /// if the plane is a `Shared` view (which must never happen after the
    /// wavefront reclaims ownership before the serial filter stages).
    #[inline]
    pub(crate) fn take_vec(&mut self) -> Vec<T> {
        match std::mem::replace(self, Plane::Owned(Vec::new())) {
            Plane::Owned(v) => v,
            Plane::Shared(..) => panic!("take_vec on a Shared plane"),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Plane::Owned(v) => v.len(),
            Plane::Shared(_, len) => *len,
        }
    }

    /// Pointer to the first element, for building shared views of the buffer.
    /// No reference to the elements is made on the way.
    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        match self {
            Plane::Owned(v) => v.as_mut_ptr(),
            Plane::Shared(ptr, _) => *ptr,
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const T {
        match self {
            Plane::Owned(v) => v.as_ptr(),
            Plane::Shared(ptr, _) => *ptr,
        }
    }

    /// The whole buffer. Only the decoder that owns the buffer may ask for
    /// it; a worker's view panics, since the reference would cover what the
    /// other workers are writing.
    #[inline]
    pub(crate) fn whole(&self) -> &[T] {
        match self {
            Plane::Owned(v) => v.as_slice(),
            Plane::Shared(..) => panic!("whole buffer of a shared plane"),
        }
    }

    /// As [`Plane::whole`], for writing.
    #[inline]
    pub(crate) fn whole_mut(&mut self) -> &mut [T] {
        match self {
            Plane::Owned(v) => v.as_mut_slice(),
            Plane::Shared(..) => panic!("whole buffer of a shared plane"),
        }
    }

    /// The element at `index`, or `None` beyond the end.
    #[inline]
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        // SAFETY: the index is in bounds, and by the contract of `shared` no
        // other thread writes the element while its holder reads it.
        (index < self.len()).then(|| unsafe { &*self.as_ptr().add(index) })
    }

    /// As [`Plane::get`], for writing.
    #[inline]
    pub(crate) fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        // SAFETY: as in `get`; no other thread reads or writes the element.
        (index < self.len()).then(|| unsafe { &mut *self.as_mut_ptr().add(index) })
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn out_of_bounds(start: usize, end: usize, len: usize) -> ! {
    panic!("plane range {start}..{end} out of bounds for length {len}")
}

impl<T> Index<usize> for Plane<T> {
    type Output = T;
    #[inline]
    #[track_caller]
    fn index(&self, index: usize) -> &T {
        match self.get(index) {
            Some(element) => element,
            None => out_of_bounds(index, index.wrapping_add(1), self.len()),
        }
    }
}

impl<T> IndexMut<usize> for Plane<T> {
    #[inline]
    #[track_caller]
    fn index_mut(&mut self, index: usize) -> &mut T {
        let len = self.len();
        match self.get_mut(index) {
            Some(element) => element,
            None => out_of_bounds(index, index.wrapping_add(1), len),
        }
    }
}

/// A run of elements. On a shared plane the run must lie within what the
/// contract of [`Plane::shared`] lets the holder read.
impl<T> Index<Range<usize>> for Plane<T> {
    type Output = [T];
    #[inline]
    #[track_caller]
    fn index(&self, range: Range<usize>) -> &[T] {
        if range.start > range.end || range.end > self.len() {
            out_of_bounds(range.start, range.end, self.len());
        }
        // SAFETY: the range is in bounds, and by the contract of `shared` no
        // other thread writes these elements while their holder reads them.
        unsafe { std::slice::from_raw_parts(self.as_ptr().add(range.start), range.len()) }
    }
}

/// As the shared range, for writing: no other thread may touch the run.
impl<T> IndexMut<Range<usize>> for Plane<T> {
    #[inline]
    #[track_caller]
    fn index_mut(&mut self, range: Range<usize>) -> &mut [T] {
        if range.start > range.end || range.end > self.len() {
            out_of_bounds(range.start, range.end, self.len());
        }
        // SAFETY: as for the shared range; no other thread reads or writes
        // these elements meanwhile.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr().add(range.start), range.len()) }
    }
}

impl<T> Plane<T> {
    /// The `width`×`height` block whose first element is at `(x0, y0)` of a
    /// plane laid out in rows of `stride`, for writing; `None` if the plane
    /// does not hold all of it. On a shared plane the block must lie within
    /// what the contract of [`Plane::shared`] lets the holder write.
    #[inline]
    pub(crate) fn block_mut(
        &mut self,
        stride: usize,
        (x0, y0): (usize, usize),
        (width, height): (usize, usize),
    ) -> Option<BlockMut<'_, T>> {
        if width == 0 || height == 0 || x0.checked_add(width)? > stride {
            return None;
        }
        let first = y0.checked_mul(stride)?.checked_add(x0)?;
        let end = (height - 1)
            .checked_mul(stride)?
            .checked_add(first)?
            .checked_add(width)?;
        if end > self.len() {
            return None;
        }
        Some(BlockMut {
            // SAFETY: `first` is within the buffer.
            first: unsafe { self.as_mut_ptr().add(first) },
            stride,
            width,
            height,
            _plane: PhantomData,
        })
    }
}

/// A rectangular block of a plane, for writing. It is handed out one row at a
/// time, so that nothing of the plane outside the block is borrowed: the
/// samples between two rows of the block belong to other blocks, which
/// another thread may be decoding.
pub(crate) struct BlockMut<'a, T> {
    first: *mut T,
    stride: usize,
    width: usize,
    height: usize,
    _plane: PhantomData<&'a mut [T]>,
}

impl<'a, T> BlockMut<'a, T> {
    /// The block of `width`×`height` at the start of `samples`, which are
    /// laid out in rows of `stride`; `None` if they do not hold all of it.
    #[cfg(test)]
    pub(crate) fn of_slice(
        samples: &'a mut [T],
        stride: usize,
        (width, height): (usize, usize),
    ) -> Option<Self> {
        if width == 0 || height == 0 || width > stride {
            return None;
        }
        let end = (height - 1).checked_mul(stride)?.checked_add(width)?;
        if end > samples.len() {
            return None;
        }
        Some(BlockMut {
            first: samples.as_mut_ptr(),
            stride,
            width,
            height,
            _plane: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        self.height
    }

    /// The rows of the block from the top, each `width` long.
    #[inline]
    pub(crate) fn rows(&mut self) -> BlockRows<'_, T> {
        BlockRows {
            next: self.first,
            stride: self.stride,
            width: self.width,
            left: self.height,
            _block: PhantomData,
        }
    }
}

/// Iterator over the rows of a [`BlockMut`].
pub(crate) struct BlockRows<'a, T> {
    next: *mut T,
    stride: usize,
    width: usize,
    left: usize,
    _block: PhantomData<&'a mut [T]>,
}

impl<'a, T> Iterator for BlockRows<'a, T> {
    type Item = &'a mut [T];

    #[inline]
    fn next(&mut self) -> Option<&'a mut [T]> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        // SAFETY: the block was checked to lie within its buffer when it was
        // made, so this row does; rows do not overlap, as `width <= stride`,
        // and the block is borrowed for as long as any of them lives.
        let row = unsafe { std::slice::from_raw_parts_mut(self.next, self.width) };
        // The pointer one row on is not used past the last row.
        self.next = self.next.wrapping_add(self.stride);
        Some(row)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl<T> ExactSizeIterator for BlockRows<'_, T> {}

impl<T> Default for Plane<T> {
    fn default() -> Self {
        Plane::Owned(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4×3 plane holding 0..12, owned and as a shared view of the same.
    fn planes(backing: &mut Vec<u16>) -> [Plane<u16>; 2] {
        *backing = (0..12).collect();
        // SAFETY: the buffer outlives the view, and the test is one thread.
        let shared = unsafe { Plane::shared(backing.as_mut_ptr(), backing.len()) };
        [Plane::owned((0..12).collect()), shared]
    }

    #[test]
    fn elements_and_ranges_index_alike_owned_and_shared() {
        let mut backing = Vec::new();
        for mut plane in planes(&mut backing) {
            assert_eq!(plane.len(), 12);
            assert_eq!(plane[5], 5);
            assert_eq!(plane.get(11), Some(&11));
            assert_eq!(plane.get(12), None);
            assert_eq!(plane[4..8], [4, 5, 6, 7]);
            assert!(plane[12..12].is_empty());
            plane[5] = 50;
            *plane.get_mut(6).unwrap() = 60;
            plane[8..10].fill(9);
            assert_eq!(plane[4..12], [4, 50, 60, 7, 9, 9, 10, 11]);
            assert!(plane.get_mut(12).is_none());
        }
        // The writes through the shared view went to its buffer.
        assert_eq!(backing[4..12], [4, 50, 60, 7, 9, 9, 10, 11]);
    }

    #[test]
    fn indexing_past_the_end_panics() {
        let mut backing = Vec::new();
        for (i, plane) in planes(&mut backing).into_iter().enumerate() {
            let plane = std::panic::AssertUnwindSafe(plane);
            assert!(std::panic::catch_unwind(|| plane[12]).is_err(), "plane {i}");
            assert!(
                std::panic::catch_unwind(|| plane[8..13].len()).is_err(),
                "plane {i}"
            );
            #[allow(clippy::reversed_empty_ranges)]
            let reversed = std::panic::catch_unwind(|| plane[5..4].len());
            assert!(reversed.is_err(), "plane {i}");
        }
    }

    #[test]
    fn only_an_owned_plane_gives_the_whole_buffer() {
        let mut backing = Vec::new();
        let [mut owned, shared] = planes(&mut backing);
        assert_eq!(owned.whole().len(), 12);
        owned.whole_mut()[0] = 7;
        assert_eq!(owned.take_vec()[0], 7);
        let shared = std::panic::AssertUnwindSafe(shared);
        assert!(std::panic::catch_unwind(|| shared.whole().len()).is_err());
    }

    #[test]
    fn a_block_gives_its_rows_and_nothing_else() {
        let mut backing = Vec::new();
        for mut plane in planes(&mut backing) {
            {
                let mut block = plane.block_mut(4, (1, 1), (2, 2)).unwrap();
                assert_eq!((block.width(), block.height()), (2, 2));
                assert_eq!(block.rows().len(), 2);
                for row in block.rows() {
                    assert_eq!(row.len(), 2);
                    row.fill(99);
                }
            }
            assert_eq!(plane[0..12], [0, 1, 2, 3, 4, 99, 99, 7, 8, 99, 99, 11]);
            // The last block that fits, and those that do not.
            assert!(plane.block_mut(4, (2, 1), (2, 2)).is_some());
            assert!(plane.block_mut(4, (3, 1), (2, 2)).is_none());
            assert!(plane.block_mut(4, (2, 2), (2, 2)).is_none());
            assert!(plane.block_mut(4, (0, 0), (0, 2)).is_none());
            assert!(plane.block_mut(4, (0, 0), (2, 0)).is_none());
            assert!(plane.block_mut(4, (0, usize::MAX), (2, 2)).is_none());
        }
    }

    #[test]
    fn a_block_of_a_slice_checks_its_extent() {
        let mut samples = [0u16; 10];
        assert!(BlockMut::of_slice(&mut samples, 4, (2, 3)).is_some());
        assert!(BlockMut::of_slice(&mut samples, 4, (3, 3)).is_none());
        assert!(BlockMut::of_slice(&mut samples, 4, (5, 1)).is_none());
        let mut block = BlockMut::of_slice(&mut samples, 4, (2, 3)).unwrap();
        for (y, row) in block.rows().enumerate() {
            row.fill(y as u16 + 1);
        }
        assert_eq!(samples, [1, 1, 0, 0, 2, 2, 0, 0, 3, 3]);
    }
}
