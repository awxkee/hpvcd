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

use std::any::Any;
use std::collections::VecDeque;
use std::ops::{Deref, DerefMut, Range};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// A buffer whose disjoint regions are lent to several threads at once.
///
/// A region is made from a pointer to the elements taken once, in `new`. The
/// threads borrowing different regions then share no reference at all: not
/// to the elements, and not to the vector that owns them either.
///
/// The regions lent out at any one time are recorded, and a borrow that
/// overlaps one of them panics, in every build. That costs a lock for each
/// borrow, which is one band of a picture, not one sample.
pub(crate) struct DisjointMut<T> {
    /// Owns the elements. Not touched between `new` and `into_inner`.
    buf: Vec<T>,
    /// `buf`'s elements; moving `buf` leaves them where they are.
    ptr: *mut T,
    len: usize,
    /// The regions lent out now.
    borrows: Mutex<Vec<Range<usize>>>,
}

// SAFETY: the pointer is to elements the wrapper owns, and `slice_mut` hands
// out regions of them only while they overlap no other region lent out, so
// threads never share an element.
unsafe impl<T: Send> Sync for DisjointMut<T> {}
unsafe impl<T: Send> Send for DisjointMut<T> {}

impl<T> DisjointMut<T> {
    pub(crate) fn new(mut v: Vec<T>) -> Self {
        DisjointMut {
            ptr: v.as_mut_ptr(),
            len: v.len(),
            buf: v,
            borrows: Mutex::new(Vec::new()),
        }
    }

    /// Number of elements in the underlying buffer.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Borrow `range` as `&mut [T]`, until the guard is dropped.
    ///
    /// # Panics
    ///
    /// If `range` is out of bounds, or overlaps a region that is lent out.
    pub(crate) fn slice_mut(&self, range: Range<usize>) -> DisjointMutGuard<'_, T> {
        assert!(
            range.end <= self.len && range.start <= range.end,
            "DisjointMut::slice_mut range {range:?} out of bounds (len {})",
            self.len
        );

        // Determine overlap while holding the lock, but drop the guard
        // *before* asserting so a panic never poisons the mutex (which would
        // in turn make the guard's `Drop` panic during unwinding).
        let conflict = {
            let mut live = self.borrows.lock().unwrap_or_else(|p| p.into_inner());
            let clash = live
                .iter()
                .find(|other| range.start < other.end && other.start < range.end)
                .cloned();
            if clash.is_none() {
                live.push(range.clone());
            }
            clash
        };
        if let Some(live) = conflict {
            panic!("DisjointMut: overlapping borrow {range:?} vs live {live:?}");
        }

        // SAFETY: `range` was checked above to be in bounds and to overlap no
        // region lent out, and it stays recorded until the guard is dropped,
        // so this `&mut` uniquely owns its region. Nothing else of the buffer
        // is borrowed.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(self.ptr.add(range.start), range.end - range.start)
        };
        DisjointMutGuard {
            slice,
            parent: self,
            range,
        }
    }

    /// Consume the wrapper and return the underlying buffer.
    pub(crate) fn into_inner(self) -> Vec<T> {
        self.buf
    }
}

/// RAII guard for a borrowed region of a [`DisjointMut`].
pub(crate) struct DisjointMutGuard<'a, T> {
    slice: &'a mut [T],
    parent: &'a DisjointMut<T>,
    range: Range<usize>,
}

impl<T> Deref for DisjointMutGuard<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.slice
    }
}

impl<T> DerefMut for DisjointMutGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.slice
    }
}

impl<T> Drop for DisjointMutGuard<'_, T> {
    fn drop(&mut self) {
        // Recover from poisoning: even if another borrow panicked, we must not
        // panic again here (that would abort the process during unwinding).
        let mut live = self
            .parent
            .borrows
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = live.iter().position(|r| *r == self.range) {
            live.swap_remove(pos);
        }
    }
}

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Monotonic progress counter: waiters spin briefly, then park on a condvar.
/// `publish` only touches the lock when someone is actually parked.
pub(crate) struct ProgressGate {
    v: AtomicUsize,
    waiters: AtomicUsize,
    lock: Mutex<()>,
    cvar: Condvar,
}

impl ProgressGate {
    pub(crate) fn new() -> Self {
        ProgressGate {
            v: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }

    /// Publish a new (monotonically increasing) value.
    pub(crate) fn publish(&self, x: usize) {
        // SeqCst store/loads make the sleep-vs-publish handshake race-free.
        self.v.store(x, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
            self.cvar.notify_all();
        }
    }

    /// Block until the published value reaches `x`.
    pub(crate) fn wait_at_least(&self, x: usize) {
        for _ in 0..512 {
            if self.v.load(Ordering::Acquire) >= x {
                return;
            }
            std::hint::spin_loop();
        }
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let mut g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        while self.v.load(Ordering::SeqCst) < x {
            g = self.cvar.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        drop(g);
        self.waiters.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Deque {
    jobs: Mutex<VecDeque<Job>>,
}

impl Deque {
    fn new() -> Self {
        Deque {
            jobs: Mutex::new(VecDeque::new()),
        }
    }
    fn push(&self, job: Job) {
        self.jobs.lock().unwrap().push_back(job);
    }
    fn pop(&self) -> Option<Job> {
        self.jobs.lock().unwrap().pop_back()
    }
    fn steal(&self) -> Option<Job> {
        self.jobs.lock().unwrap().pop_front()
    }
}

/// Shared state every worker sees.
struct Shared {
    deques: Vec<Deque>,
    /// Overflow / external submissions land here and are drained by any worker.
    injector: Mutex<VecDeque<Job>>,
    /// Number of jobs sitting in queues (not yet picked up); workers sleep on 0.
    queued: AtomicUsize,
    /// Signaled when new work arrives. A job that completes signals nobody
    /// here: the scope it belongs to has a condition variable of its own, and
    /// waking the idle workers at that point only had them contend for `lock`.
    cvar: Condvar,
    /// Paired with `cvar`; guards the "there might be work / progress" signal.
    lock: Mutex<()>,
    shutdown: AtomicBool,
}

impl Shared {
    /// Try to obtain one job: own deque first, then steal round-robin, then the
    /// injector. `me` is the calling worker's index (or `deques.len()` for the
    /// external submitter, which owns no deque).
    fn find_job(&self, me: usize) -> Option<Job> {
        let job = self.find_job_inner(me);
        if job.is_some() {
            self.queued.fetch_sub(1, Ordering::Relaxed);
        }
        job
    }

    fn find_job_inner(&self, me: usize) -> Option<Job> {
        if let Some(d) = self.deques.get(me)
            && let Some(j) = d.pop()
        {
            return Some(j);
        }
        let n = self.deques.len();
        for off in 1..=n {
            let victim = (me + off) % n;
            if victim == me {
                continue;
            }
            if let Some(j) = self.deques[victim].steal() {
                return Some(j);
            }
        }
        self.injector.lock().unwrap().pop_front()
    }

    fn notify_one_job(&self) {
        let _g = self.lock.lock().unwrap();
        self.cvar.notify_one();
    }

    fn notify_all_workers(&self) {
        let _g = self.lock.lock().unwrap();
        self.cvar.notify_all();
    }
}

/// `false` where the platform cannot start threads: WebAssembly built without
/// the `atomics` target feature (the usual browser / Web Worker build), where
/// `std::thread::spawn` always fails.
const CAN_SPAWN_THREADS: bool = !cfg!(all(target_family = "wasm", not(target_feature = "atomics")));

/// A persistent work-stealing thread pool.
pub(crate) struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Degree of parallelism reported to callers. Equals `workers.len()`,
    /// except on platforms without threads, where it is 1 with no workers.
    threads: usize,
    round_robin: AtomicUsize,
}

impl ThreadPool {
    /// Build a pool with `threads` workers (clamped to at least 1).
    ///
    /// On a platform without threads no worker is started and the pool reports
    /// a single thread, whatever was asked for: callers then take their serial
    /// paths, and any job that is still submitted runs on the thread waiting in
    /// [`ThreadPool::scope`], which drains the queues itself.
    pub(crate) fn new(threads: usize) -> Self {
        let threads = if CAN_SPAWN_THREADS { threads.max(1) } else { 1 };
        let mut deques = Vec::with_capacity(threads);
        for _ in 0..threads {
            deques.push(Deque::new());
        }
        let shared = Arc::new(Shared {
            deques,
            injector: Mutex::new(VecDeque::new()),
            queued: AtomicUsize::new(0),
            cvar: Condvar::new(),
            lock: Mutex::new(()),
            shutdown: AtomicBool::new(false),
        });

        let worker_count = if CAN_SPAWN_THREADS { threads } else { 0 };
        let mut workers = Vec::with_capacity(worker_count);
        for id in 0..worker_count {
            let shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("hpvcd-worker-{}", id))
                .spawn(move || worker_loop(shared, id))
                .expect("spawn worker thread");
            workers.push(handle);
        }

        ThreadPool {
            shared,
            workers,
            threads,
            round_robin: AtomicUsize::new(0),
        }
    }

    pub(crate) fn with_available_parallelism() -> Self {
        let n = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        ThreadPool::new(n)
    }

    /// Number of worker threads (1 on a platform without threads).
    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// Submit a `'static` job onto the least-recently-fed worker's deque.
    fn submit(&self, job: Job) {
        self.shared.queued.fetch_add(1, Ordering::Relaxed);
        let n = self.shared.deques.len();
        let idx = self.round_robin.fetch_add(1, Ordering::Relaxed) % n;
        self.shared.deques[idx].push(job);
        self.shared.notify_one_job();
    }

    /// Run `f` with a [`Scope`] that can spawn jobs borrowing stack data. All
    /// spawned jobs are guaranteed to finish before this returns. The calling
    /// thread also helps drain work while waiting, so it never blocks idly.
    pub(crate) fn scope<'scope, F, R>(&'scope self, f: F) -> R
    where
        F: FnOnce(&Scope<'scope>) -> R,
    {
        let scope = Scope {
            pool: self,
            state: Mutex::new(ScopeState {
                outstanding: 0,
                panic: None,
            }),
            done: Condvar::new(),
        };
        // A panic while building the scope must not let already-submitted jobs
        // outlive their borrowed data. Join them first, then resume that panic.
        let result = catch_unwind(AssertUnwindSafe(|| f(&scope)));
        let worker_panic = scope.wait();
        match result {
            Ok(value) => {
                if let Some(payload) = worker_panic {
                    resume_unwind(payload);
                }
                value
            }
            Err(payload) => resume_unwind(payload),
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.notify_all_workers();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn worker_loop(shared: Arc<Shared>, id: usize) {
    loop {
        if let Some(job) = shared.find_job(id) {
            job();
            continue;
        }
        if shared.shutdown.load(Ordering::SeqCst) {
            // Drain anything that raced in before shutting down.
            if let Some(job) = shared.find_job(id) {
                job();
                continue;
            }
            break;
        }
        // Nothing to do: park until notified.
        let guard = shared.lock.lock().unwrap();
        if shared.shutdown.load(Ordering::SeqCst) {
            break;
        }
        // Re-check for work before sleeping to avoid a lost-wakeup race.
        let has_work = shared.queued.load(Ordering::Acquire) > 0;
        if has_work {
            drop(guard);
            continue;
        }
        let _unused = shared.cvar.wait(guard).unwrap();
    }
}

/// A scope tied to a [`ThreadPool`]. Jobs spawned via [`Scope::spawn`] may
/// borrow data living at least as long as `'scope`; [`ThreadPool::scope`]
/// guarantees they all complete before the borrow ends.
pub(crate) struct Scope<'scope> {
    pool: &'scope ThreadPool,
    state: Mutex<ScopeState>,
    done: Condvar,
}

struct ScopeState {
    outstanding: usize,
    /// First worker panic wins. The scope still joins all remaining jobs before
    /// resuming it on the thread that called [`ThreadPool::scope`].
    panic: Option<Box<dyn Any + Send + 'static>>,
}

impl<'scope> Scope<'scope> {
    /// Spawn a job that may borrow `'scope` data.
    pub(crate) fn spawn<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .outstanding += 1;

        // The scope out-lives every job (we join in `wait` before returning),
        // so widening the job lifetime to 'static for storage on the shared
        // queues is sound. `scope_ptr` lets the job signal completion.
        let scope_ptr: *const Scope<'scope> = self;
        let scope_addr = scope_ptr as usize;

        let job: Box<dyn FnOnce() + Send + 'scope> = Box::new(move || {
            // A worker must survive user-code panics long enough to publish
            // completion. The payload is propagated by `scope` after all jobs
            // using borrowed data have been joined.
            let result = catch_unwind(AssertUnwindSafe(f));
            // SAFETY: `wait` has not returned yet — it only returns after
            // observing `outstanding == 0` *while holding the lock*, and this
            // job still holds that lock across the decrement + notify below, so
            // `*scope_ptr` is a live, valid `Scope` for the whole critical
            // section. Crucially, once we release the lock at zero, `wait` may
            // return and the `Scope` may be destroyed — so we must not touch
            // `scope` after the `MutexGuard` is dropped.
            let scope = unsafe { &*(scope_addr as *const Scope<'scope>) };
            let mut state = scope.state.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(payload) = result
                && state.panic.is_none()
            {
                state.panic = Some(payload);
            }
            state.outstanding -= 1;
            if state.outstanding == 0 {
                // Notify while still holding the lock; `wait` re-checks the
                // count under the same lock, so it cannot have returned yet.
                scope.done.notify_all();
            }
            // `state` (the guard) drops here, ending all access to `scope`.
        });

        // SAFETY: transmute the job's lifetime to 'static for queue storage.
        // Soundness is upheld by `Scope::wait`, which blocks until every job
        // has run, so no job outlives the borrowed `'scope` data.
        let job: Job = unsafe {
            std::mem::transmute::<
                Box<dyn FnOnce() + Send + 'scope>,
                Box<dyn FnOnce() + Send + 'static>,
            >(job)
        };
        self.pool.submit(job);
    }

    /// Block until all spawned jobs finish. The calling thread helps by draining
    /// jobs itself (using the external-submitter index) so it is never idle
    /// while work remains.
    fn wait(&self) -> Option<Box<dyn Any + Send + 'static>> {
        let external = self.pool.shared.deques.len();
        loop {
            // Help drain outstanding work without holding the lock, so workers
            // and the waiter make progress in parallel.
            if let Some(job) = self.pool.shared.find_job(external) {
                job();
                continue;
            }
            // No stealable job right now. Decide whether to return or block,
            // under the lock. Returning only while holding the lock at zero
            // guarantees no job is still mid-notify on this `Scope`: a job's
            // final decrement+notify happens under this same lock, so if we
            // observe zero here, every job has already released the lock and
            // will not touch `self` again. This is what prevents the
            // stack-use-after-scope when `wait` returns and `self` is dropped.
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.outstanding == 0 {
                return state.panic.take();
            }
            // Some jobs are still running on other workers. Block until one
            // signals completion, then retry stealing.
            let _unused = self.done.wait(state).unwrap_or_else(|p| p.into_inner());
        }
    }
}

/// Run `body(i)` for every `i` in `0..count`, distributing indices across the
/// pool and joining before returning. `body` may borrow stack data.
/// Luma samples a picture should have for each thread that filters it.
///
/// A deblocking or SAO pass over a band of a small picture is so short that
/// waking a thread for it costs more than the thread takes off the pass.
/// Measured on 12 CPUs with a pool of 12: the filters of an 832x480 picture
/// were fastest on 3 to 6 threads, making the whole decode up to 7% faster
/// than on all 12, and those of 1280x720 on 6 to 8, up to 6% faster.
const LUMA_SAMPLES_PER_FILTER_WORKER: usize = 1 << 17;

/// How many threads are worth putting to the loop filters of one picture of
/// `luma_samples`, counting the thread that asks: at least two, and at most
/// that thread and every thread of `pool`.
pub(crate) fn filter_workers(pool: &ThreadPool, luma_samples: usize) -> usize {
    luma_samples
        .div_ceil(LUMA_SAMPLES_PER_FILTER_WORKER)
        .max(2)
        .min(pool.threads() + 1)
}

/// Run `body` for every index below `count` on at most `width` threads, the
/// calling one among them.
///
/// Each takes its indices from a shared counter, so the pool wakes one thread
/// fewer than `width`, however many indices there are.
pub(crate) fn parallel_for_width<F>(pool: &ThreadPool, width: usize, count: usize, body: F)
where
    F: Fn(usize) + Send + Sync,
{
    let runners = width.min(count);
    if runners <= 1 || pool.threads() == 1 {
        for i in 0..count {
            body(i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    let run = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            body(i);
        }
    };
    pool.scope(|s| {
        for _ in 1..runners {
            s.spawn(run);
        }
        run();
    });
}

pub(crate) fn parallel_for<F>(pool: &ThreadPool, count: usize, body: F)
where
    F: Fn(usize) + Send + Sync,
{
    if count == 0 {
        return;
    }
    if count == 1 || pool.threads() == 1 {
        for i in 0..count {
            body(i);
        }
        return;
    }
    let body = &body;
    pool.scope(|s| {
        for i in 0..count {
            s.spawn(move || body(i));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_regions_write_independently() {
        let dm = DisjointMut::new(vec![0u32; 8]);
        {
            let mut a = dm.slice_mut(0..4);
            let mut b = dm.slice_mut(4..8);
            for (i, x) in a.iter_mut().enumerate() {
                *x = i as u32;
            }
            for (i, x) in b.iter_mut().enumerate() {
                *x = 100 + i as u32;
            }
        }
        assert_eq!(dm.into_inner(), vec![0, 1, 2, 3, 100, 101, 102, 103]);
    }

    #[test]
    #[should_panic(expected = "overlapping borrow")]
    fn overlapping_borrow_panics() {
        let dm = DisjointMut::new(vec![0u8; 8]);
        let _a = dm.slice_mut(0..5);
        let _b = dm.slice_mut(3..8); // overlaps [3,5)
    }

    #[test]
    fn a_region_can_be_borrowed_again_once_its_guard_is_dropped() {
        let dm = DisjointMut::new(vec![0u8; 8]);
        dm.slice_mut(0..5).fill(1);
        dm.slice_mut(3..8).fill(2);
        assert_eq!(dm.into_inner(), vec![1, 1, 1, 2, 2, 2, 2, 2]);
    }

    #[test]
    fn pool_parallel_for_disjoint_write() {
        let pool = ThreadPool::new(4);
        let dm = DisjointMut::new(vec![0usize; 16]);
        parallel_for(&pool, 4, |tile| {
            let mut region = dm.slice_mut(tile * 4..tile * 4 + 4);
            for (i, x) in region.iter_mut().enumerate() {
                *x = tile * 4 + i;
            }
        });
        let out = dm.into_inner();
        assert_eq!(out, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn pool_reused_across_scopes() {
        let pool = ThreadPool::new(3);
        let sum = AtomicUsize::new(0);
        for _ in 0..5 {
            parallel_for(&pool, 10, |i| {
                sum.fetch_add(i, Ordering::Relaxed);
            });
        }
        assert_eq!(sum.load(Ordering::Relaxed), 45 * 5);
    }

    #[test]
    fn worker_panic_is_propagated_after_all_jobs_finish() {
        let pool = ThreadPool::new(3);
        let completed = AtomicUsize::new(0);
        let panic = catch_unwind(AssertUnwindSafe(|| {
            parallel_for(&pool, 16, |i| {
                if i == 7 {
                    panic!("worker boom");
                }
                completed.fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(panic.is_err());
        assert_eq!(completed.load(Ordering::Relaxed), 15);

        // Caught worker panics must not kill pool threads or poison later work.
        parallel_for(&pool, 8, |_| {
            completed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(completed.load(Ordering::Relaxed), 23);
    }

    #[test]
    fn scope_body_panic_still_joins_borrowing_jobs() {
        let pool = ThreadPool::new(3);
        let completed = AtomicUsize::new(0);
        let panic = catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|scope| {
                for _ in 0..16 {
                    scope.spawn(|| {
                        completed.fetch_add(1, Ordering::Relaxed);
                    });
                }
                panic!("scope body boom");
            });
        }));
        assert!(panic.is_err());
        assert_eq!(completed.load(Ordering::Relaxed), 16);
    }
}
