//! Automatic multithreading: byte-range splitting of the kernel row
//! operation across a small, lazily created pool of parked worker threads
//! (PLAN.md Phase 3).
//!
//! Positions are independent in matrix Reed-Solomon, so a row operation over
//! `len` bytes can be computed as the same operation over any partition of
//! `[0, len)` — [`chunk_range`] produces contiguous chunks of at least
//! [`MIN_CHUNK`] bytes whose boundaries are 64-byte aligned (cache-line
//! disjoint, so no two workers ever store to the same line, and vector-store
//! alignment within a row is the same in every chunk).
//!
//! ## Thread-count heuristic ([`plan`])
//! The thread count is derived from the operation's estimated cost and
//! capped at `std::thread::available_parallelism` and the codec's
//! `max_threads`; operations below a measured threshold stay serial on the
//! caller thread (zero added latency for small shards — the 4 KB configs
//! must not regress; measured on the Arrow Lake reference box, the serial
//! path is unchanged at 174 ns / 4 KB encode).
//!
//! ## Why a persistent pool instead of `std::thread::scope`
//! Measured on the 24-core Arrow Lake reference box (see the Phase 3
//! report): spawn+join of a `thread::scope` with N-1 spawned threads costs
//! ~31 µs (N=2), ~45 µs (N=4), ~79 µs (N=8), ~227 µs (N=24) — the N=8 cost
//! alone exceeds the entire 65.6 µs default-mode budget of the 10+4 @ 1 MB
//! reconstruct benchmark. Dispatching the same chunk counts onto parked
//! workers costs ~7-10 µs total. Hence: a process-wide pool of
//! `available_parallelism() - 1` workers, created on the first parallel
//! operation, parked (`std::thread::park`) when idle.
//!
//! **Shutdown semantics:** pool threads are daemon-like — they live for the
//! rest of the process and are never joined (the same model as rayon's
//! global pool and Go's scheduler threads). They hold no locks while
//! parked, own only their (256 KiB) stacks, and consume no CPU once
//! parked (a worker with nothing to do spins for a bounded
//! [`SPIN_ROUNDS`] window — a few milliseconds, yielding its core to any
//! other runnable thread — watching for the next operation before it
//! parks), so process exit is benign whether workers
//! are parked or mid-spin. Under Miri the pool is not used at all (scoped
//! threads instead, see [`execute`]), so the suite stays leak-check clean.
//!
//! ## Soundness of the lifetime erasure (this module's `unsafe`)
//! [`execute`] hands workers a raw pointer to a caller-stack closure and
//! [`split_rows`] hands the closure raw pointers into the output
//! rows. Both are sound for the same reason `std::thread::scope` is: the
//! submitting call **does not return until every chunk has completed**
//! (`Job::pending == 0`), so no worker can observe either pointer after the
//! borrows it was derived from end. Chunk byte-ranges partition `[0, len)`
//! (debug-asserted), so the per-chunk `&mut` sub-slices reconstructed from
//! each output row's base pointer are disjoint, and the parent `&mut`
//! borrows are dormant for the whole parallel region.
#![allow(unsafe_code)] // lifetime-erased job/row pointers; contracts above

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread::{self, Thread};

use crate::kernels::{KernelKind, RowVec};

/// Minimum bytes of shard range per chunk. Keeps per-chunk kernel-call
/// overhead (pointer/operand table setup, one claim under the pool lock)
/// well under 1% of chunk work, and guarantees chunk boundaries can be
/// 64-byte aligned. Under Miri the floor drops to 128 bytes so the whole
/// splitter + pool protocol runs (with the scalar kernel) at Miri-friendly
/// sizes.
#[cfg(not(miri))]
pub(crate) const MIN_CHUNK: usize = 16 << 10;
#[cfg(miri)]
pub(crate) const MIN_CHUNK: usize = 128;

/// Cost-model bytes of work one additional thread must bring before it is
/// worth engaging. With the [`cost`] model below, 1 unit ≈ 1 byte streamed
/// at memory-ish speed ≈ 0.02 µs/KB serial on the reference box, so the
/// smallest parallel operation (2 threads at `2 × WORK_GRAIN`) is ~70 µs of
/// serial work — comfortably past the ~10 µs pool dispatch cost, while
/// every 4 KB-shard operation (≤ 40 KB of cost) stays serial by an order
/// of magnitude. Under Miri: tiny, so unit tests can exercise the parallel
/// paths.
#[cfg(not(miri))]
const WORK_GRAIN: usize = 2 << 20;
#[cfg(miri)]
const WORK_GRAIN: usize = 512;

/// Chunks handed out per planned thread (when the length allows): claim
/// order is dynamic (workers race on a cursor), so finer chunks let
/// early-waking workers absorb the stagger of late-waking ones instead of
/// leaving the tail latency to one straggler.
const CHUNKS_PER_THREAD: usize = 4;

/// Touched-bytes volume past which DRAM supplies an operation's rows (well
/// beyond any L3 this crate will meet soon), so the thread count is capped at
/// [`stream_threads`].
const STREAM_WS: usize = 64 << 20;

/// Floor of the thread cap for DRAM-supplied operations: enough threads to
/// nearly saturate the reference box's dual-channel DDR5.
const STREAM_THREADS: usize = 8;

/// Thread cap for an operation whose rows come from DRAM. Threads beyond the
/// point where memory bandwidth saturates only pay off when each byte also
/// carries a lot of arithmetic, so the cap grows with the GF products per
/// touched byte, `products / rows`. Measured on the Arrow Lake reference box
/// (24 cores), median ms:
///
/// | Shape | products/byte | 8 threads | 16 | 24 |
/// | --- | --- | --- | --- | --- |
/// | 4+2 @ 16 MB | 1.3 | 1.14 | 1.04 | 1.00 |
/// | 10+30 @ 4 MB | 7.5 | 4.00 | 4.06 | 4.09 |
/// | 50+20 @ 1 MB | 14 | 1.59 | 1.24 | 1.11 |
/// | 64+64 @ 1 MB | 32 | 5.59 | 3.95 | 3.37 |
/// | 128+128 @ 4 MB | 64 | 53.6 | 47.8 | 41.3 |
///
/// Narrow shapes gain at most ~12% from three times the cores, so they stay
/// at the floor and leave the rest of the machine free.
fn stream_threads(rows: usize, products: usize) -> usize {
    STREAM_THREADS.max(2 * products / rows)
}

/// Worker stack size. The largest frames belong to an FFT verify: 128 KiB of
/// scratch rows, a 32 KiB parity buffer and a few 4 KiB row tables. Untouched
/// stack pages cost only address space.
const WORKER_STACK: usize = 512 << 10;

/// `std::thread::available_parallelism`, resolved once (it is a syscall on
/// Linux). Under Miri: a fixed small value, because Miri reports one CPU by
/// default and the threading tests must be able to exercise real
/// multi-threaded execution (Miri-sized substitute, PLAN.md layer 6).
pub(crate) fn available_parallelism() -> usize {
    #[cfg(miri)]
    {
        4
    }
    #[cfg(not(miri))]
    {
        static CACHED: OnceLock<usize> = OnceLock::new();
        *CACHED.get_or_init(|| thread::available_parallelism().map_or(1, usize::from))
    }
}

/// A resolved parallel execution shape: how many threads participate
/// (including the caller) and how many chunks the byte range splits into.
/// `threads == 1` means "stay serial" (the caller runs the plain kernel
/// call; nothing here is touched).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) threads: usize,
    pub(crate) chunks: usize,
}

impl Plan {
    pub(crate) const SERIAL: Plan = Plan {
        threads: 1,
        chunks: 1,
    };
}

/// Cost model for one row operation over `rows` rows of `len` bytes:
/// `len × (rows + products/4)` — the touched bytes plus the compute term
/// (`products` GF products per byte position, each measured ~4× cheaper than
/// a streamed byte on the reference box: 4+2 @ 16 MB runs ~43 GB/s of touched
/// bytes while 50+20 encode runs ~188 GB/s of product bytes).
fn cost(rows: usize, products: usize, len: usize) -> usize {
    len.saturating_mul(rows + products / 4)
}

/// Decides the execution shape for a row operation touching `rows` rows of
/// `len` bytes, with `products` GF products per byte position (inputs ×
/// outputs for the matrix, `KernelKind::fft_products` for the FFT), under the codec's thread cap. Serial whenever the
/// cap or the length (fewer than two [`MIN_CHUNK`] chunks) or the cost
/// model (fewer than two [`WORK_GRAIN`] grains) says a second thread does
/// not pay for itself.
pub(crate) fn plan(rows: usize, products: usize, len: usize, max_threads: usize) -> Plan {
    if max_threads <= 1 {
        return Plan::SERIAL;
    }
    let max_chunks = len / MIN_CHUNK;
    if max_chunks <= 1 {
        return Plan::SERIAL;
    }
    let by_work = cost(rows, products, len) / WORK_GRAIN;
    if by_work <= 1 {
        return Plan::SERIAL;
    }
    let touched = rows.saturating_mul(len);
    let stream_cap = if touched >= STREAM_WS {
        stream_threads(rows, products)
    } else {
        usize::MAX
    };
    let threads = by_work
        .min(max_threads)
        .min(available_parallelism())
        .min(max_chunks)
        .min(stream_cap);
    if threads <= 1 {
        return Plan::SERIAL;
    }
    let chunks = max_chunks.min(threads * CHUNKS_PER_THREAD);
    Plan { threads, chunks }
}

/// The byte range `[start, end)` of chunk `i` of `chunks` over a row of
/// `len` bytes. Chunks partition `[0, len)` in order; every boundary is a
/// multiple of 64; all chunks have `len/64/chunks` or one more 64-byte
/// units, and the last chunk additionally absorbs the `len % 64` tail.
/// Requires `chunks <= len / 64` (guaranteed by [`plan`], which bounds
/// `chunks` by `len / MIN_CHUNK`).
pub(crate) fn chunk_range(len: usize, chunks: usize, i: usize) -> (usize, usize) {
    debug_assert!(i < chunks && chunks <= len / 64);
    let units = len / 64;
    let base = units / chunks;
    let extra = units % chunks;
    let start = (i * base + i.min(extra)) * 64;
    let mut end = ((i + 1) * base + (i + 1).min(extra)) * 64;
    if i + 1 == chunks {
        end += len % 64;
    }
    (start, end)
}

/// Debug-build check that [`chunk_range`] tiles `[0, len)` with disjoint,
/// contiguous, 64-byte-aligned, at-least-[`MIN_CHUNK`] chunks (PLAN.md
/// layer 6 disjointness assertion). Compiled out of release builds.
fn debug_assert_chunks_partition(len: usize, chunks: usize) {
    if cfg!(debug_assertions) {
        let mut expect = 0;
        for i in 0..chunks {
            let (start, end) = chunk_range(len, chunks, i);
            assert_eq!(start, expect, "chunks must be contiguous and disjoint");
            assert!(start % 64 == 0, "chunk boundaries must be 64B-aligned");
            assert!(end > start, "chunks must be nonempty");
            assert!(
                chunks == 1 || (end - start) >= MIN_CHUNK,
                "chunks must be at least MIN_CHUNK bytes"
            );
            expect = end;
        }
        assert_eq!(expect, len, "chunks must cover the whole range");
    }
}

/// Raw output-row base pointer that may cross to worker threads. Safety of
/// every dereference is argued at the use site in
/// [`split_rows`]; the wrapper exists only to grant `Send`/
/// `Sync` to the pointer value itself.
#[derive(Clone, Copy)]
struct OutPtr(*mut u8);
// SAFETY: sending/sharing the pointer value is safe; dereferences are
// governed by the disjoint-chunk + completion-before-return contract in
// `split_rows`.
unsafe impl Send for OutPtr {}
// SAFETY: as above.
unsafe impl Sync for OutPtr {}

/// The parallel form of [`KernelKind::mul_add_rows`], byte-for-byte identical
/// to the serial call (kernels are exact at every length/alignment; PLAN.md
/// layer 6 asserts identity).
///
/// The NT-store working-set hint passed down is the **whole operation's**
/// `(inputs + outputs) × len`, not the chunk's — see
/// `KernelKind::mul_add_rows_span` for the measured rationale.
pub(crate) fn mul_add_rows_parallel(
    kernel: KernelKind,
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    plan: Plan,
) {
    let total_ws = (inputs.len() + outputs.len()).saturating_mul(outputs[0].len());
    split_rows(outputs, inputs, plan, &|outputs, inputs| {
        kernel.mul_add_rows_span(outputs, inputs, coeffs, accumulate, Some(total_ws));
    });
}

/// A row operation on `(outputs, inputs)`.
type RowFn<'a> = dyn Fn(&mut [&mut [u8]], &[&[u8]]) + Sync + 'a;

/// Splits the rows' byte range per `plan` and calls `run(outputs, inputs)`
/// with each chunk's sub-slices, on the caller plus pool workers. `run` must
/// compute each byte position from that position alone, so that the split does
/// not change the result.
pub(crate) fn split_rows(outputs: &mut [&mut [u8]], inputs: &[&[u8]], plan: Plan, run: &RowFn<'_>) {
    let len = outputs[0].len();
    assert!(outputs.iter().all(|o| o.len() == len));
    debug_assert!(plan.threads > 1 && plan.chunks > 1);
    debug_assert_chunks_partition(len, plan.chunks);
    let mut outs: RowVec<OutPtr> = RowVec::new();
    for o in outputs.iter_mut() {
        outs.push(OutPtr(o.as_mut_ptr()));
    }
    let outs = outs; // shared from here on
    let run_chunk = |c: usize| {
        let (start, end) = chunk_range(len, plan.chunks, c);
        let mut chunk_out: RowVec<&mut [u8]> = RowVec::new();
        for p in outs.as_slice() {
            // SAFETY: every output row holds `len >= end` bytes; chunk
            // ranges partition `[0, len)` and each index `c` is claimed
            // exactly once (see `execute`), so these `&mut` sub-slices are
            // disjoint across concurrent calls; the parent `&mut` borrows
            // are dormant until `execute` returns, which happens only
            // after every chunk completed.
            chunk_out.push(unsafe { core::slice::from_raw_parts_mut(p.0.add(start), end - start) });
        }
        let mut chunk_in: RowVec<&[u8]> = RowVec::new();
        for r in inputs {
            chunk_in.push(&r[start..end]);
        }
        run(chunk_out.as_mut_slice(), chunk_in.as_slice());
    };
    execute(plan.threads, plan.chunks, &run_chunk);
}

/// Runs `run(0) .. run(chunks - 1)`, each exactly once, distributed over
/// the caller plus up to `threads - 1` pool workers; returns only after
/// every call has completed. `run` must tolerate concurrent invocation
/// with distinct indices (it is `Sync`). If any invocation panics, the
/// remaining chunks still run (they are independent) and the panic is
/// re-raised on the caller after completion.
///
/// Under Miri this uses `std::thread::scope` instead of the persistent
/// pool: same splitter, same closure, real threads, but joined before
/// return — so the aliasing/concurrency of the chunk protocol is verified
/// without leaving daemon threads alive at process exit (which Miri's leak
/// checker would flag).
pub(crate) fn execute(threads: usize, chunks: usize, run: &(dyn Fn(usize) + Sync)) {
    #[cfg(miri)]
    {
        execute_scoped(threads, chunks, run);
    }
    #[cfg(not(miri))]
    {
        Pool::global().run(threads, chunks, run);
    }
}

/// Scoped-thread executor (Miri builds): the same claim-loop over an
/// atomic cursor, with per-operation spawned threads joined by the scope.
#[cfg(any(miri, test))]
fn execute_scoped(threads: usize, chunks: usize, run: &(dyn Fn(usize) + Sync)) {
    let cursor = AtomicUsize::new(0);
    let claim_loop = || {
        loop {
            let c = cursor.fetch_add(1, Ordering::Relaxed);
            if c >= chunks {
                break;
            }
            run(c);
        }
    };
    thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(claim_loop);
        }
        claim_loop();
    });
}

/// Peers a worker unparks when it starts on a job that still has both
/// unclaimed chunks and worker slots — a mop-up wave for workers that
/// registered as idle after the submitter's direct wake drained the idle
/// list (PLAN.md Phase 6 R3).
///
/// The submitter itself unparks every needed idle worker directly in one
/// wave (up to `threads - 1`), NOT a small first wave fanned out through
/// the woken workers. The fan-out tree looked cheaper in wall-clock
/// syscall terms (unparks are ~1-2 µs futex calls, so 23 of them cost
/// ~35 µs of submit latency), but on an idle machine the woken cores must
/// first leave their idle states before a fanned-out worker can wake
/// anyone else, and that serializes the deep-idle exit latency across the
/// tree's levels. Measured on the reference box (cpuidle exit latencies:
/// C1 1 µs, C2 127 µs, C3 1048 µs): the default-mode 50+20 @ 256 KB
/// encode — 16 chunks on 16 threads — ran at 251-283 µs medians in
/// processes whose wakes found warm cores, but 422-907 µs (worst
/// observed ~2 ms, near the 1.4 ms serial time: the caller computing
/// nearly alone) whenever the governor had put the worker cores into
/// C2/C3. Capping exit latency via /dev/cpu_dma_latency = 5 µs removed
/// the tail entirely (10/10 processes at 239-272 µs), pinning the cause
/// on idle-state exit latency rather than the scheduler or the pool
/// protocol. One direct wave lets every cold core start its idle-state
/// exit in parallel, so a cold operation pays ~one exit latency instead
/// of one per fan-out level.
const FANOUT_WORKER: usize = 2;

/// One submitted parallel operation. Lives on the submitting thread's
/// stack for the duration of [`Pool::run`]; queue references to it are
/// removed before `run` returns (see the invariants on [`Pool`]).
struct Job {
    /// The chunk closure, lifetime-erased. Valid for the job's lifetime
    /// because `Pool::run` outlives every dereference (completion gate).
    run: *const (dyn Fn(usize) + Sync),
    /// Next unclaimed chunk index; first claims happen under the pool
    /// lock, chain claims lock-free (invariant 2 on [`Pool`]).
    cursor: AtomicUsize,
    /// Total chunk count.
    chunks: usize,
    /// Worker-participation permits left (`threads - 1`; the submitter is
    /// the `+1` and needs no permit). Read/written only under the pool
    /// lock. This is what makes a codec's thread cap strict: a worker that
    /// finishes some other job may find this one at the queue front, but
    /// it joins only if a permit is left.
    slots: AtomicUsize,
    /// Chunks not yet finished running; the completion gate.
    pending: AtomicUsize,
    /// Set when any chunk invocation panicked (re-raised by the submitter).
    panicked: AtomicBool,
    /// The submitting thread, unparked when `pending` reaches zero.
    waiter: Thread,
}

/// Queue entry: a raw job pointer that may cross threads.
#[derive(Clone, Copy)]
struct JobRef(*const Job);
// SAFETY: the pointer value may cross threads; dereference validity is
// governed by the queue invariants documented on `Pool`.
unsafe impl Send for JobRef {}

/// FIFO state behind the pool's one mutex. Lock hold times are O(queue
/// length) pointer work only — never chunk execution.
struct PoolState {
    /// Jobs with (possibly) unclaimed chunks, oldest first.
    jobs: VecDeque<JobRef>,
    /// Handles of currently parked workers, available to be woken.
    idle: Vec<Thread>,
}

/// The process-wide worker pool. Created on first use;
/// `available_parallelism() - 1` workers (the submitting caller is always
/// the +1); never torn down (see the module docs on shutdown semantics).
///
/// # Queue invariants (safety of `JobRef` dereferences)
/// 1. A `JobRef` is pushed only by [`Pool::run`], which removes it before
///    returning (directly, or a worker pops it once fully claimed).
///    Therefore, while the state lock is held, every `JobRef` in `jobs`
///    points to a live `Job` — the submitter cannot return (and pop its
///    stack frame) without first taking the lock to remove the entry.
/// 2. A worker's *first* chunk claim on a job happens under the lock
///    (proof the job is live at claim time). Every *subsequent* claim is
///    lock-free but is made only while the worker still holds a
///    previously claimed, not-yet-finished chunk of the same job (see
///    [`Job::run_chain`]): `pending` counts unfinished chunks, so it stays
///    `> 0`, the submitter stays blocked, and the job stays live. The
///    waiter handle and the claim of the next chunk are read/made *before*
///    the `pending` decrement that could release the submitter. Claims are
///    `fetch_add`s, so each index is handed out exactly once even with the
///    submitter claiming lock-free in parallel (its own job lives on its
///    own stack and needs no liveness proof).
struct Pool {
    state: Mutex<PoolState>,
    /// Bumped on every job submission; idle-bound workers spin on it
    /// briefly (see [`SPIN_ROUNDS`]) before parking, so back-to-back
    /// operations — the common shape for a codec called in a loop — reuse
    /// hot, already-running workers instead of paying a futex round-trip
    /// per operation.
    epoch: AtomicUsize,
    /// Configured worker count (`available_parallelism() - 1` at creation).
    workers: usize,
}

/// Bounded busy-wait rounds (one `spin_loop` hint each) a worker invests
/// watching [`Pool::epoch`] before parking, and a submitter invests
/// watching its completion gate before parking. A round is one
/// `spin_loop` (PAUSE) plus an `Acquire` load and compare, with a
/// `yield_now` every 4096th round; on the reference box that measures
/// ~8 ns per round on a P-core and ~17 ns on an E-core, so 256 Ki rounds
/// is a ~2.0-4.4 ms window.
///
/// The window must bridge the gap between CONSECUTIVE parallel
/// operations of a caller loop, not just the sub-microsecond dispatch
/// gap: a worker whose chunks finish early waits up to a whole
/// operation's tail (hundreds of microseconds at the 256 KB-1 MB gate
/// configs) before the next submission. The previous few-tens-of-µs
/// window (16 Ki rounds) let those workers park mid-loop, and on an idle
/// box parking is what hands the core to the cpuidle governor: once it
/// chose C2/C3 (127 µs / 1048 µs exit latency on the reference box), the
/// next operation's wake paid that latency and the caller ran the chunks
/// nearly alone — the PLAN.md Phase 6 R3 tail (50+20 @ 256 KB default
/// encode medians 422-907 µs vs the 251-283 µs warm band; capping exit
/// latency via /dev/cpu_dma_latency removed the tail, see
/// [`FANOUT_WORKER`]). At ~2-4 ms the window covers the inter-operation
/// gaps of every gate config's loop, so steady-state wakes stay on the
/// epoch-watch path (no futex, no idle-state exit at all). While a caller
/// loop is active a worker not participating in the current operation
/// re-arms the window on every submission (each epoch bump ends its spin,
/// it rescans, finds no free slots, re-registers idle and spins afresh),
/// so non-participating workers effectively spin for the burst's lifetime
/// — but always yielding (see [`Pool::worker_main`]), so they never deny a
/// runnable straggler its core. The one-shot tail is after a caller's LAST
/// operation: up to `available_parallelism() - 1` workers spin out the
/// window one final time (~50-100 core-milliseconds aggregate worst case
/// on the 24-CPU reference box: 23 workers × the 2-4.4 ms window) and then
/// park for good; a serial phase or an idle codec burns nothing
/// thereafter.
const SPIN_ROUNDS: usize = 256 * 1024;

impl Pool {
    /// The lazily created global pool; workers are spawned on the first
    /// call (never at codec construction or on any serial path).
    fn global() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        let pool = POOL.get_or_init(|| {
            let workers = available_parallelism().saturating_sub(1);
            Pool {
                state: Mutex::new(PoolState {
                    jobs: VecDeque::new(),
                    idle: Vec::with_capacity(workers),
                }),
                epoch: AtomicUsize::new(0),
                workers,
            }
        });
        ensure_workers(pool);
        pool
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        // Poison only occurs if a thread panicked *while holding the lock*;
        // lock scopes here contain no user code and no kernel calls, so
        // absorb rather than propagate.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Executes `run` over `chunks` chunk indices on the caller plus up to
    /// `threads - 1` woken workers; returns after all chunks completed.
    fn run(&self, threads: usize, chunks: usize, run: &(dyn Fn(usize) + Sync)) {
        // Erase the closure lifetime; sound because this frame outlives
        // every dereference (completion gate below + queue invariants).
        let erased = unsafe {
            core::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync)>(
                run as *const _,
            )
        };
        let job = Job {
            run: erased,
            cursor: AtomicUsize::new(0),
            chunks,
            slots: AtomicUsize::new((threads - 1).min(chunks - 1)),
            pending: AtomicUsize::new(chunks),
            panicked: AtomicBool::new(false),
            waiter: thread::current(),
        };
        // Unpark every idle worker this operation can use, in one direct
        // wave (drained most-recently-parked first — the cores most likely
        // to still be in a shallow idle state). On an idle machine the
        // woken cores leave their idle states in parallel, which is the
        // point: fanning the wake out through the first few woken workers
        // serialized the deep-idle exit latency across tree levels and
        // produced the near-serial R3 tail (see [`FANOUT_WORKER`] for the
        // measurements). The unpark syscalls cost ~1-2 µs each, paid after
        // the queue lock is dropped; [`FANOUT_WORKER`] remains as a mop-up
        // for workers that go idle after this drain.
        let wake_target = (threads - 1).min(chunks - 1);
        let mut wake: Vec<Thread> = Vec::with_capacity(wake_target);
        {
            let mut st = self.lock();
            st.jobs.push_back(JobRef(&job));
            let n = wake_target.min(st.idle.len());
            let split = st.idle.len() - n;
            wake.extend(st.idle.drain(split..));
            // Signal spinning (not-yet-parked) workers; the mutex orders
            // the bump after the push for anyone who then takes the lock.
            self.epoch.fetch_add(1, Ordering::Release);
        }
        for w in &wake {
            w.unpark();
        }
        // Participate: claim and run chunks until none are left. Lock-free
        // (invariant 2): this job lives on this frame's stack.
        let first = job.cursor.fetch_add(1, Ordering::Relaxed);
        if first < chunks {
            // SAFETY: the job is this frame's local — trivially live for
            // the whole call (the completion gate below runs after).
            unsafe { Job::run_chain(&raw const job, first) };
        }
        // Completion gate: wait for workers still running claimed chunks —
        // a short spin (the stragglers are usually microseconds away),
        // then parking. A stale unpark token from a previous operation
        // makes the first park return spuriously; the loop re-checks.
        // Yield every 4096 rounds for the same reason as the worker spin
        // (see `worker_main`): this gate waits on the very straggler
        // workers that still need a core, so a non-yielding submitter spin
        // would delay the stragglers it is waiting for; `yield_now` cedes
        // to them and returns immediately when the runqueue is empty.
        let mut spins = 0;
        while job.pending.load(Ordering::Acquire) != 0 {
            if spins < SPIN_ROUNDS {
                spins += 1;
                core::hint::spin_loop();
                if spins % 4096 == 0 {
                    thread::yield_now();
                }
            } else {
                thread::park();
            }
        }
        // Drop the queue entry if no worker popped it yet (all-claimed jobs
        // are popped opportunistically by workers scanning the queue front,
        // but nothing guarantees one did).
        {
            let mut st = self.lock();
            let me = &job as *const Job;
            st.jobs.retain(|j| !core::ptr::eq(j.0, me));
        }
        if job.panicked.load(Ordering::Relaxed) {
            panic!("a reed-solomon-turbo worker panicked while executing a parallel chunk");
        }
    }

    /// Worker body: join the oldest job with both work and a worker slot
    /// left, run chunks, repeat; park when there is nothing to join.
    fn worker_main(&self) {
        loop {
            let mut fanout: [Option<Thread>; FANOUT_WORKER] = [const { None }; FANOUT_WORKER];
            let claimed = {
                let mut st = self.lock();
                let mut claimed = None;
                let mut i = 0;
                while i < st.jobs.len() {
                    let j = st.jobs[i];
                    // SAFETY: deref under the lock; invariant 1 on `Pool`.
                    let job = unsafe { &*j.0 };
                    // Fully claimed jobs are retired from the queue front
                    // (mid-queue ones are skipped; they reach the front or
                    // their submitter removes them). The job itself may
                    // still be running elsewhere — only the submitter
                    // waits on that. Claims are fetch_adds, so the claimed
                    // index is the returned value; an over-claim (a racing
                    // chain exhausted the job between our load and
                    // fetch_add) is treated the same as "fully claimed".
                    if job.cursor.load(Ordering::Relaxed) >= job.chunks {
                        if i == 0 {
                            st.jobs.pop_front();
                        } else {
                            i += 1;
                        }
                        continue;
                    }
                    // Participation permit: this is what makes a codec's
                    // thread cap strict (slots are touched only under the
                    // lock).
                    let slots = job.slots.load(Ordering::Relaxed);
                    if slots == 0 {
                        i += 1;
                        continue;
                    }
                    let c = job.cursor.fetch_add(1, Ordering::Relaxed);
                    if c >= job.chunks {
                        if i == 0 {
                            st.jobs.pop_front();
                        } else {
                            i += 1;
                        }
                        continue;
                    }
                    job.slots.store(slots - 1, Ordering::Relaxed);
                    // Mop-up fan-out (see FANOUT_WORKER): unpark up to
                    // FANOUT_WORKER parked peers while further slots and
                    // unclaimed chunks remain; handles are popped under
                    // the lock, unparked after it.
                    let more = (slots - 1)
                        .min(FANOUT_WORKER)
                        .min(
                            job.chunks
                                .saturating_sub(job.cursor.load(Ordering::Relaxed)),
                        )
                        .min(st.idle.len());
                    for slot in fanout.iter_mut().take(more) {
                        *slot = st.idle.pop();
                    }
                    claimed = Some((j, c));
                    break;
                }
                if claimed.is_none() {
                    // Nothing to do: register as idle, then park outside
                    // the lock. `unpark` before `park` leaves a token, so
                    // the submitter popping us right here is not a lost
                    // wakeup.
                    st.idle.push(thread::current());
                }
                claimed
            };
            for t in fanout.iter_mut() {
                if let Some(t) = t.take() {
                    t.unpark();
                }
            }
            match claimed {
                Some((j, c)) => {
                    // SAFETY: chunk `c` was claimed under the lock and
                    // stays unreleased until `run_chain`'s final
                    // decrement, which keeps `pending > 0` and the job
                    // live for exactly as long as `run_chain` touches it
                    // (invariant 2; pointer discipline on `run_chain`).
                    unsafe { Job::run_chain(j.0, c) };
                }
                None => {
                    // Watch for a new submission briefly before parking
                    // (see SPIN_ROUNDS); if one arrives, skip the park and
                    // rescan. Registration in `idle` already happened, so
                    // a submitter may unpark us mid-spin — that just
                    // leaves a token making a later park return instantly.
                    //
                    // Yield every 4096 rounds. The spin is a PAUSE loop that
                    // never idles the core — that is the whole point: it
                    // keeps the cpuidle governor out so the next operation
                    // pays no C-state exit latency. But when this process
                    // does NOT own the machine (other tenants, or several
                    // codec processes oversubscribing the cores), a spinner
                    // that never yields holds its core through a full
                    // scheduler slice while another runnable thread — which
                    // may be a straggler worker of this very operation —
                    // waits behind it, inflating tail latency. `yield_now`
                    // cedes the core when another thread is runnable and
                    // returns immediately when none is (the single-process
                    // common case: empty runqueue, the core stays hot, no
                    // C-state). Net effect: graceful degradation under
                    // oversubscription at no measurable single-process cost.
                    // (Oversubscription latency is still bounded by
                    // total-work / cores like any all-cores pool; the yield
                    // only trims the scheduler-slice tail on top of that
                    // floor, it does not remove it.)
                    let seen = self.epoch.load(Ordering::Acquire);
                    let mut spins = 0;
                    while spins < SPIN_ROUNDS && self.epoch.load(Ordering::Acquire) == seen {
                        core::hint::spin_loop();
                        spins += 1;
                        if spins % 4096 == 0 {
                            thread::yield_now();
                        }
                    }
                    if spins == SPIN_ROUNDS {
                        thread::park();
                    }
                    // Wakeups and spin exits can be spurious; drop any
                    // stale idle registration for this thread before
                    // rescanning, so the idle list never holds a busy
                    // worker.
                    let me = thread::current().id();
                    let mut st = self.lock();
                    st.idle.retain(|t| t.id() != me);
                }
            }
        }
    }
}

impl Job {
    /// Runs claimed chunk `first`, then keeps claiming and running further
    /// chunks of the same job lock-free until none remain.
    ///
    /// The chain rule making the lock-free claims sound: the next chunk is
    /// claimed *before* the finished chunk's `pending` decrement, so at
    /// every claim this thread still holds an unfinished chunk, hence
    /// `pending > 0`, hence the submitter is still blocked and the job is
    /// alive (invariant 2 on [`Pool`]).
    ///
    /// **Pointer discipline:** `job` is a raw pointer, never a `&Job`
    /// held across the call, because the job dies the instant the
    /// submitter observes the final `pending` decrement — it can return
    /// and pop the job's stack frame while this function is still winding
    /// down, and a `&Job` argument would assert liveness for the whole
    /// call under Stacked/Tree Borrows. Every field access goes through a
    /// short-lived derived reference; the immutable `chunks` bound is
    /// copied to a local up front and the waiter handle is cloned in
    /// advance; and on **every** path the `pending` `fetch_sub` is the
    /// very last access to `*job` — the loop-exit test and the
    /// last-chunk `debug_assert` afterwards compare the pre-decrement
    /// claim against locals only.
    ///
    /// Panics in a chunk are caught: a panicking chunk must still count as
    /// finished, or the submitter would park forever. The panic is
    /// recorded and re-raised on the submitting thread; remaining chunks
    /// still run (they are independent), keeping the drain unconditional.
    /// The default panic hook has already printed the worker's message and
    /// backtrace at the panic site.
    ///
    /// # Safety
    /// `job` must point to a live `Job` one of whose chunks (`first`)
    /// this thread has claimed but not released (worker first claims
    /// happen under the pool lock; the submitter's job lives on its own
    /// stack frame), so `pending` accounting keeps `*job` live until this
    /// call's final decrement.
    unsafe fn run_chain(job: *const Job, first: usize) {
        // SAFETY (every deref below): this thread always holds a
        // claimed-but-unreleased chunk, keeping `pending > 0`, the
        // submitter blocked, and `*job` live — until the final
        // `fetch_sub`, which is the last access on every path.
        let chunks = unsafe { (*job).chunks };
        let mut c = first;
        loop {
            let run = unsafe { &*(*job).run };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(c))).is_err() {
                unsafe { (*job).panicked.store(true, Ordering::Relaxed) };
            }
            // Claim the next chunk *before* releasing the finished one
            // (chain rule), and clone the waiter handle in advance.
            let next = unsafe { (*job).cursor.fetch_add(1, Ordering::Relaxed) };
            let waiter = unsafe { (*job).waiter.clone() };
            // Release the finished chunk — the LAST `*job` access on
            // every path; the job may be freed at any moment after this.
            let was_last = unsafe { (*job).pending.fetch_sub(1, Ordering::Release) } == 1;
            if was_last {
                // All chunks finished; ours was the last, so our next
                // claim necessarily overshot (an unfinished claim of ours
                // would have kept `pending > 1`). Locals only from here.
                debug_assert!(next >= chunks);
                waiter.unpark();
                return;
            }
            if next >= chunks {
                return;
            }
            c = next;
        }
    }
}

/// Spawns the pool's workers the first time the pool is created. Split out
/// of `Pool::global` because the workers need the `&'static Pool` that only
/// exists after `OnceLock` initialization completes.
fn ensure_workers(pool: &'static Pool) {
    static SPAWNED: OnceLock<()> = OnceLock::new();
    SPAWNED.get_or_init(|| {
        for i in 0..pool.workers {
            let res = thread::Builder::new()
                .name(format!("rs-turbo-{i}"))
                .stack_size(WORKER_STACK)
                .spawn(move || pool.worker_main());
            // Spawn failure (resource exhaustion) degrades capacity, never
            // correctness: the submitter always participates, so every job
            // completes even with zero workers.
            drop(res);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_ranges_partition_and_align() {
        // Sweep lengths around every boundary class: odd tails, exact
        // multiples, single-chunk fallbacks.
        for &len in &[
            MIN_CHUNK * 2,
            MIN_CHUNK * 2 + 1,
            MIN_CHUNK * 2 + 63,
            MIN_CHUNK * 3 + 64,
            MIN_CHUNK * 5 + 1237,
            MIN_CHUNK * 24 + 65,
        ] {
            let max_chunks = len / MIN_CHUNK;
            for chunks in 1..=max_chunks {
                debug_assert_chunks_partition(len, chunks);
            }
        }
    }

    #[test]
    fn plan_serial_below_thresholds() {
        // 4 KB shards must stay serial at any thread cap (hard Phase 3
        // requirement: zero added latency on the 4 KB configs). Holds for
        // the production constants only — under Miri the thresholds are
        // deliberately shrunk so tiny operations *do* parallelize.
        #[cfg(not(miri))]
        assert_eq!(plan(6, 8, 4 << 10, usize::MAX), Plan::SERIAL);
        #[cfg(miri)]
        assert!(plan(6, 8, 4 << 10, usize::MAX).threads > 1);
        // Cap of one forces serial at any size.
        assert_eq!(plan(6, 8, 64 << 20, 1), Plan::SERIAL);
        // Too short to form two MIN_CHUNK chunks: serial even when the
        // cost model would parallelize.
        assert_eq!(
            plan(256, 16384, MIN_CHUNK + MIN_CHUNK / 2, usize::MAX),
            Plan::SERIAL
        );
    }

    #[test]
    fn plan_caps_apply() {
        let avail = available_parallelism();
        let p = plan(6, 8, 16 << 20, usize::MAX);
        assert!(p.threads <= avail);
        assert!(p.chunks <= (16 << 20) / MIN_CHUNK);
        assert!(p.threads <= p.chunks);
        let capped = plan(6, 8, 16 << 20, 2);
        assert!(capped.threads <= 2);
    }

    /// DRAM-supplied operations stay at the floor when narrow and use more
    /// threads when each byte carries more arithmetic.
    #[test]
    #[cfg(not(miri))]
    fn stream_cap_grows_with_compute() {
        let avail = available_parallelism();
        let narrow = plan(6, 8, 16 << 20, usize::MAX);
        assert_eq!(narrow.threads, STREAM_THREADS.min(avail));
        let wide = plan(256, 16384, 1 << 20, usize::MAX);
        assert_eq!(wide.threads, 64.min(avail));
        assert_eq!(plan(256, 16384, 1 << 20, 3).threads, 3.min(avail));
    }

    #[test]
    fn scoped_executor_runs_every_chunk_once() {
        let hits: Vec<AtomicUsize> = (0..17).map(|_| AtomicUsize::new(0)).collect();
        execute_scoped(4, hits.len(), &|c| {
            hits[c].fetch_add(1, Ordering::Relaxed);
        });
        for h in &hits {
            assert_eq!(h.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn pool_executor_runs_every_chunk_once_concurrently() {
        // Several submitters at once, repeatedly: exercises queue FIFO,
        // idle parking, and the completion gate.
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for round in 0..50 {
                        let hits: Vec<AtomicUsize> = (0..13).map(|_| AtomicUsize::new(0)).collect();
                        execute(3, hits.len(), &|c| {
                            hits[c].fetch_add(1, Ordering::Relaxed);
                        });
                        for (i, h) in hits.iter().enumerate() {
                            assert_eq!(h.load(Ordering::Relaxed), 1, "round {round} chunk {i}");
                        }
                    }
                });
            }
        });
    }

    #[test]
    #[cfg(not(miri))]
    fn pool_repanics_worker_panic() {
        let res = std::panic::catch_unwind(|| {
            execute(2, 4, &|c| {
                if c == 2 {
                    panic!("boom");
                }
            });
        });
        assert!(res.is_err());
    }
}
