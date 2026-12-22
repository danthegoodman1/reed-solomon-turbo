//! The public `ReedSolomon` codec: systematic encode, verify, and
//! reconstruct, all routed through the shared kernel row operation
//! ([`KernelKind::mul_add_rows`]).
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use crate::gf;
use crate::kernels::{EncPlan, KernelKind, RowVec};
use crate::matrix::{self, Matrix};
use crate::par;

/// Maximum total shard count (data + parity) representable in GF(2^8).
const MAX_TOTAL: usize = 256;

/// Verify recomputes parity through a fixed stack buffer of this many bytes
/// per chunk so it stays allocation-free at any shard length.
///
/// Sizing (PLAN.md 5C, measured at 4+2 @ 16 MB single-thread): parity rows
/// are recomputed [`VERIFY_GROUP`] rows at a time per chunk — one kernel
/// call per row group instead of one per row, so the data shards are
/// streamed once per group rather than once per parity row — and 4 KiB
/// chunks amortize the per-call kernel entry over 64 vector blocks while
/// the chunk working set stays L1-resident. The original shape (1 KiB
/// chunks, one row per call) measured 5.53 ms; this one 3.40 ms, with 8 KiB and
/// 16 KiB chunks measured slightly worse (3.47 / 3.62 ms). The byte
/// compare itself was already effectively vectorized (glibc `memcmp`
/// dispatches to AVX2; ~5% of the verify profile) and is unchanged.
const VERIFY_CHUNK: usize = 4096;

/// Parity rows recomputed per verify kernel call ([`VERIFY_CHUNK`] bytes
/// each); matches the widest K-const tile family so grouped calls stay on
/// the fully unrolled kernels, and bounds the stack buffer at 16 KiB
/// (worker stacks are 256 KiB).
const VERIFY_GROUP: usize = 4;

const EMPTY: &[u8] = &[];

/// Errors returned by [`ReedSolomon`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// [`ReedSolomon::new`] was given `data == 0`, `parity == 0`, or
    /// `data + parity > 256`.
    InvalidShardCounts,
    /// The number of shards passed to an operation does not match the
    /// encoder's configuration (`data + parity` shards, or for
    /// [`ReedSolomon::encode_sep`] exactly `data` inputs and `parity`
    /// outputs).
    WrongShardCount,
    /// Shards of length zero were passed. Like `reed-solomon-erasure`, every
    /// operation rejects zero-length shards.
    EmptyShards,
    /// Not all shards have the same length. Every shard (including the
    /// buffers of missing shards passed to reconstruction) must be exactly
    /// the shard length.
    ShardLengthMismatch,
    /// Fewer than `data` shards are present, so reconstruction is
    /// impossible.
    NotEnoughShards,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Error::InvalidShardCounts => {
                "data and parity shard counts must each be >= 1 and sum to at most 256"
            }
            Error::WrongShardCount => "number of shards does not match the encoder's configuration",
            Error::EmptyShards => "shards must have nonzero length",
            Error::ShardLengthMismatch => "all shards must have the same length",
            Error::NotEnoughShards => {
                "fewer shards present than data shards; reconstruction impossible"
            }
        };
        f.write_str(msg)
    }
}

impl std::error::Error for Error {}

/// 256-bit bitmap of which shard indices are present; the inversion-cache
/// key. The decode plan is a pure function of this bitmap (plus the encoder
/// configuration), because the k source rows are always the first k present
/// shards in ascending order.
type PresentSet = [u64; 4];

/// Cached result of inverting the decode submatrix for one erasure pattern.
#[derive(Debug)]
struct DecodePlan {
    /// Row-major kernel coefficient block over the first `data` present
    /// shards (ascending): one row per missing data shard (ascending shard
    /// order), then one row per missing parity shard (ascending). A single
    /// kernel application of this block onto the present shards reproduces
    /// every missing shard — missing parity is expressed directly over the
    /// present shards (parity row × inverted decode matrix), so
    /// reconstruction never needs a second pass over the data.
    rows: Vec<u8>,
    /// Number of leading rows that regenerate missing data shards.
    missing_data: usize,
    /// Number of trailing rows that regenerate missing parity shards.
    missing_parity: usize,
}

/// A systematic Reed-Solomon erasure codec over GF(2^8) for `data` + `parity`
/// shards (`data >= 1`, `parity >= 1`, `data + parity <= 256`).
///
/// Uses the Backblaze systematic Vandermonde construction and is
/// byte-compatible with `klauspost/reedsolomon` (Go) and
/// `reed-solomon-erasure`: identical data produces identical parity.
///
/// All methods take `&self` and are safe to call concurrently from multiple
/// threads. Hot paths perform no heap allocation, with one exception: the
/// first time a given erasure pattern is reconstructed, the inverted decode
/// matrix is computed and memoized (subsequent reconstructions of that
/// pattern are allocation-free). That inversion cache is unbounded: it keeps
/// one small entry per distinct erasure pattern seen over the codec's
/// lifetime (a revised caching strategy is planned for a later phase).
///
/// # Threading
///
/// Encode, verify, and reconstruct automatically split large operations
/// across multiple threads: the shard byte range is divided into contiguous
/// 64-byte-aligned chunks of at least 16 KiB, executed on the calling
/// thread plus a small process-wide pool of worker threads (created lazily
/// on the first parallel operation; parked when idle; alive for the rest of
/// the process). The thread count is derived from the operation's size,
/// never exceeds [`std::thread::available_parallelism`], and can be capped
/// with [`with_max_threads`](Self::with_max_threads) (a cap of 1 keeps
/// every operation on the calling thread and never touches the pool).
/// Small operations always run serially on the caller — the threshold is
/// far above hot-cache shard sizes, so small-shard latency is unaffected.
/// Outputs are byte-identical at every thread count, and concurrent callers
/// may share one codec while it threads internally.
#[derive(Debug)]
pub struct ReedSolomon {
    data_shards: usize,
    parity_shards: usize,
    /// The `(data+parity) × data` systematic encoding matrix; top `data` rows
    /// are the identity, bottom `parity` rows generate parity.
    matrix: Matrix,
    /// SIMD level selected at construction; invariant: `kernel.supported()`
    /// was verified before it was stored (this makes the dispatch sound).
    kernel: KernelKind,
    /// Cached per-encoder encode plan (PLAN.md 5A): prepared operand form
    /// of the fixed encode coefficient block, consumed by the serial
    /// encode path.
    enc_plan: EncPlan,
    /// Cap on threads per operation, caller included (`usize::MAX` = no
    /// cap beyond auto sizing); see [`with_max_threads`](Self::with_max_threads).
    max_threads: usize,
    /// Erasure-pattern inversion cache; see [`DecodePlan`].
    plans: RwLock<HashMap<PresentSet, Arc<DecodePlan>>>,
}

impl ReedSolomon {
    /// Creates a codec for `data` data shards plus `parity` parity shards.
    ///
    /// The fastest SIMD kernel supported by the running CPU is selected here,
    /// once (AVX-512+GFNI, AVX2+GFNI, AVX2, SSSE3, or scalar on x86-64;
    /// NEON — the aarch64 baseline, so effectively always — or scalar on
    /// aarch64; scalar elsewhere).
    ///
    /// As a testing knob, the `RS_TURBO_FORCE` environment variable (values:
    /// `scalar`, `ssse3`, `avx2`, `gfni`, `avx512`, `neon`) forces the
    /// selection.
    /// It is read at construction only and is not part of the stable API
    /// surface beyond that testing purpose.
    ///
    /// # Errors
    /// [`Error::InvalidShardCounts`] unless `data >= 1`, `parity >= 1`, and
    /// `data + parity <= 256`.
    ///
    /// # Panics
    /// If `RS_TURBO_FORCE` is set to an unrecognized value or requests a
    /// level the running CPU does not support.
    pub fn new(data: usize, parity: usize) -> Result<Self, Error> {
        Self::with_kernel(data, parity, KernelKind::select())
    }

    /// Testing hook: like [`new`](Self::new) but with the kernel level fixed
    /// programmatically, so test suites can exercise every level without
    /// racing on the `RS_TURBO_FORCE` environment variable. Hidden because
    /// [`KernelKind`] is not a stable API.
    ///
    /// # Errors
    /// As [`new`](Self::new).
    ///
    /// # Panics
    /// If `kernel` is not supported by the running CPU (callers are expected
    /// to check `KernelKind::supported()` first and skip).
    #[doc(hidden)]
    pub fn new_with_kernel(data: usize, parity: usize, kernel: KernelKind) -> Result<Self, Error> {
        assert!(
            kernel.supported(),
            "kernel {kernel:?} is not supported by this CPU"
        );
        Self::with_kernel(data, parity, kernel)
    }

    /// Shared constructor; `kernel` must already be verified as supported
    /// (see the field invariant).
    fn with_kernel(data: usize, parity: usize, kernel: KernelKind) -> Result<Self, Error> {
        let total = match data.checked_add(parity) {
            Some(t) if t <= MAX_TOTAL => t,
            _ => return Err(Error::InvalidShardCounts),
        };
        if data == 0 || parity == 0 {
            return Err(Error::InvalidShardCounts);
        }
        let matrix = matrix::systematic(data, total);
        debug_assert!(matrix.row_count() == total && matrix.col_count() == data);
        let enc_plan = kernel.encode_plan(matrix.row_block(data, total), data, parity);
        Ok(ReedSolomon {
            data_shards: data,
            parity_shards: parity,
            matrix,
            kernel,
            enc_plan,
            max_threads: Self::env_max_threads(),
            plans: RwLock::new(HashMap::new()),
        })
    }

    /// Environment variable read at construction to preset the thread cap,
    /// mirroring `RS_TURBO_FORCE`: a testing knob so whole test-suite runs
    /// can be repeated under forced caps (e.g. `RS_TURBO_THREADS=2`,
    /// `RS_TURBO_THREADS=24`) without touching test code. Not part of the
    /// stable API beyond that purpose; an explicit
    /// [`with_max_threads`](Self::with_max_threads) call overrides it.
    const THREADS_ENV: &'static str = "RS_TURBO_THREADS";

    /// The construction-time thread cap: `RS_TURBO_THREADS` when set
    /// (panicking on unparsable values, like `RS_TURBO_FORCE`), else
    /// uncapped (auto sizing only).
    fn env_max_threads() -> usize {
        match std::env::var(Self::THREADS_ENV) {
            Ok(value) => match value.parse::<usize>() {
                Ok(n) => n.max(1),
                Err(_) => panic!(
                    "{}={value:?} is not a thread count (expected a positive integer)",
                    Self::THREADS_ENV
                ),
            },
            Err(std::env::VarError::NotPresent) => usize::MAX,
            Err(std::env::VarError::NotUnicode(raw)) => {
                panic!("{} has a non-unicode value {raw:?}", Self::THREADS_ENV)
            }
        }
    }

    /// Caps the number of threads an operation on this codec may use,
    /// **including the calling thread**, and returns the codec.
    ///
    /// The cap is exactly that — a cap, not a demand: the codec picks the
    /// actual thread count per operation from the operation's size, never
    /// exceeding the cap, [`std::thread::available_parallelism`], or one
    /// thread per 16 KiB of shard length, and small operations always run
    /// serially on the caller regardless of the cap. `1` forces every
    /// operation onto the calling thread (and never starts the worker
    /// pool); `0` is treated as `1`. The default (no call, and no
    /// `RS_TURBO_THREADS` environment override) is auto sizing with no
    /// additional cap.
    ///
    /// # Sharing a machine across many processes
    ///
    /// The default auto-sizing lets a single codec use every core, which is
    /// exactly right when the codec owns the machine. If instead many
    /// all-core codec processes run on one box at once — more processes than
    /// there are cores — then every all-cores thread pool (this one and Go's
    /// goroutine scheduler alike) is bounded by the total-work-over-cores
    /// floor, and per-operation latency rises accordingly; that is inherent
    /// to sharing the cores, not specific to this crate. When you
    /// oversubscribe deliberately, cap the pool (for example to
    /// `available_parallelism / n` for `n` concurrent codecs) so each
    /// process keeps a bounded, predictable slice of the machine.
    #[must_use]
    pub fn with_max_threads(mut self, max_threads: usize) -> Self {
        self.max_threads = max_threads.max(1);
        self
    }

    /// Testing hook: the effective thread cap
    /// ([`with_max_threads`](Self::with_max_threads) or the
    /// `RS_TURBO_THREADS` preset; `usize::MAX` = uncapped).
    #[doc(hidden)]
    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    /// Testing hook: the kernel level this codec selected at construction.
    #[doc(hidden)]
    pub fn kernel_kind(&self) -> KernelKind {
        self.kernel
    }

    /// Testing hook: direct access to this codec's kernel row operation
    /// (`outputs[o] = [accumulate base ^] XOR_i coeffs[o*I+i]·inputs[i]`),
    /// used by the layer-2 per-level exhaustive suites. Safe: the kernel
    /// level was verified supported when this codec was built, and the call
    /// panics (never anything worse) unless every row shares one length,
    /// `coeffs.len() == outputs.len() * inputs.len()`, and `outputs` and
    /// `inputs` each contain at most 256 rows (the kernels' fixed
    /// pointer-table capacity).
    #[doc(hidden)]
    pub fn raw_mul_add_rows(
        &self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
    ) {
        self.kernel
            .mul_add_rows(outputs, inputs, coeffs, accumulate);
    }

    /// Number of data shards this codec was configured with.
    pub fn data_shards(&self) -> usize {
        self.data_shards
    }

    /// Number of parity shards this codec was configured with.
    pub fn parity_shards(&self) -> usize {
        self.parity_shards
    }

    /// Total shard count (`data + parity`).
    pub fn total_shards(&self) -> usize {
        self.data_shards + self.parity_shards
    }

    /// Fills the parity shards from the data shards.
    ///
    /// `shards` must contain exactly `data + parity` equal-length shards:
    /// the data shards first (read), then the parity shards (overwritten).
    ///
    /// # Errors
    /// [`Error::WrongShardCount`], [`Error::ShardLengthMismatch`], or
    /// [`Error::EmptyShards`] (zero-length shards are rejected, matching
    /// `reed-solomon-erasure`). On error no shard is modified.
    pub fn encode(&self, shards: &mut [impl AsMut<[u8]>]) -> Result<(), Error> {
        let (k, m) = (self.data_shards, self.parity_shards);
        if shards.len() != k + m {
            return Err(Error::WrongShardCount);
        }
        let (data, parity) = shards.split_at_mut(k);
        let mut inputs: RowVec<&[u8]> = RowVec::new();
        for s in data.iter_mut() {
            inputs.push(AsMut::as_mut(s));
        }
        let mut outputs: RowVec<&mut [u8]> = RowVec::new();
        for s in parity.iter_mut() {
            outputs.push(AsMut::as_mut(s));
        }
        debug_assert!(inputs.as_slice().len() == k && outputs.as_slice().len() == m);
        self.encode_refs(inputs.as_slice(), outputs.as_mut_slice())
    }

    /// [`encode`](Self::encode) with data and parity in separate borrows:
    /// reads the `data` slices, overwrites the `parity` slices.
    ///
    /// # Errors
    /// Same as [`encode`](Self::encode).
    pub fn encode_sep(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) -> Result<(), Error> {
        if data.len() != self.data_shards || parity.len() != self.parity_shards {
            return Err(Error::WrongShardCount);
        }
        self.encode_refs(data, parity)
    }

    /// Shared validated core of `encode`/`encode_sep`.
    fn encode_refs(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) -> Result<(), Error> {
        let (k, m) = (self.data_shards, self.parity_shards);
        debug_assert!(data.len() == k && parity.len() == m);
        let len = data[0].len();
        if data.iter().any(|s| s.len() != len) || parity.iter().any(|s| s.len() != len) {
            return Err(Error::ShardLengthMismatch);
        }
        if len == 0 {
            return Err(Error::EmptyShards);
        }
        // Parity rows k..k+m of the systematic matrix are one contiguous
        // row-major coefficient block — exactly the kernel's shape. The
        // serial path consumes the per-encoder cached plan (PLAN.md 5A):
        // zero per-call operand setup on the hot-cache small-shard rows.
        let coeffs = self.matrix.row_block(k, k + m);
        let plan = par::plan(k, m, data[0].len(), self.max_threads);
        if plan.threads == 1 {
            self.kernel
                .mul_add_rows_encode(&self.enc_plan, parity, data, coeffs);
        } else {
            par::mul_add_rows_parallel(self.kernel, parity, data, coeffs, false, plan);
        }
        Ok(())
    }

    /// Runs one validated kernel row operation, serially or split across
    /// threads per the Phase 3 auto-threading plan (see the struct docs).
    /// Byte-identical results either way (asserted by the layer-6 suite).
    fn dispatch_rows(
        &self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
    ) {
        let plan = par::plan(
            inputs.len(),
            outputs.len(),
            outputs[0].len(),
            self.max_threads,
        );
        if plan.threads == 1 {
            self.kernel
                .mul_add_rows(outputs, inputs, coeffs, accumulate);
        } else {
            par::mul_add_rows_parallel(self.kernel, outputs, inputs, coeffs, accumulate, plan);
        }
    }

    /// Returns `Ok(true)` iff the parity shards are consistent with the data
    /// shards (i.e. re-encoding would reproduce them exactly).
    ///
    /// `shards` must contain all `data + parity` shards in order.
    /// Allocation-free: parity is recomputed and compared through a fixed
    /// stack chunk buffer.
    ///
    /// # Errors
    /// [`Error::WrongShardCount`], [`Error::ShardLengthMismatch`], or
    /// [`Error::EmptyShards`].
    pub fn verify(&self, shards: &[impl AsRef<[u8]>]) -> Result<bool, Error> {
        let (k, m) = (self.data_shards, self.parity_shards);
        if shards.len() != k + m {
            return Err(Error::WrongShardCount);
        }
        let mut refs: RowVec<&[u8]> = RowVec::new();
        for s in shards {
            refs.push(s.as_ref());
        }
        let refs = refs.as_slice();
        let len = refs[0].len();
        if refs.iter().any(|s| s.len() != len) {
            return Err(Error::ShardLengthMismatch);
        }
        if len == 0 {
            return Err(Error::EmptyShards);
        }
        let mismatch = AtomicBool::new(false);
        let plan = par::plan(k, m, len, self.max_threads);
        if plan.threads == 1 {
            return Ok(self.verify_range(refs, 0, len, &mismatch));
        }
        // Byte ranges are verified independently; any range mismatch makes
        // the whole answer false, and the shared flag lets other workers
        // bail out early (same short-circuit the serial loop has).
        par::execute(plan.threads, plan.chunks, &|c| {
            let (from, to) = par::chunk_range(len, plan.chunks, c);
            if !self.verify_range(refs, from, to, &mismatch) {
                mismatch.store(true, Ordering::Relaxed);
            }
        });
        Ok(!mismatch.load(Ordering::Relaxed))
    }

    /// Serial core of [`verify`](Self::verify) over byte positions
    /// `[from, to)`: recomputes each parity row through a fixed stack
    /// buffer and compares. Returns `false` on the first mismatching
    /// sub-chunk, or as soon as `mismatch` reports another worker already
    /// found one (the overall answer is already `false` then).
    fn verify_range(&self, refs: &[&[u8]], from: usize, to: usize, mismatch: &AtomicBool) -> bool {
        let (k, m) = (self.data_shards, self.parity_shards);
        let mut buf = [0u8; VERIFY_GROUP * VERIFY_CHUNK];
        let mut chunk_in: [&[u8]; MAX_TOTAL] = [EMPTY; MAX_TOTAL];
        let mut off = from;
        while off < to {
            if mismatch.load(Ordering::Relaxed) {
                return false;
            }
            let c = VERIFY_CHUNK.min(to - off);
            for (slot, s) in chunk_in.iter_mut().zip(&refs[..k]) {
                *slot = &s[off..off + c];
            }
            let mut p0 = 0;
            while p0 < m {
                let g = (m - p0).min(VERIFY_GROUP);
                {
                    let mut outs: RowVec<&mut [u8]> = RowVec::new();
                    for chunk in buf.as_chunks_mut::<VERIFY_CHUNK>().0.iter_mut().take(g) {
                        outs.push(&mut chunk[..c]);
                    }
                    self.kernel.mul_add_rows(
                        outs.as_mut_slice(),
                        &chunk_in[..k],
                        self.matrix.row_block(k + p0, k + p0 + g),
                        false,
                    );
                }
                for (r, chunk) in buf.as_chunks::<VERIFY_CHUNK>().0.iter().take(g).enumerate() {
                    if chunk[..c] != refs[k + p0 + r][off..off + c] {
                        return false;
                    }
                }
                p0 += g;
            }
            off += c;
        }
        true
    }

    /// Restores all missing shards (data and parity) in place.
    ///
    /// Each element is `(buffer, present)`. Present shards are read; missing
    /// shards must already have buffers of exactly the shard length, are
    /// filled in place, and get their flag set to `true` on success. With
    /// nothing missing this is a no-op success; shards are never reallocated
    /// or resized.
    ///
    /// # Errors
    /// [`Error::WrongShardCount`], [`Error::ShardLengthMismatch`] (all
    /// buffers, missing ones included, must share one length),
    /// [`Error::EmptyShards`], or [`Error::NotEnoughShards`] when fewer than
    /// `data` shards are present (shards and flags are left untouched).
    pub fn reconstruct(
        &self,
        shards: &mut [(impl AsRef<[u8]> + AsMut<[u8]>, bool)],
    ) -> Result<(), Error> {
        self.reconstruct_impl(shards, false)
    }

    /// Like [`reconstruct`](Self::reconstruct) but restores only the data
    /// shards; missing parity shards keep `present == false` and their
    /// buffers are not modified.
    ///
    /// # Errors
    /// Same as [`reconstruct`](Self::reconstruct).
    pub fn reconstruct_data(
        &self,
        shards: &mut [(impl AsRef<[u8]> + AsMut<[u8]>, bool)],
    ) -> Result<(), Error> {
        self.reconstruct_impl(shards, true)
    }

    fn reconstruct_impl<T: AsRef<[u8]> + AsMut<[u8]>>(
        &self,
        shards: &mut [(T, bool)],
        data_only: bool,
    ) -> Result<(), Error> {
        let (k, m) = (self.data_shards, self.parity_shards);
        if shards.len() != k + m {
            return Err(Error::WrongShardCount);
        }
        let len = shards[0].0.as_ref().len();
        if shards.iter().any(|(s, _)| s.as_ref().len() != len) {
            return Err(Error::ShardLengthMismatch);
        }
        if len == 0 {
            return Err(Error::EmptyShards);
        }

        let mut present = 0usize;
        let mut missing_data = 0usize;
        let mut key: PresentSet = [0; 4];
        for (idx, (_, ok)) in shards.iter().enumerate() {
            if *ok {
                present += 1;
                key[idx / 64] |= 1 << (idx % 64);
            } else if idx < k {
                missing_data += 1;
            }
        }
        let missing_parity = (k + m) - present - missing_data;
        if missing_data == 0 && (data_only || missing_parity == 0) {
            return Ok(());
        }
        if present < k {
            return Err(Error::NotEnoughShards);
        }

        // Every missing shard — data and parity alike — is a fixed linear
        // combination of the first k present shards, and the cached plan
        // holds all those coefficient rows as one contiguous block (data
        // rows first, then parity rows; both ascending). One kernel call
        // regenerates everything: no second pass over the data for parity.
        let plan = self.decode_plan(key);
        debug_assert_eq!(plan.missing_data, missing_data);
        debug_assert_eq!(plan.missing_parity, missing_parity);
        let rows = if data_only {
            &plan.rows[..missing_data * k]
        } else {
            &plan.rows[..]
        };
        let mut inputs: RowVec<&[u8]> = RowVec::new();
        let mut outputs: RowVec<&mut [u8]> = RowVec::new();
        for (idx, (buf, ok)) in shards.iter_mut().enumerate() {
            if *ok {
                if inputs.as_slice().len() < k {
                    inputs.push(T::as_ref(buf));
                }
            } else if idx < k || !data_only {
                // Plan rows and outputs share the same ascending shard
                // order (all missing data indices precede all missing
                // parity indices), so row j of the block targets
                // outputs[j].
                outputs.push(T::as_mut(buf));
            }
        }
        debug_assert!(inputs.as_slice().len() == k && outputs.as_slice().len() * k == rows.len());
        self.dispatch_rows(outputs.as_mut_slice(), inputs.as_slice(), rows, false);
        for (_, ok) in shards[..k].iter_mut() {
            *ok = true;
        }
        if !data_only {
            for (_, ok) in shards[k..].iter_mut() {
                *ok = true;
            }
        }
        Ok(())
    }

    /// Fetches (or computes and caches) the decode plan for an erasure
    /// pattern. The only allocating path reachable from reconstruction, and
    /// only on the first sighting of a pattern.
    ///
    /// Strategy (PLAN.md 5B), measured on the Arrow Lake reference box at
    /// 4 KB shards, single thread, medians of a pinned steady-state loop:
    ///
    /// - `RwLock<HashMap>` (this code): 10+4 reconstruct 710 ns with one
    ///   hot pattern, 778 ns rotating all 1,001 four-missing patterns
    ///   (every pattern cached), 1.55 µs first sighting (plan build);
    ///   4+2 reconstruct ~172 ns.
    /// - No cache (recompute per call): 1.24 µs hot / 1.46 µs rotating at
    ///   10+4 (+74%), 260 ns at 4+2 (+51%, behind klauspost) — rejected.
    /// - `HashMap` with a cheap multiply-fold hasher instead of SipHash:
    ///   724 ns hot / 787 ns rotating — indistinguishable (the lookup
    ///   cost is the lock and `Arc` traffic, not hashing) — rejected as
    ///   added code for no measured gain.
    ///
    /// The rotating scenario shows the unbounded map stays fast at
    /// realistic pattern populations (an entry is ~100 bytes; even the
    /// full 1,470-pattern population of a 10+4 code is ~150 KB).
    fn decode_plan(&self, key: PresentSet) -> Arc<DecodePlan> {
        if let Some(plan) = self
            .plans
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Arc::clone(plan);
        }
        let plan = Arc::new(self.build_plan(&key));
        let mut map = self.plans.write().unwrap_or_else(PoisonError::into_inner);
        // Two racing threads compute identical plans; keep whichever landed.
        Arc::clone(map.entry(key).or_insert(plan))
    }

    fn build_plan(&self, key: &PresentSet) -> DecodePlan {
        let k = self.data_shards;
        let total = k + self.parity_shards;
        let present = |idx: usize| (key[idx / 64] >> (idx % 64)) & 1 == 1;
        // The k source rows: first k present shards, ascending — must match
        // the input-gathering order in `reconstruct_impl`.
        let mut chosen = Vec::with_capacity(k);
        for idx in 0..total {
            if present(idx) {
                chosen.push(idx);
                if chosen.len() == k {
                    break;
                }
            }
        }
        debug_assert_eq!(chosen.len(), k);
        // chosen_values = sub × data  =>  data = sub⁻¹ × chosen_values.
        let sub = self.matrix.select_rows(&chosen);
        let inverted = sub.invert().expect(
            "any k rows of the systematic matrix are invertible (MDS; see matrix::systematic)",
        );
        let mut rows = Vec::new();
        let mut missing_data = 0;
        for d in 0..k {
            if !present(d) {
                rows.extend_from_slice(inverted.row(d));
                missing_data += 1;
            }
        }
        // Missing parity over the same present shards: parity_p = row_p ×
        // data = (row_p × sub⁻¹) × chosen_values, so the coefficient row is
        // the vector-matrix product of the encoding row with the inverse.
        let mut missing_parity = 0;
        for p in k..total {
            if !present(p) {
                let prow = self.matrix.row(p);
                for j in 0..k {
                    let mut acc = 0u8;
                    for (d, &pc) in prow.iter().enumerate() {
                        acc ^= gf::mul(pc, inverted.get(d, j));
                    }
                    rows.push(acc);
                }
                missing_parity += 1;
            }
        }
        DecodePlan {
            rows,
            missing_data,
            missing_parity,
        }
    }
}
