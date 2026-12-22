//! Fast systematic Reed-Solomon erasure coding over GF(2^8).
//!
//! Splits data into `k` data shards plus `m` parity shards (`k >= 1`,
//! `m >= 1`, `k + m <= 256`); any `k` of the `k + m` shards recover
//! everything. Uses the Backblaze systematic Vandermonde matrix over
//! GF(2^8)/0x11D and is byte-compatible with `klauspost/reedsolomon` (Go)
//! and `reed-solomon-erasure`: the same data yields the same parity.
//!
//! Zero runtime dependencies. All methods take `&self` and are thread-safe;
//! hot paths are allocation-free (the first reconstruction of a previously
//! unseen erasure pattern memoizes its decode coefficients). Large operations
//! are automatically split across threads — byte-identical results at any
//! thread count, capped via [`ReedSolomon::with_max_threads`]; small
//! operations always stay on the calling thread.
//!
//! ```
//! use reed_solomon_turbo::ReedSolomon;
//!
//! let rs = ReedSolomon::new(4, 2)?;
//! // 4 data shards followed by 2 parity shards, all the same length.
//! let mut shards: Vec<Vec<u8>> = (0..6).map(|i| vec![i as u8; 16]).collect();
//! rs.encode(&mut shards)?;
//! assert!(rs.verify(&shards)?);
//!
//! // Lose any two shards; buffers for missing shards must exist at the
//! // correct length and are filled in place.
//! let mut have: Vec<(Vec<u8>, bool)> =
//!     shards.iter().cloned().map(|s| (s, true)).collect();
//! have[1] = (vec![0u8; 16], false);
//! have[5] = (vec![0u8; 16], false);
//! rs.reconstruct(&mut have)?;
//! for (i, (shard, present)) in have.iter().enumerate() {
//!     assert!(*present);
//!     assert_eq!(shard, &shards[i]);
//! }
//! # Ok::<(), reed_solomon_turbo::Error>(())
//! ```
//!
//! # Performance
//!
//! On the reference machine (Arrow Lake, 24 cores, AVX2+GFNI, no AVX-512),
//! single-process throughput beats Go's `klauspost/reedsolomon` on every
//! configuration measured by the project gate (per-cell median of three
//! full runs, 40 cells). Encode examples, default auto-threaded mode with a
//! pooled shard layout: 50+20 at 256 KB shards 230 µs vs 906 µs; 10+30 at
//! 1 MB 146 µs vs 905 µs; 4+2 at 16 MB 1.125 ms vs 2.006 ms; 4+2 at 4 KB
//! 123 ns vs 133 ns. The reproducible `compare/` harness in the source
//! tree, and the tables and caveats in the crate `README`, give the full
//! picture (including the naive-allocation small-shard note and the
//! many-process oversubscription caveat).
//!
//! # Architectures and SIMD
//!
//! One row kernel is implemented at several SIMD levels, and the fastest one
//! the running CPU supports is selected once, at [`ReedSolomon::new`]:
//! AVX-512+GFNI, AVX2+GFNI, AVX2, or SSSE3 on `x86_64` (with a scalar
//! fallback); NEON on `aarch64` (the architectural baseline there, so
//! effectively always); and a portable scalar kernel on every other target.
//! Every level's correctness is certified in CI — natively, plus Intel SDE
//! for the AVX-512 kernel and QEMU user-mode for the aarch64/NEON kernel.
//!
//! # Algorithms
//!
//! Every operation can use the coefficient matrix (one product per input and
//! output shard pair) or an additive FFT (about `n·log2 n` products for `n`
//! shards). Both produce identical bytes. [`Algorithm::Auto`], the default,
//! picks the faster one for the shard counts, SIMD level and number of missing
//! shards; [`ReedSolomon::with_algorithm`] overrides it.
//!
//! # Worker-pool lifecycle
//!
//! The worker pool is created lazily on the first parallel operation and
//! parked when idle. After a parallel operation the workers briefly busy-wait
//! (a few milliseconds, yielding their core to any other runnable thread)
//! before parking, so back-to-back operations reuse hot workers and pay no
//! thread-wake or C-state exit latency on the critical path; a serial phase
//! or an idle codec parks and consumes no CPU. A codec capped to a single
//! thread with [`ReedSolomon::with_max_threads`] never starts the pool.

// `unsafe` is denied crate-wide and re-allowed only inside two audited
// islands, each with its own contract class:
// - the SIMD kernel modules (`src/kernels/*`): raw-pointer vector loops
//   whose contract is "stay within slice bounds validated by safe
//   callers"; certified by the exhaustive/routing suites, Miri (scalar),
//   SDE (AVX-512), QEMU (aarch64/NEON), and fuzz+ASan;
// - the threading module (`src/par.rs`): lifetime-erased job/closure
//   pointers plus a completion protocol over disjoint byte-range chunks
//   (submitting calls never return before every chunk finished);
//   certified by Miri (scoped-thread substitute exercising the same
//   splitter and raw re-slicing) and ThreadSanitizer
//   (`scripts/tsan-test.sh`).
// The remaining modules carry `#![forbid(unsafe_code)]`.
#![deny(unsafe_code)]
#![warn(missing_docs)]

mod fft;
mod gf;
mod kernels;
mod matrix;
mod par;
mod rs;

pub use rs::{Algorithm, Error, ReedSolomon};

#[doc(hidden)]
pub use kernels::KernelKind;
