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
//! unseen erasure pattern memoizes one inverted matrix). Large operations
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

mod gf;
mod kernels;
mod matrix;
mod par;
mod rs;

pub use rs::{Error, ReedSolomon};

#[doc(hidden)]
pub use kernels::KernelKind;
