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
//! unseen erasure pattern memoizes one inverted matrix).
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

// `unsafe` is denied crate-wide and re-allowed only inside the SIMD kernel
// modules (`src/kernels/*`), each of which documents its safety contract.
// The non-kernel modules additionally carry `#![forbid(unsafe_code)]`.
#![deny(unsafe_code)]
#![warn(missing_docs)]

mod gf;
mod kernels;
mod matrix;
mod rs;

pub use rs::{Error, ReedSolomon};

#[doc(hidden)]
pub use kernels::KernelKind;
