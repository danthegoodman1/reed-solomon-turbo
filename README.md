# reed-solomon-turbo

Fast, dependency-free systematic Reed-Solomon erasure coding over GF(2^8) for
Rust: `k` data + `m` parity shards with `k >= 1`, `m >= 1`, `k + m <= 256`,
byte-compatible with [klauspost/reedsolomon](https://github.com/klauspost/reedsolomon)
and `reed-solomon-erasure` (the Backblaze systematic Vandermonde matrix
construction, verified against klauspost golden vectors). This is the Phase 1
scalar core with the final public API (`encode`, `encode_sep`, `verify`,
`reconstruct`, `reconstruct_data`); SIMD kernels (SSSE3/AVX2/GFNI/AVX-512/NEON)
and automatic multithreading land in later phases. Dual-licensed
MIT OR Apache-2.0.
