# reed-solomon-turbo

[![crates.io](https://img.shields.io/crates/v/reed-solomon-turbo.svg)](https://crates.io/crates/reed-solomon-turbo)
[![docs.rs](https://img.shields.io/docsrs/reed-solomon-turbo)](https://docs.rs/reed-solomon-turbo)
[![CI](https://github.com/danthegoodman1/reed-solomon-turbo/actions/workflows/ci.yml/badge.svg)](https://github.com/danthegoodman1/reed-solomon-turbo/actions/workflows/ci.yml)
[![license: MIT OR Apache-2.0](https://img.shields.io/crates/l/reed-solomon-turbo.svg)](#license)

Fast, dependency-free **systematic Reed-Solomon erasure coding** over GF(2^8)
for Rust. Split data into `k` data shards plus `m` parity shards
(`k >= 1`, `m >= 1`, `k + m <= 256`); any `k` of the `k + m` shards recover
everything.

- **Zero runtime dependencies.** Pure Rust, `std` only.
- **Wire-compatible** with [`klauspost/reedsolomon`](https://github.com/klauspost/reedsolomon)
  (Go) and [`reed-solomon-erasure`](https://crates.io/crates/reed-solomon-erasure):
  the Backblaze systematic Vandermonde matrix over GF(2^8)/0x11D, so identical
  data yields **byte-identical** parity.
- **SIMD everywhere it counts:** runtime-detected AVX-512+GFNI / AVX2+GFNI /
  AVX2 / SSSE3 on x86-64, NEON on aarch64, portable scalar elsewhere.
- **Automatic multithreading** that stays byte-identical at any thread count,
  with a hot, self-parking worker pool. Small operations stay on the calling
  thread.
- **Fast wide codes.** An additive FFT encodes, verifies and reconstructs codes
  such as 128+128 in O(n log n), with the same bytes as the matrix; see
  [Algorithms](#algorithms).
- **Allocation-free hot paths.** All methods take `&self` and are thread-safe.
- **Beats Go's `klauspost/reedsolomon`** single-process on every configuration
  measured by the project gate (40 / 40, median-of-3); see
  [Performance](#performance) for the numbers and the caveats (naive
  small-shard allocation, Apple Silicon high-parity encode, many-process
  oversubscription).
- Dual-licensed **MIT OR Apache-2.0**. MSRV **1.89**.

## Install

```toml
[dependencies]
reed-solomon-turbo = "0.1"
```

## Quickstart

```rust
use reed_solomon_turbo::ReedSolomon;

// 4 data shards + 2 parity shards; any 4 of the 6 recover the data.
let rs = ReedSolomon::new(4, 2)?;

// All shards must be the same length. Data first, then the parity buffers.
let mut shards: Vec<Vec<u8>> = (0..6).map(|i| vec![i as u8; 4096]).collect();
rs.encode(&mut shards)?;            // fills the 2 parity shards
assert!(rs.verify(&shards)?);       // parity is consistent

// Lose any two shards. Missing buffers must exist at the correct length;
// they are refilled in place and their `present` flag is set to true.
let mut have: Vec<(Vec<u8>, bool)> =
    shards.iter().cloned().map(|s| (s, true)).collect();
have[1].1 = false; // a data shard is gone
have[5].1 = false; // a parity shard is gone
rs.reconstruct(&mut have)?;

for (i, (shard, present)) in have.iter().enumerate() {
    assert!(*present);
    assert_eq!(shard, &shards[i]);
}
# Ok::<(), reed_solomon_turbo::Error>(())
```

A runnable version is in [`examples/encode_reconstruct.rs`](examples/encode_reconstruct.rs):

```console
cargo run --example encode_reconstruct
```

## API overview

Construct one `ReedSolomon` and reuse it; every method takes `&self` and is
safe to call concurrently.

| Method | Purpose |
| --- | --- |
| `ReedSolomon::new(data, parity)` | Build a codec; selects the best SIMD kernel for this CPU once. |
| `with_max_threads(n)` | Cap threads per operation (caller included); `1` pins to the calling thread. Returns the codec. |
| `with_algorithm(a)` | Choose `Algorithm::Auto` (default), `Matrix` or `Fft`; affects speed only. Returns the codec. |
| `encode(&mut shards)` | Fill the `parity` shards from the `data` shards (data shards first, in place). |
| `encode_sep(data, parity)` | `encode` with data and parity in separate borrows. |
| `verify(&shards) -> bool` | Check parity is consistent with the data (allocation-free). |
| `reconstruct(&mut shards)` | Restore all missing shards (data **and** parity) in place. |
| `reconstruct_data(&mut shards)` | Restore only the missing data shards. |
| `data_shards()` / `parity_shards()` / `total_shards()` | Configuration accessors. |

Errors are the single [`Error`] enum (`InvalidShardCounts`, `WrongShardCount`,
`EmptyShards`, `ShardLengthMismatch`, `NotEnoughShards`); on error no shard is
modified. Zero-length shards are rejected, matching `reed-solomon-erasure`.

Reconstruction memoizes one decode plan per distinct erasure pattern the
first time that pattern is seen; every subsequent reconstruction of that
pattern is allocation-free.

## Compatibility (wire format & matrix)

The encoding matrix is the **systematic Backblaze Vandermonde** construction
over GF(2^8) with the reducing polynomial `0x11D` — bit-for-bit the same field
and matrix used by `klauspost/reedsolomon` and `reed-solomon-erasure`. The top
`k` rows are the identity (systematic: data shards are stored verbatim) and the
bottom `m` rows generate parity.

Because the field and matrix match, **parity produced by this crate is
byte-identical** to those libraries for the same data, and shards written by
one can be reconstructed by another. This is enforced by golden vectors
generated from klauspost and by a differential fuzzer against
`reed-solomon-erasure` (see [Correctness](#correctness--certification)).

## Architecture & SIMD support

One row kernel — `out[o] ^= sum_i coeff[o,i] * in[i]` over GF(2^8) — is
implemented at several levels. `ReedSolomon::new` detects the CPU once and
picks the fastest supported level; every later call statically dispatches
through a single `match`.

| Target | Levels (fastest first) |
| --- | --- |
| `x86_64` | AVX-512+GFNI → AVX2+GFNI → AVX2 → SSSE3 → scalar |
| `aarch64` | NEON → scalar (NEON is the architectural baseline, so effectively always) |
| everything else | portable scalar |

You can force a level for testing with the `RS_TURBO_FORCE` environment
variable (`scalar`, `ssse3`, `avx2`, `gfni`, `avx512`, `neon`); it is read once
at construction and is not part of the stable API.

> **AVX-512 note.** The cache-set-conflict-avoiding "robust" kernel route —
> the one that removes the naive-allocation small-shard sensitivity described
> below — exists **only in the AVX2+GFNI kernel**. Real AVX-512 hardware
> retains the pre-hardening naive-layout sensitivity. The batched-input route
> for more than 64 data shards is likewise AVX2+GFNI only. The reference machine has
> no AVX-512, so the AVX-512+GFNI kernel is certified for **correctness** under
> Intel SDE and its **performance has only been validated opportunistically**,
> not on native AVX-512 silicon.

### Algorithms

Every operation has two implementations that produce identical bytes:

- **Matrix:** one product per input and output shard pair, `k·m` for an encode.
  Fastest for narrow codes.
- **FFT:** an additive FFT (Lin–Chung–Han) needing about `n·log2 n` products
  for `n` shards. Fastest for wide codes.

`Algorithm::Auto` picks per codec from the shard counts and SIMD level. On
AVX2+GFNI it uses the FFT from 16 data shards up, once there is enough parity:
16+16, 50+20 and 200+56 qualify, 10+4 and 10+30 stay on the matrix. Without
GFNI, products cost more and the FFT starts sooner, at 12+4 on AVX2. AVX-512 and
NEON always use the matrix under `Auto`, because the FFT has yet to be
timed on that hardware. If you run wide codes there, measure both:

```rust
use reed_solomon_turbo::{Algorithm, ReedSolomon};

let rs = ReedSolomon::new(128, 128)?.with_algorithm(Algorithm::Fft);
# Ok::<(), reed_solomon_turbo::Error>(())
```

Reconstruction chooses per erasure pattern. FFT decoding costs about the same
however few shards are missing, so `Auto` uses it for heavy loss on wide codes:
on AVX2+GFNI, 128+128 with about 60 or more shards missing.

## Performance

In the realistic single-process case — one codec using
the machine — `reed-solomon-turbo` beats Go's `klauspost/reedsolomon`
decisively. The pre-registered project gate (per-cell **median of three** full
benchmark runs on the reference box: Arrow Lake, 24 cores, AVX2+GFNI, no
AVX-512) is **40 / 40 strict single-process wins** vs Go, across both shard
layouts, both threading modes, and encode + reconstruct.

We do **not** claim turbo beats Go on every possible scenario; the many-process
oversubscription caveat below applies.

### Single-process, default (automatic threading), pooled shard layout

Median of three runs; time is per operation, lower is better. "Faster" is
Go median ÷ turbo median.

| Config (data+parity @ shard) | Op | turbo | Go | turbo faster |
| --- | --- | --- | --- | --- |
| 4+2 @ 4 KB | encode | 123 ns | 133 ns | 1.08x |
| 4+2 @ 4 KB | reconstruct | 178 ns | 617 ns | 3.47x |
| 4+2 @ 16 MB | encode | 1.125 ms | 2.006 ms | 1.78x |
| 4+2 @ 16 MB | reconstruct | 1.186 ms | 1.937 ms | 1.63x |
| 10+4 @ 1 MB | encode | 85.9 µs | 222.8 µs | 2.59x |
| 10+4 @ 1 MB | reconstruct | 45.9 µs | 109.5 µs | 2.39x |
| 10+30 @ 1 MB | encode | 146.4 µs | 905.0 µs | 6.18x |
| 10+30 @ 1 MB | reconstruct | 52.4 µs | 192.1 µs | 3.67x |
| 50+20 @ 256 KB | encode | 230.4 µs | 905.8 µs | 3.93x |
| 50+20 @ 256 KB | reconstruct | 56.8 µs | 188.3 µs | 3.32x |

### Single-process, single-threaded (`with_max_threads(1)` vs `WithMaxGoroutines(1)`)

The pure per-core algorithmic comparison — turbo wins every cell here too:

| Config | Op | turbo | Go | turbo faster |
| --- | --- | --- | --- | --- |
| 4+2 @ 16 MB | encode | 1.821 ms | 2.696 ms | 1.48x |
| 10+4 @ 1 MB | encode | 226.4 µs | 273.4 µs | 1.21x |
| 10+30 @ 1 MB | encode | 1.463 ms | 2.116 ms | 1.45x |
| 50+20 @ 256 KB | encode | 1.382 ms | 1.859 ms | 1.35x |
| 50+20 @ 256 KB | reconstruct | 249.3 µs | 284.0 µs | 1.14x |

### Naive (real-user) allocation — one plain `Vec` per shard

Most callers allocate shards as independent `Vec<u8>`s. Turbo wins the median
on every cell in that layout too (default mode; median of three):

| Config | Op | turbo | Go | turbo faster |
| --- | --- | --- | --- | --- |
| 4+2 @ 16 MB | encode | 1.157 ms | 1.906 ms | 1.65x |
| 10+4 @ 1 MB | encode | 85.9 µs | 223.4 µs | 2.60x |
| 10+30 @ 1 MB | encode | 155.8 µs | 1.028 ms | 6.60x |
| 50+20 @ 256 KB | encode | 253.8 µs | 769.3 µs | 3.03x |
| 50+20 @ 256 KB | reconstruct | 58.3 µs | 179.2 µs | 3.07x |

> **Naive small-shard note.** With plain per-shard allocation, turbo's
> hot-loop floor on the tiny **4 KB** encode is roughly **3–4% behind Go**,
> because glibc hands large allocations a constant 16-byte chunk offset that
> lands every shard on the same L1 cache sets; with **32-byte-aligned buffers
> turbo is at or ahead of Go**. On the gate's median statistic turbo still
> wins the 4 KB cell (the staggered 4 KB encode wins outright at 123 ns vs
> 133 ns); the naive 4 KB row carries a ratified ≤ 1.10x allowance for that
> min-level near-tie rather than a strict-win requirement.

### Wide codes

The FFT against this crate's own matrix path on the reference box, encode,
pooled layout. `Auto` picks the FFT for every row here.

| Config | 1 thread: matrix | FFT | | Auto threads: matrix | FFT | |
| --- | --- | --- | --- | --- | --- | --- |
| 32+32 @ 64 KB | 321 µs | 198 µs | 1.6x | 108 µs | 66 µs | 1.6x |
| 64+64 @ 64 KB | 1.29 ms | 418 µs | 3.1x | 731 µs | 126 µs | 5.8x |
| 128+128 @ 64 KB | 4.65 ms | 1.07 ms | 4.4x | 1.39 ms | 299 µs | 4.7x |
| 200+56 @ 64 KB | 3.17 ms | 947 µs | 3.4x | 1.87 ms | 317 µs | 5.9x |
| 64+64 @ 1 MB | 21.6 ms | 8.05 ms | 2.7x | 3.45 ms | 2.51 ms | 1.4x |
| 128+128 @ 1 MB | 77.5 ms | 20.7 ms | 3.7x | 11.4 ms | 6.50 ms | 1.7x |
| 200+56 @ 1 MB | 55.2 ms | 19.6 ms | 2.8x | 11.2 ms | 5.31 ms | 2.1x |

At 1 MB with every core busy, memory bandwidth limits both. Verify gains
nearly as much as encode. Rebuilding the most shards a code can lose, on one
thread at 64 KB, gains 1.2x at 64+64, 1.5x at 200+56 and 2.1x at 128+128.

### Apple Silicon (aarch64 / NEON)

The gate above is the x86 reference box. On an M3 Max (NEON; Apple Silicon has
no GFNI), across three `./compare/run.sh` runs turbo wins **39 of 40** cells —
every single-threaded cell and every default-mode cell but one. Representative
default-mode, pooled-layout medians (turbo vs Go `klauspost/reedsolomon`):

| Config (data+parity @ shard) | Op | turbo | Go | turbo faster |
| --- | --- | --- | --- | --- |
| 4+2 @ 4 KB | encode | 583 ns | 1.92 µs | 3.3x |
| 4+2 @ 16 MB | encode | 726 µs | 1.047 ms | 1.44x |
| 10+4 @ 1 MB | encode | 117 µs | 155 µs | 1.32x |
| 10+30 @ 1 MB | encode | 540 µs | 781 µs | 1.45x |
| 50+20 @ 256 KB | reconstruct | 110 µs | 138 µs | 1.25x |

The one cell turbo does not win on the median is **50+20 @ 256 KB encode in
default mode** (~1.1–1.2x behind Go across the three runs). It is the most
compute-heavy config — 1000 GF products per byte, and without GFNI the NEON
kernel leans on table lookups — and the gap is scheduling variance, not kernel
speed: turbo's *minimum* on that cell beats Go's in every run (~585 µs vs
~610 µs), and single-threaded (`with_max_threads(1)`) turbo wins it outright.
The pool's wake/scheduling constants are tuned for the x86 reference box and do
not yet account for Apple Silicon's performance/efficiency-core split. Run
`./compare/run.sh` on your own machine for local numbers.

### Multi-process

Run as many independent codec processes, turbo **wins the median at every
concurrency level tested** (1, 4, and 12 processes).

> **Heavy-oversubscription caveat.** When *more* all-core
> codec processes run than the machine has cores, **both** turbo and Go are
> bounded by the same total-work-over-cores floor, and latency rises into the
> multiple-millisecond range. There, Go's goroutine scheduler has the shorter
> worst-case tail, while turbo keeps the lower median. This is inherent to any
> all-cores thread pool, not a turbo defect. If you share a box across many
> codec processes, bound the pool with
> [`with_max_threads`](https://docs.rs/reed-solomon-turbo/latest/reed_solomon_turbo/struct.ReedSolomon.html#method.with_max_threads)
> (for example to `available_parallelism / n` for `n` concurrent codecs).

### Worker-pool behavior

After a parallel operation, worker threads briefly busy-wait (a few
milliseconds, yielding their core to any other runnable thread) before parking,
so back-to-back operations reuse hot workers and pay no wake or C-state exit
latency on the critical path; a serial phase or an idle codec parks and
consumes no CPU. Small operations run serially on the caller and never touch
the pool; a codec built with `with_max_threads(1)` never starts it at all.

## Correctness & certification

Reed-Solomon is unforgiving: a wrong-but-plausible matrix encodes fine and only
fails on specific erasure patterns. This crate is certified in depth, and the
`unsafe` used by the SIMD kernels and the thread pool is confined to two
audited modules.

- **86 tests** (84 unit/integration functions plus two doc examples), run
  under **every kernel level** the CPU supports via a forced per-level matrix
  (`scalar`, `ssse3`, `avx2`, `gfni`, `avx512`, `neon`).
- **FFT against matrix:** the FFT's coefficients equal the matrix's for all
  32,640 valid shard counts, and its SIMD executors match the scalar matrix
  kernel at every level, tail length and thread cap tested.
- **Golden differential** vs `klauspost/reedsolomon`: byte-identity against
  vectors generated from the Go library across many `(k, m)` shapes and shard
  lengths.
- **Independent contract + differential** vs `reed-solomon-erasure`: encode →
  erase any ≤ m shards → reconstruct → exact equality, checked without sharing
  an oracle lineage.
- **MDS / erasure sweeps:** exhaustive erasure patterns where feasible (all 21
  at 4+2, all 1,470 at 10+4) plus thousands of seeded random patterns at larger
  shapes.
- **Threading determinism:** byte-identical output at thread caps 1, 2, auto,
  and machine-max, with concurrent callers sharing one codec.
- **Miri** (scalar path — UB detection), **ThreadSanitizer** (the pool and
  splitter under many interleavings), **Intel SDE** (the AVX-512+GFNI kernel,
  bit-exact), **QEMU aarch64** (the NEON kernel), and a **libFuzzer differential
  fuzzer** against `reed-solomon-erasure`.

CI runs fmt, clippy (`-D warnings`), the test matrix on Linux x86-64, Linux
arm64, and macOS arm64, the forced per-level matrix, an MSRV build, Miri, the
SDE AVX-512 job, and the pinned-QEMU aarch64 job on every push and PR.

## Benchmark it yourself

The [`compare/`](compare/) directory is a **self-contained** Go-vs-Rust
harness — clone the crate and run one script:

```console
./compare/run.sh
```

It builds the Go `klauspost/reedsolomon` runner and the turbo runner, runs each
one sequentially (never concurrently — memory-bandwidth contention would
invalidate the numbers), and prints a merged markdown table (also saved under
`compare/results/<timestamp>/`). Both binaries use the identical protocol: the
five configs above, a ~300 ms clock warmup plus a ~100 ms serial warmup tail,
median-of-N timing (with the hot-loop min reported for the nanosecond-scale
4 KB rows), the `BENCH_LAYOUT` (`staggered` / `naive`) and `BENCH_SECTION`
(`default` / `single`) knobs. Requires a Rust toolchain and Go; see
[`compare/README.md`](compare/README.md).

Run it on an otherwise-idle machine for meaningful results.

## Minimum supported Rust version

**Rust 1.89.** Raising the MSRV is treated as a minor-version change.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution you
intentionally submit for inclusion in this crate, as defined in the Apache-2.0
license, shall be dual-licensed as above, without any additional terms or
conditions.
