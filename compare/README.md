# compare — reproduce the benchmarks yourself

A **self-contained** Go-vs-Rust benchmark for `reed-solomon-turbo`. It is not
part of the published crate; it exists so you can reproduce the numbers in the
top-level [README](../README.md) on your own hardware.

```console
./compare/run.sh
```

That builds both runners, runs them sequentially, and writes a merged markdown
table to `compare/results/<UTC timestamp>/table.md` (also printed to stdout).

## Requirements

- A Rust toolchain (`cargo`) — the Rust runner depends on the crate by path.
- Go (for the `klauspost/reedsolomon` runner; pinned to v1.14.1 via
  `go/go.mod`).
- Python 3 (to merge the tables).
- Run on an **otherwise-idle machine**. Never run two benchmarks at once —
  they contend for memory bandwidth and invalidate each other. `run.sh` always
  runs sequentially.

## What it measures

Five configurations (data + parity @ shard size), encode and reconstruct:

| Config | Shard size |
| --- | --- |
| 4+2 | 4 KB |
| 4+2 | 16 MB |
| 10+4 | 1 MB |
| 10+30 | 1 MB |
| 50+20 | 256 KB |

Both runners use the identical protocol:

- 3 warmup iterations, then N timed iterations; report **min + median**; GB/s
  is data bytes (data shards x shard size) over the median. The tiny 4 KB rows
  publish the hot-loop min next to the median.
- A ~300 ms clock warmup (steady-state CPU frequency) plus a ~100 ms
  single-thread serial warmup tail (scheduler placement of the main thread
  converges) before any measurement.
- Reconstruct scenario: lose 1 data + 1 parity shard each iteration; buffers
  are reused (no allocation in the timed loop).

## Knobs (environment variables, honored identically by both runners)

- `BENCH_LAYOUT=staggered` (default) or `naive`. `staggered` carves shards
  from one pooled allocation with a 64-byte page-offset stagger, removing
  allocator cache-set-aliasing artifacts equally from both languages; `naive`
  allocates one plain buffer per shard, exactly as a real user does. `run.sh`
  runs both and prints one table section per layout.
- `BENCH_SECTION=default` or `single`. `default` uses automatic threading
  (turbo) / auto goroutines (Go); `single` pins to one thread
  (`with_max_threads(1)` / `WithMaxGoroutines(1)`). `run.sh` runs each section
  as its own process so every section starts from a fresh hot state. Unset runs
  both sections back-to-back.

## Layout

```
compare/
  run.sh            orchestrates builds + sequential runs + merge
  merge_table.py    merges raw outputs into a markdown table
  rust/             turbo runner (path-dependency on the crate)
  go/               klauspost/reedsolomon runner (pinned go.mod/go.sum)
```

## Running a single side by hand

```console
# turbo, naive layout, single-thread section:
cd compare/rust
BENCH_LAYOUT=naive BENCH_SECTION=single cargo run --release

# Go, staggered layout, default section:
cd compare/go
BENCH_LAYOUT=staggered BENCH_SECTION=default go run .
```
