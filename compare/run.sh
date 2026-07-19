#!/usr/bin/env bash
# Self-contained Go-vs-Rust comparison benchmark for reed-solomon-turbo.
#
# Clone the crate and run this from anywhere:  ./compare/run.sh
#
# It builds the Go klauspost/reedsolomon runner and the turbo runner, runs
# every benchmark SEQUENTIALLY (never concurrently — memory-bandwidth
# contention invalidates results), and merges the outputs into one markdown
# table per shard layout.
#
# Both layouts are measured: BENCH_LAYOUT=staggered (pooled allocation with a
# 64B page-offset stagger) and BENCH_LAYOUT=naive (a plain per-shard Vec/slice,
# exactly as a real user allocates). Each section (default / single-thread) of
# each language runs as its OWN process with its own warmup (BENCH_SECTION), in
# identical order across languages, so the nanosecond-scale 4KB rows start from
# the same fresh hot state.
#
# Requirements: a Rust toolchain (cargo) and Go. Run on an otherwise-idle box.
# Output: compare/results/<UTC timestamp>/{raw-*.txt, table.md}; also on stdout.
set -euo pipefail

COMPARE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$COMPARE_DIR/results/$TS"
mkdir -p "$OUT"

echo "Building..." >&2
(cd "$COMPARE_DIR/go" && go build -o "$OUT/gobench" .)
(cd "$COMPARE_DIR/rust" && cargo build --release --quiet)
TURBO_BIN="$COMPARE_DIR/rust/target/release/turbo"

for LAYOUT in staggered naive; do
  export BENCH_LAYOUT="$LAYOUT"
  echo "=== Layout: $LAYOUT ===" >&2

  echo "Running Go (klauspost) default..." >&2
  BENCH_SECTION=default "$OUT/gobench" | tee "$OUT/raw-$LAYOUT-1-go-default.txt" >&2
  echo "Running Go (klauspost) single..." >&2
  BENCH_SECTION=single "$OUT/gobench" | tee "$OUT/raw-$LAYOUT-2-go-single.txt" >&2

  echo "Running reed-solomon-turbo default..." >&2
  BENCH_SECTION=default "$TURBO_BIN" | tee "$OUT/raw-$LAYOUT-3-turbo-default.txt" >&2
  echo "Running reed-solomon-turbo single..." >&2
  BENCH_SECTION=single "$TURBO_BIN" | tee "$OUT/raw-$LAYOUT-4-turbo-single.txt" >&2
done
unset BENCH_LAYOUT

rm -f "$OUT/gobench"
{
  echo "## Layout: staggered (pooled allocation, 64B page-offset stagger)"
  echo
  python3 "$COMPARE_DIR/merge_table.py" "$OUT"/raw-staggered-*.txt
  echo
  echo "## Layout: naive (plain per-shard allocation, as real users get)"
  echo
  python3 "$COMPARE_DIR/merge_table.py" "$OUT"/raw-naive-*.txt
} | tee "$OUT/table.md"
echo "Saved: $OUT" >&2
