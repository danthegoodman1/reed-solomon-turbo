#!/usr/bin/env bash
# ThreadSanitizer certification of the threading layer (PLAN.md Testing
# Strategy layers 6/7, Phase 3): builds std and the crate with
# -Zsanitizer=thread (nightly, -Zbuild-std, explicit --target so host
# build scripts stay uninstrumented) and runs, in release mode:
#   - the src/par.rs unit tests (splitter + pool claim/completion
#     protocol, concurrent submitters, panic re-raise);
#   - the full tests/threading.rs suite (layer-6 determinism across
#     thread caps, concurrent callers sharing one codec);
#   - ITERS extra repetitions of the concurrency-heavy tests, because
#     data races are interleaving-dependent and probabilistic.
# TSan makes the test process exit nonzero on any reported race, so with
# `set -e` this script fails loudly; a green run means no data race was
# observed on any executed interleaving. The native SIMD kernels
# (AVX2+GFNI on the reference box) run instrumented as well.
#
# Knobs:
#   ITERS      repetitions of the concurrency-heavy tests (default 20)
#   TOOLCHAIN  rustup toolchain to use (default "nightly")
# Requires: rustup with ${TOOLCHAIN} and its rust-src component (the
# component is added automatically if missing). x86_64-linux only.
set -euo pipefail

ITERS="${ITERS:-20}"
TOOLCHAIN="${TOOLCHAIN:-nightly}"
TARGET=x86_64-unknown-linux-gnu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

rustup component add rust-src --toolchain "${TOOLCHAIN}" >/dev/null 2>&1 || true

export RUSTFLAGS="-Zsanitizer=thread"
CARGO=(cargo "+${TOOLCHAIN}" test -Zbuild-std --target "${TARGET}" --release)

echo "== TSan: src/par.rs unit tests =="
"${CARGO[@]}" --lib -- par::

echo
echo "== TSan: tests/threading.rs (full layer-6 suite) =="
"${CARGO[@]}" --test threading

echo
echo "== TSan: ${ITERS}x repetitions of the concurrency-heavy tests =="
for i in $(seq 1 "${ITERS}"); do
    echo "-- iteration ${i}/${ITERS}"
    "${CARGO[@]}" --lib -- --exact \
        par::tests::pool_executor_runs_every_chunk_once_concurrently \
        par::tests::pool_repanics_worker_panic
    "${CARGO[@]}" --test threading -- --exact concurrent_callers_share_one_codec
done

echo
echo "== TSan certification green (par unit + threading suite + ${ITERS} repetitions) =="
