#!/usr/bin/env bash
# Cross-ISA certification (PLAN.md Testing Strategy layer 8): runs the full
# test suite under Intel SDE emulating a Sapphire Rapids CPU (-spr), once
# with RS_TURBO_FORCE=avx512 (the AVX-512+GFNI kernels, which this dev box
# cannot execute natively) and once with RS_TURBO_FORCE=gfni (regression of
# the AVX2+GFNI kernels under emulation). SDE is bit-exact, so this
# certifies correctness; it says nothing about performance.
#
# The 256^3 field associativity/distributivity sweep
# (associativity_distributivity_exhaustive) is skipped under SDE: 16.7M
# scalar triples take tens of minutes under emulation and exercise no SIMD
# path — it runs natively in every regular `cargo test`. Everything else,
# including every other exhaustive layer, runs.
#
# SDE is fetched once into ~/.cache/reed-solomon-turbo/sde/ (userland, no
# root). Exits nonzero on any failure.
set -euo pipefail

SDE_VERSION="sde-external-10.8.0-2026-03-15-lin"
SDE_URL="https://media.githubusercontent.com/media/petarpetrovt/setup-sde/main/binaries/${SDE_VERSION}.tar.xz"
CACHE_DIR="${HOME}/.cache/reed-solomon-turbo/sde"
SDE64="${CACHE_DIR}/${SDE_VERSION}/sde64"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ ! -x "${SDE64}" ]]; then
    echo "== fetching Intel SDE into ${CACHE_DIR} =="
    mkdir -p "${CACHE_DIR}"
    tmp="${CACHE_DIR}/${SDE_VERSION}.tar.xz.part"
    curl -fL --retry 3 -o "${tmp}" "${SDE_URL}"
    tar -xJf "${tmp}" -C "${CACHE_DIR}"
    rm -f "${tmp}"
    [[ -x "${SDE64}" ]] || { echo "sde64 not found after extraction" >&2; exit 1; }
fi
echo "== using $("${SDE64}" -version 2>/dev/null | head -1 || echo "${SDE64}") =="

echo "== building test binaries (release) =="
cargo test --release --no-run

BINS="$(cargo test --release --no-run --message-format=json 2>/dev/null \
    | jq -r 'select(.profile.test == true) | .executable | select(. != null)')"
[[ -n "${BINS}" ]] || { echo "no test binaries discovered" >&2; exit 1; }
echo "== test binaries =="
echo "${BINS}"

for force in avx512 gfni; do
    while IFS= read -r bin; do
        echo
        echo "== sde64 -spr / RS_TURBO_FORCE=${force} / $(basename "${bin}") =="
        RS_TURBO_FORCE="${force}" "${SDE64}" -spr -- "${bin}" \
            --skip associativity_distributivity_exhaustive
    done <<< "${BINS}"
done

echo
echo "== SDE certification green (forced levels: avx512, gfni) =="
