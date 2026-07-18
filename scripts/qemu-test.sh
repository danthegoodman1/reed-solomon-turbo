#!/usr/bin/env bash
# Cross-ISA certification (PLAN.md Testing Strategy layer 8, Phase 4): runs
# the full test suite built for aarch64-unknown-linux-musl under user-mode
# qemu-aarch64 emulation, once with RS_TURBO_FORCE=neon (the NEON kernels,
# which this x86-64 dev box cannot execute natively) and once with
# RS_TURBO_FORCE=scalar (regression of the portable path on aarch64; the
# per-level suites driven by tests/common ALL_KERNELS additionally exercise
# the NEON kernels in both runs, exactly as the native x86 runs exercise
# every same-arch level). QEMU TCG is a functional emulation, so this
# certifies correctness; it says nothing about performance (Apple Silicon
# perf is measured in Phase 6).
#
# Build plumbing — scoped so native builds are untouched (no RUSTFLAGS, no
# .cargo/config.toml): the target-specific cargo env vars
#   CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS
#     "-C linker=rust-lld -C target-feature=+crt-static" — a fully static
#     musl binary linked by the rust-lld shipped with the toolchain, so no
#     cross-gcc or aarch64 sysroot is needed;
#   CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER
#     the downloaded qemu binary, so plain `cargo test --target ...` runs
#     every test binary under emulation.
# apply only to the aarch64-unknown-linux-musl target of this script's
# cargo invocations.
#
# `--tests` excludes doctests from the cross runs: rustdoc's doctest builds
# do not receive the CARGO_TARGET_*_RUSTFLAGS above (they would need
# separate RUSTDOCFLAGS plumbing), so they try the host `cc` linker and
# fail. The one doctest is the crate-level API example; it runs in every
# native suite, and everything it exercises runs under qemu through the
# api/contract/routing suites.
#
# The 256^3 field associativity/distributivity sweep
# (associativity_distributivity_exhaustive) is skipped under QEMU for the
# same reason scripts/sde-test.sh skips it under SDE: 16.7M scalar triples
# take many minutes under emulation and exercise no SIMD path — it runs
# natively in every regular `cargo test`. Everything else runs, including
# every other exhaustive layer and the full threading suite (qemu-user
# emulates clone/futex; the pool tests pass under it — if one ever proves
# qemu-flaky, gate it with a documented env knob here rather than deleting
# coverage).
#
# qemu-aarch64-static is fetched once into ~/.cache/reed-solomon-turbo/qemu/
# (userland, no root), and the rustup target is installed if missing.
# Exits nonzero on any failure.
set -euo pipefail

TARGET=aarch64-unknown-linux-musl
QEMU_URL="https://github.com/multiarch/qemu-user-static/releases/latest/download/qemu-aarch64-static"
CACHE_DIR="${HOME}/.cache/reed-solomon-turbo/qemu"
QEMU="${CACHE_DIR}/qemu-aarch64-static"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if ! rustup target list --installed | grep -qx "${TARGET}"; then
    echo "== installing rustup target ${TARGET} =="
    rustup target add "${TARGET}"
fi

if [[ ! -x "${QEMU}" ]]; then
    echo "== fetching qemu-aarch64-static into ${CACHE_DIR} =="
    mkdir -p "${CACHE_DIR}"
    curl -fL --retry 3 -o "${QEMU}.part" "${QEMU_URL}"
    chmod +x "${QEMU}.part"
    mv "${QEMU}.part" "${QEMU}"
fi
echo "== using $("${QEMU}" --version | head -1) =="

export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C linker=rust-lld -C target-feature=+crt-static"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="${QEMU}"

echo "== building test binaries (release, ${TARGET}) =="
cargo test --release --target "${TARGET}" --tests --no-run

for force in neon scalar; do
    echo
    echo "== qemu-aarch64 / RS_TURBO_FORCE=${force} / full suite =="
    RS_TURBO_FORCE="${force}" cargo test --release --target "${TARGET}" --tests -- \
        --skip associativity_distributivity_exhaustive
done

echo
echo "== QEMU aarch64 certification green (forced levels: neon, scalar) =="
