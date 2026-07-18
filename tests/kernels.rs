//! Per-level kernel certification (PLAN.md Testing Strategy layers 2 and 3,
//! Phase 2):
//!
//! - Layer 2 through the real kernels: for every available level, all 256
//!   coefficients × all 256 input byte values via `mul_add_rows` on a
//!   256-byte identity-pattern buffer, against the scalar kernel (itself the
//!   exhaustively certified MUL table).
//! - Alignment offsets 0..63 for every level.
//! - Differential vs scalar over every tile-shape specialization
//!   (output-major tiles 1..10, the hoisted k<=4 marquee shapes, input-major
//!   k-specializations 2..12 including output chunking) and over the long
//!   aperiodic length grid, through both the raw kernel operation
//!   (accumulate false and true) and the public encode/reconstruct API.
//! - Kernel-selection sanity, including the `RS_TURBO_FORCE` env knob (read
//!   passively — never mutated here, so tests cannot race).

mod common;

use common::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use reed_solomon_turbo::{KernelKind, ReedSolomon};

/// Runs one raw kernel op on fresh copies of `outputs`, returning the
/// result.
fn run_raw(
    rs: &ReedSolomon,
    outputs: &[Vec<u8>],
    inputs: &[Vec<u8>],
    coeffs: &[u8],
    accumulate: bool,
) -> Vec<Vec<u8>> {
    let mut got: Vec<Vec<u8>> = outputs.to_vec();
    let in_refs: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();
    let mut out_refs: Vec<&mut [u8]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
    rs.raw_mul_add_rows(&mut out_refs, &in_refs, coeffs, accumulate);
    drop(out_refs);
    got
}

/// Layer 2 through the real kernels: every coefficient × every input byte,
/// per available level, on the 256-byte identity-pattern buffer; scalar
/// (== the exhaustively certified MUL table) is the oracle. Also checks the
/// accumulate path for every coefficient.
#[test]
#[cfg_attr(miri, ignore)] // exhaustive; SIMD levels are skipped under Miri anyway
fn layer2_all_coeffs_all_bytes_per_level() {
    let identity: Vec<u8> = (0..=255u8).collect();
    let inputs = vec![identity];
    let base: Vec<Vec<u8>> = vec![(0..=255u8).rev().collect()];
    let scalar = ReedSolomon::new_with_kernel(2, 1, KernelKind::Scalar).unwrap();
    for kind in ALL_KERNELS {
        if skip_unsupported(kind) {
            continue;
        }
        let rs = ReedSolomon::new_with_kernel(2, 1, kind).unwrap();
        for c in 0..=255u8 {
            let want = run_raw(&scalar, &base, &inputs, &[c], false);
            let got = run_raw(&rs, &base, &inputs, &[c], false);
            assert_eq!(got, want, "{kind:?} c={c} accumulate=false");
            let want = run_raw(&scalar, &base, &inputs, &[c], true);
            let got = run_raw(&rs, &base, &inputs, &[c], true);
            assert_eq!(got, want, "{kind:?} c={c} accumulate=true");
        }
    }
}

/// Layer 3: alignment offsets 0..63 for every level — rows are slices at
/// every start offset within an overaligned buffer, at an odd length, so
/// every load/store misalignment combination is exercised.
#[test]
#[cfg_attr(miri, ignore)] // SIMD levels are skipped under Miri anyway
fn alignment_offsets_0_to_63_per_level() {
    let mut rng = StdRng::seed_from_u64(0x11D_0FF5);
    let len = 257; // odd: hits main, mid, and scalar-tail loops at any offset
    let pad = 64;
    let (n_in, n_out) = (4usize, 3usize);
    let in_bufs = random_shards(&mut rng, n_in, len + pad);
    let out_base = random_shards(&mut rng, n_out, len + pad);
    let coeffs: Vec<u8> = (0..n_in * n_out).map(|i| (i * 37 + 2) as u8).collect();
    let scalar = ReedSolomon::new_with_kernel(2, 1, KernelKind::Scalar).unwrap();
    for kind in ALL_KERNELS {
        if skip_unsupported(kind) {
            continue;
        }
        let rs = ReedSolomon::new_with_kernel(2, 1, kind).unwrap();
        for off in 0..64 {
            for accumulate in [false, true] {
                let inputs: Vec<Vec<u8>> =
                    in_bufs.iter().map(|b| b[off..off + len].to_vec()).collect();
                let outputs: Vec<Vec<u8>> = out_base
                    .iter()
                    .map(|b| b[off..off + len].to_vec())
                    .collect();
                let want = run_raw(&scalar, &outputs, &inputs, &coeffs, accumulate);
                let got = run_raw(&rs, &outputs, &inputs, &coeffs, accumulate);
                assert_eq!(got, want, "{kind:?} off={off} accumulate={accumulate}");
            }
        }
    }
}

/// Every tile-shape specialization in the SIMD kernels, raw op and public
/// API, differentially against scalar.
///
/// Shapes: output-major tiles 1..=10 (`m <= 10` rows and the `m % 10` tail
/// tile), the hoisted `m <= 2, k <= 4` marquee shape incl. padding
/// (k in 1..4), dynamic-k tiles (`k > 12`), input-major specializations
/// K in {2,4,6,8,10,12} incl. odd-k padding and the >32-output chunk split.
/// Lengths hit main/mid/tail loop combinations for all vector widths.
#[test]
#[cfg_attr(miri, ignore)] // SIMD levels are skipped under Miri anyway
fn tile_shape_coverage_differential() {
    // (k, m) — see doc comment for what each pair pins down.
    let shapes: &[(usize, usize)] = &[
        (1, 1),
        (2, 2),
        (4, 1),
        (4, 2),
        (3, 2),
        (3, 5),
        (5, 3),
        (6, 7),
        (8, 9),
        (10, 4),
        (12, 10),
        (13, 3),
        (13, 10),
        (14, 15),
        (50, 20),
        (1, 12),
        (2, 11),
        (3, 13),
        (4, 30),
        (5, 12),
        (6, 11),
        (7, 12),
        (8, 11),
        (9, 12),
        (10, 30),
        (11, 12),
        (12, 33),
    ];
    let lens = [31usize, 33, 96, 97, 128, 191];
    let mut rng = StdRng::seed_from_u64(0x11D_71135);
    let scalar_codec = ReedSolomon::new_with_kernel(2, 1, KernelKind::Scalar).unwrap();
    for &(k, m) in shapes {
        for &len in &lens {
            let inputs = random_shards(&mut rng, k, len);
            let outputs = random_shards(&mut rng, m, len);
            let coeffs: Vec<u8> = (0..k * m).map(|i| (i * 89 + 7) as u8).collect();
            // Raw kernel differential, both accumulate modes.
            let raw_want: Vec<Vec<Vec<u8>>> = [false, true]
                .iter()
                .map(|&acc| run_raw(&scalar_codec, &outputs, &inputs, &coeffs, acc))
                .collect();
            // Public API differential on the same (k, m).
            let scalar_rs = ReedSolomon::new_with_kernel(k, m, KernelKind::Scalar).unwrap();
            let mut scalar_code: Vec<Vec<u8>> = inputs
                .iter()
                .cloned()
                .chain((0..m).map(|_| vec![0u8; len]))
                .collect();
            scalar_rs.encode(&mut scalar_code).unwrap();
            let erase: Vec<usize> = if m >= 2 { vec![0, k] } else { vec![0] };
            let mut scalar_rec: Vec<(Vec<u8>, bool)> =
                scalar_code.iter().map(|s| (s.clone(), true)).collect();
            for &e in &erase {
                scalar_rec[e].0.fill(0);
                scalar_rec[e].1 = false;
            }
            scalar_rs.reconstruct(&mut scalar_rec).unwrap();

            for kind in ALL_KERNELS {
                if !kind.supported() {
                    continue; // skip notice printed by the selection test
                }
                let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
                for (ai, &acc) in [false, true].iter().enumerate() {
                    let got = run_raw(&rs, &outputs, &inputs, &coeffs, acc);
                    assert_eq!(
                        got, raw_want[ai],
                        "{kind:?} raw k={k} m={m} len={len} accumulate={acc}"
                    );
                }
                let mut code: Vec<Vec<u8>> = inputs
                    .iter()
                    .cloned()
                    .chain((0..m).map(|_| vec![0u8; len]))
                    .collect();
                rs.encode(&mut code).unwrap();
                assert_eq!(code, scalar_code, "{kind:?} encode k={k} m={m} len={len}");
                let mut rec: Vec<(Vec<u8>, bool)> =
                    code.iter().map(|s| (s.clone(), true)).collect();
                for &e in &erase {
                    rec[e].0.fill(0);
                    rec[e].1 = false;
                }
                rs.reconstruct(&mut rec).unwrap();
                for (i, (s, present)) in rec.iter().enumerate() {
                    assert!(*present, "{kind:?} k={k} m={m} len={len} shard {i} flag");
                    assert_eq!(
                        s, &scalar_rec[i].0,
                        "{kind:?} reconstruct k={k} m={m} len={len} shard {i}"
                    );
                }
            }
        }
    }
}

/// Differential vs scalar at the mandated length grid: every level, lengths
/// {1, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1237, 65536, 65537} × configs
/// {4+2, 10+4, 50+20}, random data: encode + reconstruct byte-identity.
#[test]
#[cfg_attr(miri, ignore)] // bulk differential; SIMD levels skipped under Miri anyway
fn differential_vs_scalar_length_grid() {
    let configs = [(4usize, 2usize), (10, 4), (50, 20)];
    let lens = [
        1usize, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1237, 65536, 65537,
    ];
    let mut rng = StdRng::seed_from_u64(0x11D_D1F2);
    for (k, m) in configs {
        let scalar_rs = ReedSolomon::new_with_kernel(k, m, KernelKind::Scalar).unwrap();
        for len in lens {
            let data = random_shards(&mut rng, k, len);
            let mut scalar_code: Vec<Vec<u8>> = data
                .iter()
                .cloned()
                .chain((0..m).map(|_| vec![0u8; len]))
                .collect();
            scalar_rs.encode(&mut scalar_code).unwrap();
            // Scalar reconstruct oracle: lose shard 0 and shard k.
            let mut scalar_rec: Vec<(Vec<u8>, bool)> =
                scalar_code.iter().map(|s| (s.clone(), true)).collect();
            for e in [0, k] {
                scalar_rec[e].0.fill(0);
                scalar_rec[e].1 = false;
            }
            scalar_rs.reconstruct(&mut scalar_rec).unwrap();

            for kind in ALL_KERNELS {
                if kind == KernelKind::Scalar || !kind.supported() {
                    continue;
                }
                let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
                let mut code: Vec<Vec<u8>> = data
                    .iter()
                    .cloned()
                    .chain((0..m).map(|_| vec![0u8; len]))
                    .collect();
                rs.encode(&mut code).unwrap();
                assert_eq!(code, scalar_code, "{kind:?} encode {k}+{m} len={len}");
                let mut rec: Vec<(Vec<u8>, bool)> =
                    code.iter().map(|s| (s.clone(), true)).collect();
                for e in [0, k] {
                    rec[e].0.fill(0);
                    rec[e].1 = false;
                }
                rs.reconstruct(&mut rec).unwrap();
                for (i, (s, present)) in rec.iter().enumerate() {
                    assert!(*present, "{kind:?} {k}+{m} len={len} shard {i} flag");
                    assert_eq!(
                        s, &scalar_rec[i].0,
                        "{kind:?} reconstruct {k}+{m} len={len} shard {i}"
                    );
                }
                assert!(
                    rs.verify(&code).unwrap(),
                    "{kind:?} verify {k}+{m} len={len}"
                );
            }
        }
    }
}

/// The non-temporal-store path: the GFNI kernels switch to streaming
/// stores (with a scalar re-alignment head) once a call's working set
/// passes ~8 MiB, a branch no other test reaches. Differential vs scalar
/// at working sets straddling the threshold, with odd lengths (head peel +
/// masked/scalar tail together) and a deliberately misaligned output
/// (falls back to regular stores).
#[test]
#[cfg_attr(miri, ignore)] // large buffers; SIMD levels are skipped under Miri anyway
fn nt_streaming_path_differential() {
    let mut rng = StdRng::seed_from_u64(0x11D_57EA);
    // (k, m, len): 4+2 at 2MB+17 -> 12MB marquee-tile NT; 10+4 at 1MB+3 ->
    // 14MB tile4 NT; 4+2 at 1MB -> 6MB stays below the threshold.
    let cases: &[(usize, usize, usize)] = &[
        (4, 2, (2 << 20) + 17),
        (10, 4, (1 << 20) + 3),
        (4, 2, 1 << 20),
    ];
    for &(k, m, len) in cases {
        let scalar_rs = ReedSolomon::new_with_kernel(k, m, KernelKind::Scalar).unwrap();
        let data = random_shards(&mut rng, k, len);
        let mut scalar_code: Vec<Vec<u8>> = data
            .iter()
            .cloned()
            .chain((0..m).map(|_| vec![0u8; len]))
            .collect();
        scalar_rs.encode(&mut scalar_code).unwrap();
        let mut scalar_rec: Vec<(Vec<u8>, bool)> =
            scalar_code.iter().map(|s| (s.clone(), true)).collect();
        for e in [0, k] {
            scalar_rec[e].0.fill(0);
            scalar_rec[e].1 = false;
        }
        scalar_rs.reconstruct(&mut scalar_rec).unwrap();
        for kind in ALL_KERNELS {
            if kind == KernelKind::Scalar || !kind.supported() {
                continue;
            }
            let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
            let mut code: Vec<Vec<u8>> = data
                .iter()
                .cloned()
                .chain((0..m).map(|_| vec![0u8; len]))
                .collect();
            rs.encode(&mut code).unwrap();
            assert_eq!(code, scalar_code, "{kind:?} NT encode {k}+{m} len={len}");
            let mut rec: Vec<(Vec<u8>, bool)> = code.iter().map(|s| (s.clone(), true)).collect();
            for e in [0, k] {
                rec[e].0.fill(0);
                rec[e].1 = false;
            }
            rs.reconstruct(&mut rec).unwrap();
            for (i, (s, present)) in rec.iter().enumerate() {
                assert!(*present);
                assert_eq!(
                    s, &scalar_rec[i].0,
                    "{kind:?} NT reconstruct {k}+{m} len={len} shard {i}"
                );
            }
            // Mixed-misalignment fallback: parity rows sliced at differing
            // offsets (+1, +2, ...) can share no re-alignment head, so NT
            // must be rejected (regular stores) — output must still be
            // byte-identical.
            let mut off_parity: Vec<Vec<u8>> = (0..m).map(|_| vec![0u8; len + m + 1]).collect();
            {
                let data_refs: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();
                let mut par_refs: Vec<&mut [u8]> = off_parity
                    .iter_mut()
                    .enumerate()
                    .map(|(p, v)| &mut v[p + 1..p + 1 + len])
                    .collect();
                rs.encode_sep(&data_refs, &mut par_refs).unwrap();
            }
            for (p, buf) in off_parity.iter().enumerate() {
                assert_eq!(
                    &buf[p + 1..p + 1 + len],
                    scalar_code[k + p].as_slice(),
                    "{kind:?} mixed-misalignment NT fallback {k}+{m} len={len} p{p}"
                );
            }
        }
    }
}

/// Soundness regression: a row list longer than the kernels' fixed
/// 256-entry pointer tables must be rejected with a clean panic before any
/// pointer table is filled (an unchecked call previously crashed with a
/// stack smash, exit 139). Shapes are otherwise consistent so the
/// row-count bound is the assert that fires; the check sits in the shared
/// dispatch, so it holds under every level including scalar (and Miri).
#[test]
#[should_panic(expected = "at most 256")]
fn raw_mul_add_rows_rejects_over_max_rows() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    let inputs: Vec<Vec<u8>> = (0..300).map(|_| vec![0u8; 64]).collect();
    let in_refs: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();
    let coeffs = vec![1u8; 300];
    let mut out = vec![0u8; 64];
    rs.raw_mul_add_rows(&mut [&mut out], &in_refs, &coeffs, false);
}

/// Selection sanity: `new` picks a supported level; when `RS_TURBO_FORCE`
/// is set in the environment (read-only here — the SDE and QEMU runs set it
/// for the whole process) the selected level matches it; `new_with_kernel`
/// panics for an unsupported level.
#[test]
fn kernel_selection_and_force_env() {
    let selected = ReedSolomon::new(4, 2).unwrap().kernel_kind();
    assert!(selected.supported(), "selected level must be supported");
    match std::env::var("RS_TURBO_FORCE").as_deref() {
        Ok("scalar") => assert_eq!(selected, KernelKind::Scalar),
        Ok("ssse3") => assert_eq!(selected, KernelKind::Ssse3),
        Ok("avx2") => assert_eq!(selected, KernelKind::Avx2),
        Ok("gfni") => assert_eq!(selected, KernelKind::Avx2Gfni),
        Ok("avx512") => assert_eq!(selected, KernelKind::Avx512Gfni),
        Ok("neon") => assert_eq!(selected, KernelKind::Neon),
        Ok(other) => panic!("unexpected RS_TURBO_FORCE value {other:?} reached the tests"),
        Err(_) => {
            // No force: the choice must be the best of the available set.
            for kind in ALL_KERNELS.iter().rev() {
                if kind.supported() {
                    assert_eq!(selected, *kind, "best available level not chosen");
                    break;
                }
            }
        }
    }
    // Forcing an unsupported level programmatically must panic.
    for kind in ALL_KERNELS {
        if !kind.supported() {
            let err = std::panic::catch_unwind(|| {
                let _ = ReedSolomon::new_with_kernel(4, 2, kind);
            })
            .expect_err("new_with_kernel must panic for unsupported level");
            let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
            assert!(
                msg.contains("not supported"),
                "panic message should name the problem: {msg}"
            );
        }
    }
}
