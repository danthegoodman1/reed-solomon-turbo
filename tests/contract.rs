//! Layer 5 (PLAN.md Testing Strategy): independent contract tests.
//!
//! klauspost and reed-solomon-erasure share ancestry, so golden equality
//! alone could inherit a lineage bug. The independent leg tests the defining
//! property with no external oracle: encode → erase any ≤ m shards →
//! reconstruct → exact equality, and verify() accepts. The differential leg
//! then checks full-codeword equality against reed-solomon-erasure anyway.

mod common;

use common::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use reed_solomon_turbo::{KernelKind, ReedSolomon};

/// encode → erase ≤ m random shards → reconstruct → exact equality and
/// verify() == true, over randomized (k, m, len) with a fixed seed, under
/// every suite kernel level.
#[test]
#[cfg_attr(miri, ignore)] // bulk randomized sweep; too slow under Miri
fn contract_roundtrip_randomized() {
    for kind in suite_levels() {
        let mut rng = StdRng::seed_from_u64(0x11D_C0DE);
        for iter in 0..250 {
            let k = rng.random_range(1..=48);
            let m = rng.random_range(1..=48);
            let len = rng.random_range(1..=96);
            let e = rng.random_range(0..=m);
            let erased = random_distinct(&mut rng, k + m, e);
            contract_case(&mut rng, k, m, len, &erased, kind, &format!("iter {iter}"));
        }
    }
}

/// The same contract at the extreme configurations, erasing the maximum
/// tolerable m shards.
#[test]
#[cfg_attr(miri, ignore)] // 256-shard configs; too slow under Miri
fn contract_edge_configs() {
    for kind in suite_levels() {
        let mut rng = StdRng::seed_from_u64(0x11D_ED6E);
        for &(k, m) in &[(1usize, 1usize), (1, 255), (255, 1), (128, 128)] {
            let erased = random_distinct(&mut rng, k + m, m);
            contract_case(&mut rng, k, m, 64, &erased, kind, &format!("{k}+{m}"));
        }
    }
}

fn contract_case(
    rng: &mut StdRng,
    k: usize,
    m: usize,
    len: usize,
    erased: &[usize],
    kind: KernelKind,
    ctx: &str,
) {
    let ctx = &format!("{kind:?} {ctx}");
    let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
    let mut codeword = random_shards(rng, k + m, len);
    rs.encode(&mut codeword).unwrap();
    assert!(rs.verify(&codeword).unwrap(), "{ctx}: verify after encode");

    let mut shards: Vec<(Vec<u8>, bool)> = codeword.iter().map(|s| (s.clone(), true)).collect();
    for &e in erased {
        shards[e].0.fill(0);
        shards[e].1 = false;
    }
    rs.reconstruct(&mut shards).unwrap();
    for (i, (s, present)) in shards.iter().enumerate() {
        assert!(*present, "{ctx}: shard {i} flag");
        assert_eq!(s, &codeword[i], "{ctx}: shard {i}");
    }
    let flat: Vec<&[u8]> = shards.iter().map(|(s, _)| s.as_slice()).collect();
    assert!(rs.verify(&flat).unwrap(), "{ctx}: verify after reconstruct");
}

/// reconstruct_data restores data only: missing parity keeps flag false and
/// an untouched buffer. Small enough to run under Miri (where only the
/// scalar suite level exists).
#[test]
fn contract_reconstruct_data_only() {
    for kind in suite_levels() {
        contract_reconstruct_data_only_at(kind);
    }
}

fn contract_reconstruct_data_only_at(kind: KernelKind) {
    let mut rng = StdRng::seed_from_u64(0x11D_DA7A);
    let (k, m) = (6, 3);
    let len = if cfg!(miri) { 8 } else { 48 };
    let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
    let mut codeword = random_shards(&mut rng, k + m, len);
    rs.encode(&mut codeword).unwrap();

    let mut shards: Vec<(Vec<u8>, bool)> = codeword.iter().map(|s| (s.clone(), true)).collect();
    for &e in &[1usize, 4, 7] {
        shards[e].0.fill(0x5C);
        shards[e].1 = false;
    }
    rs.reconstruct_data(&mut shards).unwrap();
    for i in 0..k {
        assert!(shards[i].1, "data {i} flag");
        assert_eq!(shards[i].0, codeword[i], "data {i}");
    }
    // Missing parity: untouched buffer, still flagged missing.
    assert!(!shards[7].1);
    assert_eq!(shards[7].0, vec![0x5C; len]);
    // Present parity untouched.
    assert!(shards[6].1 && shards[8].1);
    assert_eq!(shards[6].0, codeword[6]);
    assert_eq!(shards[8].0, codeword[8]);

    // A follow-up full reconstruct regenerates the parity too.
    rs.reconstruct(&mut shards).unwrap();
    assert!(shards[7].1);
    assert_eq!(shards[7].0, codeword[7]);
}

/// PLAN.md 5C: with every data shard present, `reconstruct_data` performs
/// zero parity work — a parity-only-missing call is a no-op success: no
/// buffer (present or missing, data or parity) is modified and the missing
/// parity flags stay `false`. Guards the early return in
/// `reconstruct_impl` (`missing_data == 0 && data_only`), which must fire
/// before any plan lookup or kernel dispatch.
#[test]
fn contract_reconstruct_data_parity_only_missing_is_noop() {
    for kind in suite_levels() {
        let mut rng = StdRng::seed_from_u64(0x11D_900B);
        let (k, m) = (5, 4);
        let len = if cfg!(miri) { 8 } else { 96 };
        let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
        let mut codeword = random_shards(&mut rng, k + m, len);
        rs.encode(&mut codeword).unwrap();

        let mut shards: Vec<(Vec<u8>, bool)> = codeword.iter().map(|s| (s.clone(), true)).collect();
        // Only parity shards missing; their buffers hold garbage that must
        // remain byte-identical after the call (a no-op, not a rebuild).
        for &e in &[k, k + 2] {
            shards[e].0.fill(0xA7);
            shards[e].1 = false;
        }
        let snapshot: Vec<Vec<u8>> = shards.iter().map(|(s, _)| s.clone()).collect();
        rs.reconstruct_data(&mut shards).unwrap();
        for (i, (buf, present)) in shards.iter().enumerate() {
            assert_eq!(buf, &snapshot[i], "{kind:?}: buffer {i} modified");
            assert_eq!(*present, i != k && i != k + 2, "{kind:?}: flag {i} changed");
        }
    }
}

/// Differential + reconstruct roundtrip at a long, aperiodic length.
///
/// The position-encoded `fill_byte` data is periodic with period 256 (bytes
/// at positions j and j+256 are always equal) and the other random-data legs
/// stay short, so this closes that positional-aliasing blind spot: seeded
/// random data at len 1237 (>= 1100, not a multiple of 256, and crossing the
/// 1024-byte verify chunk) at 10+4.
#[test]
#[cfg_attr(miri, ignore)] // external dependency + long shards; native-only
fn differential_long_aperiodic_vs_rse() {
    for kind in suite_levels() {
        differential_long_aperiodic_vs_rse_at(kind);
    }
}

fn differential_long_aperiodic_vs_rse_at(kind: KernelKind) {
    let (k, m, len) = (10usize, 4usize, 1237usize);
    let mut rng = StdRng::seed_from_u64(0x11D_1237);
    let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
    let rse = reed_solomon_erasure::galois_8::ReedSolomon::new(k, m).unwrap();

    let data = random_shards(&mut rng, k, len);
    let mut ours: Vec<Vec<u8>> = data
        .iter()
        .cloned()
        .chain((0..m).map(|_| vec![0u8; len]))
        .collect();
    let mut theirs = ours.clone();
    rs.encode(&mut ours).unwrap();
    rse.encode(&mut theirs).unwrap();
    assert_eq!(ours, theirs, "codeword differs from reed-solomon-erasure");
    assert!(rse.verify(&ours).unwrap(), "rse rejects our codeword");
    assert!(rs.verify(&theirs).unwrap(), "we reject rse's codeword");

    // Turbo reconstruct roundtrip on the same codeword: erase the maximum
    // m = 4 shards (two data, two parity).
    let mut shards: Vec<(Vec<u8>, bool)> = ours.iter().map(|s| (s.clone(), true)).collect();
    for &e in &[0usize, 7, 10, 13] {
        shards[e].0.fill(0);
        shards[e].1 = false;
    }
    rs.reconstruct(&mut shards).unwrap();
    for (i, (s, present)) in shards.iter().enumerate() {
        assert!(*present, "shard {i} flag");
        assert_eq!(s, &ours[i], "shard {i} differs after reconstruct");
    }
    let flat: Vec<&[u8]> = shards.iter().map(|(s, _)| s.as_slice()).collect();
    assert!(rs.verify(&flat).unwrap(), "verify after reconstruct");
}

/// Differential leg: byte-identical full codewords vs reed-solomon-erasure
/// on seeded random inputs, plus mutual verify() acceptance.
#[test]
#[cfg_attr(miri, ignore)] // external dependency + bulk sweep; native-only
fn differential_vs_reed_solomon_erasure() {
    for kind in suite_levels() {
        differential_vs_reed_solomon_erasure_at(kind);
    }
}

fn differential_vs_reed_solomon_erasure_at(kind: KernelKind) {
    fn check(rng: &mut StdRng, kind: KernelKind, k: usize, m: usize, len: usize) {
        let ours_codec = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
        let theirs_codec = reed_solomon_erasure::galois_8::ReedSolomon::new(k, m).unwrap();
        let data = random_shards(rng, k, len);
        let mut ours: Vec<Vec<u8>> = data
            .iter()
            .cloned()
            .chain((0..m).map(|_| vec![0u8; len]))
            .collect();
        let mut theirs = ours.clone();
        ours_codec.encode(&mut ours).unwrap();
        theirs_codec.encode(&mut theirs).unwrap();
        assert_eq!(ours, theirs, "{k}+{m} len={len}: codeword differs");
        assert!(
            theirs_codec.verify(&ours).unwrap(),
            "{k}+{m}: rse rejects our codeword"
        );
        assert!(
            ours_codec.verify(&theirs).unwrap(),
            "{k}+{m}: we reject rse's codeword"
        );
    }

    let mut rng = StdRng::seed_from_u64(0x11D_D1FF);
    for _ in 0..200 {
        let k = rng.random_range(1..=32);
        let m = rng.random_range(1..=32);
        let len = rng.random_range(1..=64);
        check(&mut rng, kind, k, m, len);
    }
    for &(k, m) in &[
        (1usize, 1usize),
        (1, 255),
        (255, 1),
        (128, 128),
        (10, 30),
        (50, 20),
    ] {
        check(&mut rng, kind, k, m, 64);
        check(&mut rng, kind, k, m, 67);
    }
}
