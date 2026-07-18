//! Layer 4 (PLAN.md Testing Strategy): MDS / erasure recoverability.
//!
//! Exhaustive erasure-pattern sweeps where feasible (all 21 patterns at 4+2,
//! all 1,470 at 10+4) and 10,000 seeded random patterns each at 10+30 and
//! 50+20. These sweeps exist to catch the classic non-MDS construction bug
//! class (Plank 2005): a wrong matrix encodes fine but fails on specific
//! erasure patterns.
//!
//! Every sweep runs under each suite kernel level (scalar plus the
//! selected/`RS_TURBO_FORCE`d SIMD level — natively that is AVX2+GFNI).

mod common;

use common::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use reed_solomon_turbo::{KernelKind, ReedSolomon};

/// Runs `sweep_at` under every suite level (scalar + the selected/forced
/// SIMD level).
fn sweep(k: usize, m: usize, len: usize, patterns: &[Vec<usize>]) {
    for kind in suite_levels() {
        sweep_at(k, m, len, patterns, kind);
    }
}

/// Encodes position-filled shards once, then for each erasure pattern:
/// clobber the erased shards, reconstruct, require exact codeword equality,
/// present flags set, and verify() == true.
fn sweep_at(k: usize, m: usize, len: usize, patterns: &[Vec<usize>], kind: KernelKind) {
    let rs = ReedSolomon::new_with_kernel(k, m, kind).unwrap();
    let total = k + m;
    let mut pristine: Vec<Vec<u8>> = (0..total)
        .map(|s| {
            (0..len)
                .map(|j| if s < k { fill_byte(s, j) } else { 0 })
                .collect()
        })
        .collect();
    rs.encode(&mut pristine).unwrap();
    for pattern in patterns {
        let mut shards: Vec<(Vec<u8>, bool)> = pristine.iter().map(|s| (s.clone(), true)).collect();
        for &e in pattern {
            shards[e].0.fill(0xEE);
            shards[e].1 = false;
        }
        rs.reconstruct(&mut shards).unwrap();
        for (i, (s, present)) in shards.iter().enumerate() {
            assert!(
                *present,
                "{kind:?} {k}+{m} pattern {pattern:?}: shard {i} flag"
            );
            assert_eq!(
                s, &pristine[i],
                "{kind:?} {k}+{m} pattern {pattern:?}: shard {i}"
            );
        }
        let flat: Vec<&[u8]> = shards.iter().map(|(s, _)| s.as_slice()).collect();
        assert!(
            rs.verify(&flat).unwrap(),
            "{kind:?} {k}+{m} pattern {pattern:?}: verify"
        );
    }
}

/// All C(6,1) + C(6,2) = 21 erasure patterns at 4+2 (also runs under Miri,
/// with a shorter shard).
#[test]
fn exhaustive_patterns_4p2() {
    let mut patterns = Vec::new();
    for e in 1..=2 {
        patterns.extend(combinations(6, e));
    }
    assert_eq!(patterns.len(), 21);
    sweep(4, 2, if cfg!(miri) { 8 } else { 64 }, &patterns);
}

/// All C(14,1)+C(14,2)+C(14,3)+C(14,4) = 1,470 erasure patterns at 10+4.
#[test]
#[cfg_attr(miri, ignore)] // exhaustive sweep; too slow under Miri
fn exhaustive_patterns_10p4() {
    let mut patterns = Vec::new();
    for e in 1..=4 {
        patterns.extend(combinations(14, e));
    }
    assert_eq!(patterns.len(), 1470);
    sweep(10, 4, 64, &patterns);
}

/// 10,000 seeded random erasure patterns at 10+30.
#[test]
#[cfg_attr(miri, ignore)] // bulk sweep; too slow under Miri
fn random_patterns_10p30() {
    let mut rng = StdRng::seed_from_u64(0x11D_1030);
    let patterns: Vec<Vec<usize>> = (0..10_000)
        .map(|_| {
            let e = rng.random_range(1..=30);
            random_distinct(&mut rng, 40, e)
        })
        .collect();
    sweep(10, 30, 64, &patterns);
}

/// 10,000 seeded random erasure patterns at 50+20.
#[test]
#[cfg_attr(miri, ignore)] // bulk sweep; too slow under Miri
fn random_patterns_50p20() {
    let mut rng = StdRng::seed_from_u64(0x11D_5020);
    let patterns: Vec<Vec<usize>> = (0..10_000)
        .map(|_| {
            let e = rng.random_range(1..=20);
            random_distinct(&mut rng, 70, e)
        })
        .collect();
    sweep(50, 20, 64, &patterns);
}
