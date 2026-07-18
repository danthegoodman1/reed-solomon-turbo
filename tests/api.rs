//! Public API and error-path tests, the Miri-visible reduced round-trip,
//! and thread-safety checks.

mod common;

use common::*;
use reed_solomon_turbo::{Error, ReedSolomon};

#[test]
fn constructor_bounds() {
    assert_eq!(
        ReedSolomon::new(0, 1).unwrap_err(),
        Error::InvalidShardCounts
    );
    assert_eq!(
        ReedSolomon::new(1, 0).unwrap_err(),
        Error::InvalidShardCounts
    );
    assert_eq!(
        ReedSolomon::new(0, 0).unwrap_err(),
        Error::InvalidShardCounts
    );
    assert_eq!(
        ReedSolomon::new(256, 1).unwrap_err(),
        Error::InvalidShardCounts
    );
    assert_eq!(
        ReedSolomon::new(1, 256).unwrap_err(),
        Error::InvalidShardCounts
    );
    assert_eq!(
        ReedSolomon::new(200, 57).unwrap_err(),
        Error::InvalidShardCounts
    );
    assert_eq!(
        ReedSolomon::new(usize::MAX, 2).unwrap_err(),
        Error::InvalidShardCounts
    );
    let rs = ReedSolomon::new(4, 2).unwrap();
    assert_eq!(rs.data_shards(), 4);
    assert_eq!(rs.parity_shards(), 2);
    assert_eq!(rs.total_shards(), 6);
}

#[test]
#[cfg_attr(miri, ignore)] // builds 256-row matrices; too slow under Miri
fn constructor_extremes_ok() {
    for (k, m) in [(1, 255), (255, 1), (128, 128)] {
        let rs = ReedSolomon::new(k, m).unwrap();
        assert_eq!(rs.total_shards(), 256);
    }
}

#[test]
fn encode_error_paths() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    let mut five = vec![vec![0u8; 8]; 5];
    assert_eq!(rs.encode(&mut five).unwrap_err(), Error::WrongShardCount);
    let mut seven = vec![vec![0u8; 8]; 7];
    assert_eq!(rs.encode(&mut seven).unwrap_err(), Error::WrongShardCount);

    let mut bad = vec![vec![0u8; 8]; 6];
    bad[3] = vec![0u8; 9];
    assert_eq!(rs.encode(&mut bad).unwrap_err(), Error::ShardLengthMismatch);
    // Parity buffer with the wrong length is also a mismatch.
    let mut bad = vec![vec![0u8; 8]; 6];
    bad[5] = vec![0u8; 7];
    assert_eq!(rs.encode(&mut bad).unwrap_err(), Error::ShardLengthMismatch);

    // Zero-length shards: same semantics as reed-solomon-erasure.
    let mut empty = vec![Vec::<u8>::new(); 6];
    assert_eq!(rs.encode(&mut empty).unwrap_err(), Error::EmptyShards);
}

#[test]
fn encode_sep_matches_encode_and_errors() {
    let rs = ReedSolomon::new(3, 2).unwrap();
    let len = 21;
    let data: Vec<Vec<u8>> = (0..3)
        .map(|s| (0..len).map(|j| fill_byte(s, j)).collect())
        .collect();
    let mut joined: Vec<Vec<u8>> = data
        .iter()
        .cloned()
        .chain((0..2).map(|_| vec![0u8; len]))
        .collect();
    rs.encode(&mut joined).unwrap();

    let data_refs: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();
    let mut p0 = vec![0u8; len];
    let mut p1 = vec![0u8; len];
    {
        let mut parity: Vec<&mut [u8]> = vec![&mut p0, &mut p1];
        rs.encode_sep(&data_refs, &mut parity).unwrap();
    }
    assert_eq!(p0, joined[3], "encode_sep parity 0 == encode parity 0");
    assert_eq!(p1, joined[4], "encode_sep parity 1 == encode parity 1");

    // Wrong data count.
    {
        let mut parity: Vec<&mut [u8]> = vec![&mut p0, &mut p1];
        assert_eq!(
            rs.encode_sep(&data_refs[..2], &mut parity).unwrap_err(),
            Error::WrongShardCount
        );
    }
    // Wrong parity count.
    {
        let mut parity: Vec<&mut [u8]> = vec![&mut p0];
        assert_eq!(
            rs.encode_sep(&data_refs, &mut parity).unwrap_err(),
            Error::WrongShardCount
        );
    }
    // Length mismatch between data and parity.
    {
        let mut bad = vec![0u8; len + 1];
        let mut parity: Vec<&mut [u8]> = vec![&mut p0, &mut bad];
        assert_eq!(
            rs.encode_sep(&data_refs, &mut parity).unwrap_err(),
            Error::ShardLengthMismatch
        );
    }
    // Zero-length shards.
    {
        let d0: Vec<u8> = Vec::new();
        let d: Vec<&[u8]> = vec![&d0, &d0, &d0];
        let mut e0: Vec<u8> = Vec::new();
        let mut e1: Vec<u8> = Vec::new();
        let mut parity: Vec<&mut [u8]> = vec![&mut e0, &mut e1];
        assert_eq!(
            rs.encode_sep(&d, &mut parity).unwrap_err(),
            Error::EmptyShards
        );
    }
}

#[test]
fn verify_detects_single_bit_flip() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    // Longer than the internal verify chunk (1024) natively, so the
    // chunk-crossing path is exercised; small under Miri.
    let len = if cfg!(miri) { 16 } else { 1500 };
    let mut shards: Vec<Vec<u8>> = (0..6)
        .map(|s| (0..len).map(|j| fill_byte(s, j)).collect())
        .collect();
    rs.encode(&mut shards).unwrap();
    assert!(rs.verify(&shards).unwrap());

    // One flipped bit in a parity shard (last byte).
    shards[5][len - 1] ^= 0x40;
    assert!(!rs.verify(&shards).unwrap(), "parity flip undetected");
    shards[5][len - 1] ^= 0x40;
    // One flipped bit in a data shard (first byte).
    shards[2][0] ^= 0x01;
    assert!(!rs.verify(&shards).unwrap(), "data flip undetected");
    shards[2][0] ^= 0x01;
    assert!(rs.verify(&shards).unwrap());

    // Error paths.
    assert_eq!(rs.verify(&shards[..5]).unwrap_err(), Error::WrongShardCount);
    let mut bad = shards.clone();
    bad[0].push(0);
    assert_eq!(rs.verify(&bad).unwrap_err(), Error::ShardLengthMismatch);
    let empty = vec![Vec::<u8>::new(); 6];
    assert_eq!(rs.verify(&empty).unwrap_err(), Error::EmptyShards);
}

#[test]
fn reconstruct_error_paths_and_noop() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    let len = 24;
    let mut codeword: Vec<Vec<u8>> = (0..6)
        .map(|s| (0..len).map(|j| fill_byte(s, j)).collect())
        .collect();
    rs.encode(&mut codeword).unwrap();

    // All present: no-op success, nothing modified.
    let mut all: Vec<(Vec<u8>, bool)> = codeword.iter().map(|s| (s.clone(), true)).collect();
    rs.reconstruct(&mut all).unwrap();
    for (i, (s, p)) in all.iter().enumerate() {
        assert!(*p);
        assert_eq!(s, &codeword[i], "no-op modified shard {i}");
    }

    // Too many missing: NotEnoughShards, never a panic, flags untouched.
    let mut shards: Vec<(Vec<u8>, bool)> = codeword.iter().map(|s| (s.clone(), true)).collect();
    for &e in &[0usize, 2, 5] {
        shards[e].1 = false;
    }
    assert_eq!(
        rs.reconstruct(&mut shards).unwrap_err(),
        Error::NotEnoughShards
    );
    assert_eq!(
        rs.reconstruct_data(&mut shards).unwrap_err(),
        Error::NotEnoughShards
    );
    assert!(!shards[0].1 && !shards[2].1 && !shards[5].1);

    // Wrong shard count.
    let mut short: Vec<(Vec<u8>, bool)> = codeword[..5].iter().map(|s| (s.clone(), true)).collect();
    assert_eq!(
        rs.reconstruct(&mut short).unwrap_err(),
        Error::WrongShardCount
    );

    // A missing shard's buffer with the wrong length.
    let mut bad: Vec<(Vec<u8>, bool)> = codeword.iter().map(|s| (s.clone(), true)).collect();
    bad[1] = (vec![0u8; len - 1], false);
    assert_eq!(
        rs.reconstruct(&mut bad).unwrap_err(),
        Error::ShardLengthMismatch
    );

    // Zero-length shards.
    let mut empty: Vec<(Vec<u8>, bool)> = (0..6).map(|_| (Vec::new(), true)).collect();
    empty[0].1 = false;
    assert_eq!(rs.reconstruct(&mut empty).unwrap_err(), Error::EmptyShards);

    // Parity-only missing: regenerated (no matrix inversion involved).
    let mut ponly: Vec<(Vec<u8>, bool)> = codeword.iter().map(|s| (s.clone(), true)).collect();
    ponly[4] = (vec![0u8; len], false);
    rs.reconstruct(&mut ponly).unwrap();
    assert!(ponly[4].1);
    assert_eq!(ponly[4].0, codeword[4], "parity regeneration");
}

/// Miri-visible full round-trip with guard canaries (also runs natively).
#[test]
fn roundtrip_small_with_guards() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    let len = 8;
    let mut g = Guarded::new(6, len);
    for s in 0..4 {
        for j in 0..len {
            g.shard_mut(s)[j] = fill_byte(s, j);
        }
    }
    let mut shards = g.shards_mut();
    rs.encode(&mut shards).unwrap();
    drop(shards);
    g.assert_guards_intact();
    assert!(rs.verify(&g.shards()).unwrap());
    let snapshot: Vec<Vec<u8>> = (0..6).map(|i| g.shard(i).to_vec()).collect();

    let mut flags = vec![true; 6];
    for &e in &[0usize, 5] {
        g.shard_mut(e).fill(0);
        flags[e] = false;
    }
    let mut pairs: Vec<(&mut [u8], bool)> = g.shards_mut().into_iter().zip(flags).collect();
    rs.reconstruct(&mut pairs).unwrap();
    assert!(pairs.iter().all(|(_, p)| *p));
    drop(pairs);
    g.assert_guards_intact();
    for (i, snap) in snapshot.iter().enumerate() {
        assert_eq!(g.shard(i), &snap[..], "shard {i}");
    }
    assert!(rs.verify(&g.shards()).unwrap());
}

#[test]
fn error_display_nonempty_and_distinct() {
    use std::collections::HashSet;
    let errs = [
        Error::InvalidShardCounts,
        Error::WrongShardCount,
        Error::EmptyShards,
        Error::ShardLengthMismatch,
        Error::NotEnoughShards,
    ];
    let rendered: HashSet<String> = errs.iter().map(|e| e.to_string()).collect();
    assert_eq!(rendered.len(), errs.len());
    assert!(rendered.iter().all(|s| !s.is_empty()));
    // std::error::Error is implemented.
    let _: &dyn std::error::Error = &Error::EmptyShards;
}

#[test]
fn codec_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ReedSolomon>();
    assert_send_sync::<Error>();
}

/// Concurrent use of one shared codec from multiple threads (exercises the
/// inversion-cache RwLock under contention).
#[test]
fn concurrent_shared_use() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    let len = if cfg!(miri) { 8 } else { 256 };
    let iters = if cfg!(miri) { 2 } else { 25 };
    let mut codeword: Vec<Vec<u8>> = (0..6)
        .map(|s| (0..len).map(|j| fill_byte(s, j)).collect())
        .collect();
    rs.encode(&mut codeword).unwrap();
    let rs = &rs;
    let codeword = &codeword;
    std::thread::scope(|scope| {
        for t in 0..4usize {
            scope.spawn(move || {
                for i in 0..iters {
                    let mut shards: Vec<(Vec<u8>, bool)> =
                        codeword.iter().map(|s| (s.clone(), true)).collect();
                    // Two distinct erasures; the offset 1 + t is in 1..=4,
                    // so e2 != e1 for every thread.
                    let e1 = (t + i) % 6;
                    let e2 = (t + i + 1 + t) % 6;
                    for e in [e1, e2] {
                        shards[e].0.fill(0);
                        shards[e].1 = false;
                    }
                    rs.reconstruct(&mut shards).unwrap();
                    for (idx, (s, _)) in shards.iter().enumerate() {
                        assert_eq!(s, &codeword[idx], "thread {t} iter {i} shard {idx}");
                    }
                    let flat: Vec<&[u8]> = shards.iter().map(|(s, _)| s.as_slice()).collect();
                    assert!(rs.verify(&flat).unwrap());
                }
            });
        }
    });
}
