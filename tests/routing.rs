//! Layer 3 (PLAN.md Testing Strategy): scalar kernel routing.
//!
//! Byte positions are independent in matrix Reed-Solomon, so loop
//! correctness reduces to routing: every shard length 0..=512 is
//! round-tripped with position-encoded data (any swapped/skipped/duplicated
//! position is visible) and guard canaries around every shard (any
//! out-of-bounds write is visible).

mod common;

use common::*;
use reed_solomon_turbo::{Error, ReedSolomon};

fn roundtrip_len(rs: &ReedSolomon, len: usize) {
    let k = rs.data_shards();
    let m = rs.parity_shards();
    let total = k + m;
    let mut g = Guarded::new(total, len);
    for s in 0..k {
        for j in 0..len {
            g.shard_mut(s)[j] = fill_byte(s, j);
        }
    }

    if len == 0 {
        // Zero-length shards are an error on every operation (same semantics
        // as reed-solomon-erasure); nothing may be written.
        let mut shards = g.shards_mut();
        assert_eq!(rs.encode(&mut shards), Err(Error::EmptyShards));
        drop(shards);
        let mut pairs: Vec<(&mut [u8], bool)> =
            g.shards_mut().into_iter().map(|s| (s, true)).collect();
        pairs[0].1 = false;
        assert_eq!(rs.reconstruct(&mut pairs), Err(Error::EmptyShards));
        drop(pairs);
        g.assert_guards_intact();
        return;
    }

    let mut shards = g.shards_mut();
    rs.encode(&mut shards).unwrap();
    drop(shards);
    g.assert_guards_intact();
    assert!(
        rs.verify(&g.shards()).unwrap(),
        "len={len}: verify after encode"
    );
    let parity_snapshot: Vec<Vec<u8>> = (k..total).map(|i| g.shard(i).to_vec()).collect();

    // Erase one data and one parity shard (choice varies with len).
    let erase_data = len % k;
    let erase_parity = k + len % m;
    let mut flags = vec![true; total];
    for &e in &[erase_data, erase_parity] {
        g.shard_mut(e).fill(0xDB);
        flags[e] = false;
    }
    let mut pairs: Vec<(&mut [u8], bool)> = g.shards_mut().into_iter().zip(flags).collect();
    rs.reconstruct(&mut pairs).unwrap();
    assert!(pairs.iter().all(|(_, p)| *p), "len={len}: flags set");
    drop(pairs);
    g.assert_guards_intact();

    // Exact routing: every data byte matches its position encoding and the
    // regenerated parity matches the pre-erasure snapshot byte-for-byte.
    for s in 0..k {
        for j in 0..len {
            assert_eq!(
                g.shard(s)[j],
                fill_byte(s, j),
                "len={len} shard={s} byte={j}"
            );
        }
    }
    for (p, snap) in parity_snapshot.iter().enumerate() {
        assert_eq!(g.shard(k + p), &snap[..], "len={len} parity={p}");
    }
    assert!(
        rs.verify(&g.shards()).unwrap(),
        "len={len}: verify after reconstruct"
    );
}

/// Layer 3: every shard length 0..=512 at 4+2 — covers every scalar
/// main/tail loop combination with margin over future SIMD unroll widths.
#[test]
#[cfg_attr(miri, ignore)] // 513 lengths; Miri runs the reduced variant below
fn all_lengths_0_to_512_4p2() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    for len in 0..=512 {
        roundtrip_len(&rs, len);
    }
}

/// Miri-visible reduced routing round-trip (also runs natively).
#[test]
fn reduced_lengths_4p2() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    for len in [0, 1, 5, 16] {
        roundtrip_len(&rs, len);
    }
}
