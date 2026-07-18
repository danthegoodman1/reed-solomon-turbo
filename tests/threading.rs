//! PLAN.md Testing Strategy layer 6 — threading determinism.
//!
//! Encoding is a pure function of the data, so outputs must be
//! byte-identical at every thread cap: serial (1), tiny (2), auto
//! (uncapped default), and the machine's maximum. The case list covers odd
//! lengths (aperiodic vs every unroll and chunk boundary), non-temporal-
//! range working sets (`>= 8 MiB`, where the AVX2+GFNI kernel switches
//! store flavor), and wide configs (10+30, 50+20). Chunk disjointness is
//! debug-asserted inside the splitter (`par::debug_assert_chunks_partition`
//! runs on every parallel operation in debug builds — this suite executes
//! it via every parallel case below, plus the dedicated unit tests in
//! `src/par.rs`).
//!
//! Whole-suite runs under forced caps use the `RS_TURBO_THREADS`
//! environment variable (mirrors `RS_TURBO_FORCE`; read at construction;
//! explicit `with_max_threads` calls override it), e.g.:
//! `RS_TURBO_THREADS=2 cargo test` and `RS_TURBO_THREADS=24 cargo test`.
//!
//! Under Miri the same tests run at Miri-sized dimensions: the crate
//! shrinks its minimum chunk (128 bytes) and work-grain thresholds under
//! `cfg(miri)` and executes parallel operations on scoped threads instead
//! of the persistent pool (documented in `src/par.rs`), so the splitter,
//! the claim protocol, and the raw-pointer chunk re-slicing all run under
//! the interpreter with real concurrency and no daemon threads at exit.

mod common;

use common::fill_byte;
use reed_solomon_turbo::ReedSolomon;
use std::sync::Arc;

/// (data, parity, shard_len) determinism cases; see the module docs.
#[cfg(not(miri))]
const CASES: &[(usize, usize, usize)] = &[
    (4, 2, 1237),             // odd, serial at any cap
    (4, 2, 65_537),           // odd, several 16 KiB chunks plus a 1-byte tail
    (4, 2, (8 << 20) + 1237), // NT-range shards (48 MiB working set), odd
    (10, 4, (1 << 20) + 64),  // NT-range total, kconst m=4 family
    (10, 30, 200_003),        // wide outputs (input-major kernel), odd
    (50, 20, 262_144),        // wide inputs (output-major kernel), aligned
    (50, 20, 131_137),        // wide inputs, odd
];
#[cfg(miri)]
const CASES: &[(usize, usize, usize)] = &[
    (4, 2, 517),   // 4 chunks at Miri's 128-byte MIN_CHUNK
    (10, 4, 700),  // parallel, odd tail
    (10, 30, 259), // wide outputs, 2 chunks
];

/// The thread caps compared: serial reference, tiny, auto (no explicit
/// cap), machine max.
fn caps() -> [Option<usize>; 4] {
    let max = std::thread::available_parallelism().map_or(1, usize::from);
    [Some(1), Some(2), None, Some(max)]
}

fn codec(k: usize, m: usize, cap: Option<usize>) -> ReedSolomon {
    let rs = ReedSolomon::new(k, m).unwrap();
    match cap {
        Some(c) => rs.with_max_threads(c),
        None => rs,
    }
}

/// Position-encoded codeword shards: data filled with `fill_byte`, parity
/// computed by `rs`.
fn encoded(rs: &ReedSolomon, k: usize, m: usize, len: usize) -> Vec<Vec<u8>> {
    let mut shards: Vec<Vec<u8>> = (0..k + m)
        .map(|s| {
            if s < k {
                (0..len).map(|p| fill_byte(s, p)).collect()
            } else {
                vec![0u8; len]
            }
        })
        .collect();
    rs.encode(&mut shards).unwrap();
    shards
}

/// Erasure patterns exercised per case: 1 data + 1 parity, all-data pairs,
/// and (when parity allows) a 4-way mix — every pattern `<= m` erasures.
fn patterns(k: usize, m: usize) -> Vec<Vec<usize>> {
    let mut pats = vec![vec![0, k]];
    if m >= 2 {
        pats.push(vec![0, 1]);
    }
    if m >= 4 {
        pats.push(vec![0, 1, k, k + 1]);
    }
    pats
}

#[test]
fn encode_byte_identical_across_thread_caps() {
    for &(k, m, len) in CASES {
        let reference = encoded(&codec(k, m, Some(1)), k, m, len);
        for cap in caps() {
            let shards = encoded(&codec(k, m, cap), k, m, len);
            assert!(
                shards == reference,
                "encode determinism {k}+{m} len {len} cap {cap:?}"
            );
        }
        // encode_sep routes through the same dispatch; spot-check identity
        // at an auto cap.
        let rs = codec(k, m, None);
        let data: Vec<&[u8]> = reference[..k].iter().map(|s| s.as_slice()).collect();
        let mut parity_bufs: Vec<Vec<u8>> = vec![vec![0u8; len]; m];
        let mut parity: Vec<&mut [u8]> = parity_bufs.iter_mut().map(|s| s.as_mut_slice()).collect();
        rs.encode_sep(&data, &mut parity).unwrap();
        assert!(
            parity_bufs == reference[k..],
            "encode_sep determinism {k}+{m} len {len}"
        );
    }
}

#[test]
fn reconstruct_byte_identical_across_thread_caps() {
    for &(k, m, len) in CASES {
        let reference = encoded(&codec(k, m, Some(1)), k, m, len);
        for cap in caps() {
            let rs = codec(k, m, cap);
            for pattern in patterns(k, m) {
                let mut have: Vec<(Vec<u8>, bool)> =
                    reference.iter().map(|s| (s.clone(), true)).collect();
                for &e in &pattern {
                    have[e] = (vec![0u8; len], false);
                }
                rs.reconstruct(&mut have).unwrap();
                for (i, (shard, present)) in have.iter().enumerate() {
                    assert!(*present);
                    assert!(
                        shard == &reference[i],
                        "reconstruct determinism {k}+{m} len {len} cap {cap:?} \
                         pattern {pattern:?} shard {i}"
                    );
                }
                // reconstruct_data: the data-only fast path slices the
                // same plan and dispatch.
                let mut have: Vec<(Vec<u8>, bool)> =
                    reference.iter().map(|s| (s.clone(), true)).collect();
                for &e in &pattern {
                    have[e] = (vec![0u8; len], false);
                }
                rs.reconstruct_data(&mut have).unwrap();
                for (i, (shard, present)) in have.iter().enumerate().take(k) {
                    assert!(*present);
                    assert!(
                        shard == &reference[i],
                        "reconstruct_data determinism {k}+{m} len {len} cap {cap:?} \
                         pattern {pattern:?} shard {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn verify_agrees_across_thread_caps() {
    for &(k, m, len) in CASES {
        let mut shards = encoded(&codec(k, m, Some(1)), k, m, len);
        for cap in caps() {
            let rs = codec(k, m, cap);
            assert!(
                rs.verify(&shards).unwrap(),
                "verify(valid) {k}+{m} len {len} cap {cap:?}"
            );
        }
        // One flipped byte (middle of the range, so inside any chunk) must
        // fail at every cap.
        shards[k][len / 2] ^= 0x5A;
        for cap in caps() {
            let rs = codec(k, m, cap);
            assert!(
                !rs.verify(&shards).unwrap(),
                "verify(corrupt) {k}+{m} len {len} cap {cap:?}"
            );
        }
        shards[k][len / 2] ^= 0x5A;
        // And in the final byte (the scalar/masked tail of the last chunk).
        shards[k + m - 1][len - 1] ^= 1;
        for cap in caps() {
            let rs = codec(k, m, cap);
            assert!(
                !rs.verify(&shards).unwrap(),
                "verify(corrupt tail) {k}+{m} len {len} cap {cap:?}"
            );
        }
    }
}

/// Concurrent callers on one shared codec while auto-threading is active
/// internally: catches nested-parallelism deadlocks and cross-caller
/// races in the pool (many submitters, one FIFO).
#[test]
fn concurrent_callers_share_one_codec() {
    #[cfg(not(miri))]
    let (k, m, len, callers, iters) = (10, 4, 1 << 20, 8, 4);
    #[cfg(miri)]
    let (k, m, len, callers, iters) = (4, 2, 517, 3, 2);

    let rs = Arc::new(ReedSolomon::new(k, m).unwrap());
    let reference = encoded(&codec(k, m, Some(1)), k, m, len);
    std::thread::scope(|s| {
        for caller in 0..callers {
            let rs = Arc::clone(&rs);
            let reference = &reference;
            s.spawn(move || {
                for _ in 0..iters {
                    // Fresh buffers per caller; same data, so results must
                    // match the serial reference exactly.
                    let mut shards: Vec<Vec<u8>> = reference[..k]
                        .iter()
                        .cloned()
                        .chain((0..m).map(|_| vec![0u8; len]))
                        .collect();
                    rs.encode(&mut shards).unwrap();
                    assert!(shards == *reference, "caller {caller} encode");
                    assert!(rs.verify(&shards).unwrap(), "caller {caller} verify");
                    let mut have: Vec<(Vec<u8>, bool)> =
                        shards.into_iter().map(|s| (s, true)).collect();
                    have[caller % k] = (vec![0u8; len], false);
                    have[k + (caller % m)] = (vec![0u8; len], false);
                    rs.reconstruct(&mut have).unwrap();
                    for (i, (shard, present)) in have.iter().enumerate() {
                        assert!(*present);
                        assert!(shard == &reference[i], "caller {caller} shard {i}");
                    }
                }
            });
        }
    });
}

#[test]
fn max_threads_builder_semantics() {
    // The cap is stored as given (>= 1); 0 is clamped to 1; the default
    // (no env override in normal test runs) is uncapped.
    let rs = ReedSolomon::new(4, 2).unwrap();
    if std::env::var_os("RS_TURBO_THREADS").is_none() {
        assert_eq!(rs.max_threads(), usize::MAX);
    }
    assert_eq!(rs.with_max_threads(0).max_threads(), 1);
    let rs = ReedSolomon::new(4, 2).unwrap().with_max_threads(3);
    assert_eq!(rs.max_threads(), 3);
    // A cap of 1 must produce identical results (already covered above) and
    // work at sizes big enough that auto would thread.
    let rs = ReedSolomon::new(4, 2).unwrap().with_max_threads(1);
    let mut shards: Vec<Vec<u8>> = (0..6).map(|s| vec![s as u8; 4096]).collect();
    rs.encode(&mut shards).unwrap();
    assert!(rs.verify(&shards).unwrap());
}
