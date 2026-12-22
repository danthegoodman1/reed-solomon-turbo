//! The FFT against the matrix. Both must produce identical bytes, so the
//! matrix path under the scalar kernel (certified by the golden and contract
//! suites) is the oracle. `src/fft.rs` proves the FFT's arithmetic for every
//! shape; these tests cover its SIMD executors, tails, threading and verify.

mod common;

use common::{ALL_KERNELS, Guarded, fill_byte, skip_unsupported};
use reed_solomon_turbo::{Algorithm, KernelKind, ReedSolomon};

fn codec(k: usize, m: usize, kind: KernelKind, algorithm: Algorithm) -> ReedSolomon {
    ReedSolomon::new_with_kernel(k, m, kind)
        .unwrap()
        .with_algorithm(algorithm)
}

/// A codeword from the oracle.
fn codeword(k: usize, m: usize, len: usize) -> Vec<Vec<u8>> {
    let mut shards: Vec<Vec<u8>> = (0..k + m)
        .map(|s| (0..len).map(|p| fill_byte(s, p) ^ (p >> 8) as u8).collect())
        .collect();
    codec(k, m, KernelKind::Scalar, Algorithm::Matrix)
        .encode(&mut shards)
        .unwrap();
    shards
}

const SHAPES: &[(usize, usize)] = &[
    (1, 1),
    (1, 9),
    (3, 2),
    (4, 4),
    (5, 11),
    (10, 4),
    (16, 16),
    (17, 3),
    (33, 31),
    (50, 20),
    (64, 64),
    (100, 156),
    (128, 128),
    (129, 127),
    (200, 56),
    (255, 1),
    (1, 255),
];

fn shapes() -> &'static [(usize, usize)] {
    if cfg!(miri) { &SHAPES[..5] } else { SHAPES }
}

/// Lengths around the 64-byte block (shorter rows are padded, odd tails
/// overlap) and around the strip length.
fn lengths() -> &'static [usize] {
    if cfg!(miri) {
        &[1, 64, 65]
    } else {
        &[1, 31, 63, 64, 65, 127, 1000, 1024, 1025, 4096, 5003]
    }
}

#[test]
fn fft_encode_matches_matrix() {
    for &(k, m) in shapes() {
        for &len in lengths() {
            let want = codeword(k, m, len);
            for kind in ALL_KERNELS {
                if skip_unsupported(kind) {
                    continue;
                }
                let rs = codec(k, m, kind, Algorithm::Fft);
                let mut shards = Guarded::new(k + m, len);
                for (i, row) in want[..k].iter().enumerate() {
                    shards.shard_mut(i).copy_from_slice(row);
                }
                rs.encode(&mut shards.shards_mut()).unwrap();
                shards.assert_guards_intact();
                for (i, row) in want.iter().enumerate() {
                    assert!(
                        shards.shard(i) == row,
                        "{kind:?} {k}+{m} len={len} shard {i}"
                    );
                }
            }
        }
    }
}

/// Verify accepts a codeword and rejects one flipped bit in any shard, at the
/// start, middle and end.
#[test]
fn fft_verify_detects_any_flipped_shard() {
    for &(k, m) in shapes() {
        for len in if cfg!(miri) { [65, 1] } else { [5003, 40] } {
            let mut shards = codeword(k, m, len);
            for kind in ALL_KERNELS {
                if skip_unsupported(kind) {
                    continue;
                }
                let rs = codec(k, m, kind, Algorithm::Fft);
                assert!(rs.verify(&shards).unwrap(), "{kind:?} {k}+{m} len={len}");
                for i in 0..k + m {
                    for pos in [0, len / 2, len - 1] {
                        shards[i][pos] ^= 0x10;
                        assert!(
                            !rs.verify(&shards).unwrap(),
                            "{kind:?} {k}+{m} len={len} shard {i} pos {pos}"
                        );
                        shards[i][pos] ^= 0x10;
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)] // large buffers
fn fft_is_identical_at_any_thread_cap() {
    for (k, m, len) in [(20, 12, 300_001), (64, 64, 100_003), (128, 128, 65_536)] {
        let want = codeword(k, m, len);
        for cap in [1, 2, 7, usize::MAX] {
            let rs = ReedSolomon::new(k, m)
                .unwrap()
                .with_algorithm(Algorithm::Fft)
                .with_max_threads(cap);
            let mut shards = want.clone();
            for row in &mut shards[k..] {
                row.fill(0);
            }
            rs.encode(&mut shards).unwrap();
            assert!(shards == want, "{k}+{m} cap={cap}");
            assert!(rs.verify(&shards).unwrap(), "{k}+{m} cap={cap}");
            shards[k + m - 1][len - 1] ^= 1;
            assert!(!rs.verify(&shards).unwrap(), "{k}+{m} cap={cap}");
        }
    }
}

/// Shards move freely between codecs with different settings.
#[test]
fn algorithms_interoperate() {
    let all = [Algorithm::Auto, Algorithm::Matrix, Algorithm::Fft];
    let (k, m, len) = (20, 12, 130);
    let want = codeword(k, m, len);
    for writer in all {
        let mut shards = want.clone();
        shards[k..].iter_mut().for_each(|row| row.fill(0));
        let rs = ReedSolomon::new(k, m).unwrap().with_algorithm(writer);
        rs.encode(&mut shards).unwrap();
        for reader in all {
            let rs = ReedSolomon::new(k, m).unwrap().with_algorithm(reader);
            assert!(rs.verify(&shards).unwrap());
            let mut have: Vec<(Vec<u8>, bool)> =
                shards.iter().cloned().map(|s| (s, true)).collect();
            for lost in have.iter_mut().skip(14).take(m) {
                *lost = (vec![0; len], false);
            }
            rs.reconstruct(&mut have).unwrap();
            assert!(
                have.iter().map(|(s, _)| s).eq(&want),
                "{writer:?} to {reader:?}"
            );
        }
    }
}
