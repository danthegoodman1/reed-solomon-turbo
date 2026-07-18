//! Helpers shared by the integration-test binaries.
#![allow(dead_code)] // each test binary uses its own subset

use rand::Rng;
use rand::rngs::StdRng;
use reed_solomon_turbo::{KernelKind, ReedSolomon};

/// Every kernel level, in escalation order per architecture (scalar, then
/// the x86-64 levels, then aarch64 NEON — cross-architecture levels report
/// unsupported and get skipped). Suites iterating this must call
/// [`skip_unsupported`] per level.
pub const ALL_KERNELS: [KernelKind; 6] = [
    KernelKind::Scalar,
    KernelKind::Ssse3,
    KernelKind::Avx2,
    KernelKind::Avx2Gfni,
    KernelKind::Avx512Gfni,
    KernelKind::Neon,
];

/// True (after printing a skip notice) when the CPU lacks `kind`.
pub fn skip_unsupported(kind: KernelKind) -> bool {
    if kind.supported() {
        false
    } else {
        eprintln!("skipping {kind:?}: not supported by this CPU");
        true
    }
}

/// Levels the full end-to-end suites (golden/patterns/contract) run under:
/// always `Scalar`, plus whatever level `ReedSolomon::new` selects right now
/// — the best available one, or the `RS_TURBO_FORCE` level when that is set
/// (which is how the SDE runs steer these suites onto avx512/gfni and the
/// QEMU aarch64 runs onto neon).
pub fn suite_levels() -> Vec<KernelKind> {
    let selected = ReedSolomon::new(2, 1).unwrap().kernel_kind();
    let mut levels = vec![KernelKind::Scalar];
    if selected != KernelKind::Scalar {
        levels.push(selected);
    }
    levels
}

/// Position-encoded fill byte — the same `(shard*31 + pos*7 + 3) % 256`
/// formula the klauspost golden generator uses, so any swapped, skipped, or
/// duplicated byte position is visible.
pub fn fill_byte(shard: usize, pos: usize) -> u8 {
    ((shard * 31 + pos * 7 + 3) % 256) as u8
}

pub const GUARD: usize = 16;
pub const CANARY: u8 = 0xAA;

/// Shards allocated inside larger buffers with `CANARY` guard bytes before
/// and after each shard, so any out-of-bounds write is detected.
pub struct Guarded {
    bufs: Vec<Vec<u8>>,
    len: usize,
}

impl Guarded {
    pub fn new(n: usize, len: usize) -> Self {
        Guarded {
            bufs: vec![vec![CANARY; len + 2 * GUARD]; n],
            len,
        }
    }

    pub fn shard(&self, i: usize) -> &[u8] {
        &self.bufs[i][GUARD..GUARD + self.len]
    }

    pub fn shard_mut(&mut self, i: usize) -> &mut [u8] {
        let len = self.len;
        &mut self.bufs[i][GUARD..GUARD + len]
    }

    pub fn shards(&self) -> Vec<&[u8]> {
        self.bufs
            .iter()
            .map(|b| &b[GUARD..GUARD + self.len])
            .collect()
    }

    pub fn shards_mut(&mut self) -> Vec<&mut [u8]> {
        let len = self.len;
        self.bufs
            .iter_mut()
            .map(|b| &mut b[GUARD..GUARD + len])
            .collect()
    }

    /// Panics if any guard byte was touched.
    pub fn assert_guards_intact(&self) {
        for (i, b) in self.bufs.iter().enumerate() {
            assert!(
                b[..GUARD].iter().all(|&x| x == CANARY),
                "front guard of shard {i} clobbered"
            );
            assert!(
                b[GUARD + self.len..].iter().all(|&x| x == CANARY),
                "back guard of shard {i} clobbered"
            );
        }
    }
}

/// All size-`take` subsets of `0..n`, lexicographic.
pub fn combinations(n: usize, take: usize) -> Vec<Vec<usize>> {
    assert!(take >= 1 && take <= n);
    let mut out = Vec::new();
    let mut idx: Vec<usize> = (0..take).collect();
    loop {
        out.push(idx.clone());
        // Rightmost position that can still advance.
        let mut i = take;
        loop {
            if i == 0 {
                return out;
            }
            i -= 1;
            if idx[i] != n - take + i {
                break;
            }
        }
        idx[i] += 1;
        for j in i + 1..take {
            idx[j] = idx[j - 1] + 1;
        }
    }
}

/// `count` distinct indices in `0..n` via partial Fisher-Yates.
pub fn random_distinct(rng: &mut StdRng, n: usize, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..n).collect();
    for i in 0..count {
        let j = rng.random_range(i..n);
        all.swap(i, j);
    }
    all.truncate(count);
    all
}

/// `n` random shards of `len` bytes.
pub fn random_shards(rng: &mut StdRng, n: usize, len: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|_| {
            let mut v = vec![0u8; len];
            rng.fill(&mut v[..]);
            v
        })
        .collect()
}
