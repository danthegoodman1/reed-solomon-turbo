//! Differential fuzz target (PLAN.md Testing Strategy layer 7): arbitrary
//! (k, m, len <= 4096, data) must
//! - encode byte-identically to `reed-solomon-erasure` (independent
//!   pure-Rust oracle sharing no SIMD code with this crate),
//! - verify() its own codeword,
//! - survive an arbitrary <= m erasure pattern with an exact reconstruct
//!   round-trip (data and parity), under the best kernel this CPU has
//!   (AVX2+GFNI on the reference box) and either algorithm, with
//!   AddressSanitizer watching the real SIMD loads/stores.
//!
//! Shard counts are biased small (1..=48 each) for exec rate, with a 1-in-16
//! escape up to the full 255 so extreme configurations keep appearing; the
//! deterministic suites already pin the (1,255)/(255,1)/(128,128) edges.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use reed_solomon_turbo::{Algorithm, ReedSolomon};

#[derive(Arbitrary, Debug)]
struct Case {
    k_sel: u16,
    m_sel: u16,
    len_sel: u16,
    erase_seed: u64,
    fft: bool,
    data: Vec<u8>,
}

fn pick(sel: u16, other: usize) -> usize {
    let wide = sel % 16 == 15;
    let cap = if wide { 255 - other.min(254) } else { 48 };
    1 + (sel as usize / 16) % cap.max(1)
}

fuzz_target!(|case: Case| {
    let k = pick(case.k_sel, 0);
    let m = pick(case.m_sel, k);
    if k + m > 256 {
        return;
    }
    let len = 1 + (case.len_sel as usize) % 4096;

    // Data shards from the arbitrary bytes, cycled (an empty pool means
    // all-zero shards — still a valid case).
    let mut shards: Vec<Vec<u8>> = (0..k + m).map(|_| vec![0u8; len]).collect();
    if !case.data.is_empty() {
        let mut i = 0usize;
        for shard in shards.iter_mut().take(k) {
            for b in shard.iter_mut() {
                *b = case.data[i % case.data.len()];
                i += 1;
            }
        }
    }

    let turbo = ReedSolomon::new(k, m)
        .expect("valid shard counts")
        .with_algorithm(if case.fft { Algorithm::Fft } else { Algorithm::Matrix });
    let oracle = reed_solomon_erasure::galois_8::ReedSolomon::new(k, m).expect("oracle counts");

    let mut ours = shards.clone();
    turbo.encode(&mut ours).expect("encode");
    let mut theirs = shards.clone();
    oracle.encode(&mut theirs).expect("oracle encode");
    assert_eq!(ours, theirs, "codeword differs from reed-solomon-erasure");
    assert!(turbo.verify(&ours).expect("verify"), "verify rejects own codeword");

    // Arbitrary erasure pattern of e <= m distinct shards (xorshift-driven).
    let mut rng = case.erase_seed | 1;
    let mut step = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let e = (step() as usize) % (m + 1);
    let mut rec: Vec<(Vec<u8>, bool)> = ours.iter().map(|s| (s.clone(), true)).collect();
    let mut erased = 0;
    while erased < e {
        let idx = (step() as usize) % (k + m);
        if rec[idx].1 {
            rec[idx].0.fill(0xEE);
            rec[idx].1 = false;
            erased += 1;
        }
    }
    turbo.reconstruct(&mut rec).expect("reconstruct");
    for (i, (s, present)) in rec.iter().enumerate() {
        assert!(*present, "shard {i} flag not set");
        assert_eq!(s, &ours[i], "shard {i} differs after reconstruct");
    }
});
