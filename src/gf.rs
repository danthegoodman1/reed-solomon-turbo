//! GF(2^8) arithmetic over the polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D) —
//! the field used by klauspost/reedsolomon, reed-solomon-erasure, and the
//! Backblaze reference implementation — with every lookup table built by
//! `const fn` at compile time.
//!
//! Besides the scalar EXP/LOG/MUL tables, this module builds (and the test
//! suite exhaustively certifies) the constant tables the SIMD kernels
//! consume: the GFNI `gf2p8affineqb` affine operands and the pshufb/NEON
//! low/high nibble tables.
#![forbid(unsafe_code)]

/// Low byte of the reduction polynomial 0x11D. When the high bit of a byte is
/// shifted out during a carry-less multiply, the overflow (x^8) is replaced by
/// x^4 + x^3 + x^2 + 1.
const POLY_LOW: u8 = 0x1D;

/// Definitional "peasant" carry-less multiply modulo 0x11D. Only used at
/// compile time to build the tables; runtime code goes through [`MUL`].
const fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut r = 0u8;
    while b != 0 {
        if b & 1 != 0 {
            r ^= a;
        }
        let overflow = a & 0x80 != 0;
        a <<= 1;
        if overflow {
            a ^= POLY_LOW;
        }
        b >>= 1;
    }
    r
}

const fn build_exp_log() -> ([u8; 512], [u8; 256]) {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    // 0x11D is primitive, so x (= 2) generates the whole multiplicative group
    // of order 255 (the log/exp round-trip test certifies this bijection).
    let mut x: u8 = 1;
    let mut i = 0;
    while i < 255 {
        exp[i] = x;
        log[x as usize] = i as u8;
        x = gmul(x, 2);
        i += 1;
    }
    // Duplicate the cycle so `exp[log(a) + log(b)]` (index <= 508) needs no
    // modulo reduction.
    while i < 512 {
        exp[i] = exp[i - 255];
        i += 1;
    }
    (exp, log)
}

const EXP_LOG: ([u8; 512], [u8; 256]) = build_exp_log();

/// `EXP[i] = 2^(i mod 255)`; doubled so exponent sums up to 508 index directly.
pub(crate) static EXP: [u8; 512] = EXP_LOG.0;

/// `LOG[a]` = discrete log of `a` base 2, for `a != 0`. Zero has no log;
/// `LOG[0]` is 0, so a zero factor drops out of a sum of logs.
pub(crate) static LOG: [u8; 256] = EXP_LOG.1;

const fn build_mul() -> [[u8; 256]; 256] {
    let mut t = [[0u8; 256]; 256];
    let mut a = 0;
    while a < 256 {
        let mut b = 0;
        while b < 256 {
            t[a][b] = gmul(a as u8, b as u8);
            b += 1;
        }
        a += 1;
    }
    t
}

/// Full product table: `MUL[a][b] = a·b` in GF(2^8)/0x11D.
pub(crate) static MUL: [[u8; 256]; 256] = build_mul();

/// Builds the `gf2p8affineqb` operand for multiply-by-`c`.
///
/// Layout (PLAN.md Appendix A3, brute-force verified on GFNI hardware against
/// all 256 inputs): let M be the 8x8 GF(2) matrix of the linear map x -> c·x,
/// i.e. column j of M is the bit pattern of c·x^j (M[i][j] = bit i of
/// `gmul(c, 1 << j)`). Then qword byte k holds row (7-k) of M in natural bit
/// order (bit b of the byte = M[7-k][b]).
///
/// With that layout the instruction's definition
/// `dst.bit[i] = parity(qword.byte[7-i] & src)` evaluates row i of M against
/// the input's bits — exactly the matrix-vector product M·x = c·x.
const fn gfni_matrix(c: u8) -> u64 {
    let mut out = 0u64;
    let mut k = 0;
    while k < 8 {
        let row = 7 - k;
        let mut byte = 0u8;
        let mut j = 0;
        while j < 8 {
            let col = gmul(c, 1 << j);
            byte |= ((col >> row) & 1) << j;
            j += 1;
        }
        out |= (byte as u64) << (8 * k);
        k += 1;
    }
    out
}

const fn build_gfni() -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut c = 0;
    while c < 256 {
        t[c] = gfni_matrix(c as u8);
        c += 1;
    }
    t
}

/// `GFNI_AFFINE[c]` is the 64-bit `gf2p8affineqb` operand computing x -> c·x.
/// Consumed by the Phase 2 AVX2/AVX-512 GFNI kernels; certified now by the
/// layer-2 exhaustive tests (scalar emulation of the instruction vs [`MUL`]).
#[allow(dead_code)] // Unused on targets without the SIMD kernels (non-x86_64).
pub(crate) static GFNI_AFFINE: [u64; 256] = build_gfni();

const fn build_nibbles() -> ([[u8; 16]; 256], [[u8; 16]; 256]) {
    let mut lo = [[0u8; 16]; 256];
    let mut hi = [[0u8; 16]; 256];
    let mut c = 0;
    while c < 256 {
        let mut n = 0;
        while n < 16 {
            lo[c][n] = gmul(c as u8, n as u8);
            hi[c][n] = gmul(c as u8, (n as u8) << 4);
            n += 1;
        }
        c += 1;
    }
    (lo, hi)
}

const NIBBLES: ([[u8; 16]; 256], [[u8; 16]; 256]) = build_nibbles();

/// `MUL_LO[c][n] = c·n` for nibble n < 16. Because the field product is linear
/// over XOR, `c·x = MUL_LO[c][x & 15] ^ MUL_HI[c][x >> 4]` — the pshufb/NEON
/// `tbl` kernel identity (each 16-byte row is one shuffle table).
#[allow(dead_code)] // Unused on targets without SIMD kernels (neither x86-64 nor aarch64).
pub(crate) static MUL_LO: [[u8; 16]; 256] = NIBBLES.0;

/// `MUL_HI[c][n] = c·(n << 4)` for nibble n < 16; see [`MUL_LO`].
#[allow(dead_code)] // Unused on targets without SIMD kernels (neither x86-64 nor aarch64).
pub(crate) static MUL_HI: [[u8; 16]; 256] = NIBBLES.1;

/// GF(2^8) product via the compile-time table.
#[cfg(test)]
#[inline]
pub(crate) fn mul(a: u8, b: u8) -> u8 {
    MUL[a as usize][b as usize]
}

/// Multiplicative inverse. `a` must be nonzero.
#[cfg(test)]
#[inline]
pub(crate) fn inv(a: u8) -> u8 {
    debug_assert_ne!(a, 0, "zero has no inverse");
    EXP[255 - LOG[a as usize] as usize]
}

/// `a^n` with the same conventions as klauspost's `galExp`: `a^0 = 1` for
/// every `a` (including 0, giving the Vandermonde matrix its ones column) and
/// `0^n = 0` for `n > 0`.
#[cfg(test)]
pub(crate) fn exp_pow(a: u8, n: usize) -> u8 {
    if n == 0 {
        return 1;
    }
    if a == 0 {
        return 0;
    }
    EXP[(LOG[a as usize] as usize * n) % 255]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent reference multiply, deliberately structured differently
    /// from the const-fn `gmul` used to build the tables: full polynomial
    /// product into 15 bits, then long division by 0x11D.
    fn ref_mul(a: u8, b: u8) -> u8 {
        let mut prod: u16 = 0;
        for i in 0..8 {
            if (a >> i) & 1 == 1 {
                prod ^= (b as u16) << i;
            }
        }
        for bit in (8..16).rev() {
            if (prod >> bit) & 1 == 1 {
                prod ^= 0x11D << (bit - 8);
            }
        }
        prod as u8
    }

    /// Scalar emulation of `gf2p8affineqb(x, m, 0)` per the Intel SDM:
    /// output bit i = parity(matrix qword byte (7-i) AND input byte).
    fn affine_apply(m: u64, x: u8) -> u8 {
        let mut r = 0u8;
        for i in 0..8 {
            let row = (m >> (8 * (7 - i))) as u8;
            r |= (((row & x).count_ones() as u8) & 1) << i;
        }
        r
    }

    /// Layer 1: all 65,536 products against the independent reference.
    #[test]
    #[cfg_attr(miri, ignore)] // exhaustive; too slow under Miri
    fn mul_table_exhaustive_vs_reference() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                assert_eq!(MUL[a as usize][b as usize], ref_mul(a, b), "a={a} b={b}");
            }
        }
    }

    /// Layer 1 (Miri-sized slice of the above).
    #[test]
    fn mul_table_sample_vs_reference() {
        for &a in &[0u8, 1, 2, 3, 29, 91, 128, 187, 254, 255] {
            for b in 0..=255u8 {
                assert_eq!(MUL[a as usize][b as usize], ref_mul(a, b), "a={a} b={b}");
            }
        }
    }

    /// Layer 1: every nonzero element has a working inverse.
    #[test]
    fn inverses() {
        for a in 1..=255u8 {
            assert_eq!(mul(a, inv(a)), 1, "a={a} inv={}", inv(a));
        }
    }

    /// Layer 1: log/exp are mutually inverse bijections, which also certifies
    /// that 2 generates the full multiplicative group (0x11D primitive).
    #[test]
    fn log_exp_round_trip() {
        for i in 0..255 {
            assert_eq!(LOG[EXP[i] as usize] as usize, i);
            assert_eq!(EXP[i + 255], EXP[i], "doubled table mismatch at {i}");
        }
        for a in 1..=255u8 {
            assert_eq!(EXP[LOG[a as usize] as usize], a);
        }
    }

    /// Layer 1: associativity and distributivity over all 256^3 triples
    /// (~seconds in an optimized build).
    #[test]
    #[cfg_attr(miri, ignore)] // 16.7M triples; too slow under Miri
    fn associativity_distributivity_exhaustive() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let ab = mul(a, b);
                for c in 0..=255u8 {
                    assert_eq!(mul(a, mul(b, c)), mul(ab, c), "assoc a={a} b={b} c={c}");
                    assert_eq!(
                        mul(a, b ^ c),
                        mul(a, b) ^ mul(a, c),
                        "distrib a={a} b={b} c={c}"
                    );
                }
            }
        }
    }

    /// Layer 1: commutativity over all pairs (cheap side theorem).
    #[test]
    #[cfg_attr(miri, ignore)]
    fn commutativity_exhaustive() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                assert_eq!(mul(a, b), mul(b, a));
            }
        }
    }

    /// Layer 1: exp_pow matches repeated multiplication (klauspost galExp
    /// conventions incl. 0^0 = 1).
    #[test]
    fn exp_pow_matches_repeated_mul() {
        for a in 0..=255u8 {
            let mut acc = 1u8;
            for n in 0..20 {
                assert_eq!(exp_pow(a, n), acc, "a={a} n={n}");
                acc = mul(acc, a);
            }
        }
        assert_eq!(exp_pow(0, 0), 1);
        assert_eq!(exp_pow(0, 5), 0);
    }

    /// Layer 2: the GFNI affine operand computes c·x for every (c, x), via
    /// scalar emulation of the instruction semantics (the packing itself was
    /// brute-force verified on GFNI hardware — PLAN.md A3).
    #[test]
    #[cfg_attr(miri, ignore)] // exhaustive; Miri runs the sampled variant
    fn gfni_affine_exhaustive() {
        for c in 0..=255u8 {
            for x in 0..=255u8 {
                assert_eq!(
                    affine_apply(GFNI_AFFINE[c as usize], x),
                    mul(c, x),
                    "c={c} x={x}"
                );
            }
        }
    }

    /// Layer 2 (Miri-sized slice of the above).
    #[test]
    fn gfni_affine_sample() {
        for &c in &[0u8, 1, 2, 3, 29, 91, 187, 255] {
            for x in 0..=255u8 {
                assert_eq!(affine_apply(GFNI_AFFINE[c as usize], x), mul(c, x));
            }
        }
    }

    /// Layer 2: the lo/hi nibble tables reproduce c·x for every (c, x).
    #[test]
    #[cfg_attr(miri, ignore)] // exhaustive; Miri runs the sampled variant
    fn nibble_tables_exhaustive() {
        for c in 0..=255usize {
            for x in 0..=255u8 {
                assert_eq!(
                    MUL_LO[c][(x & 0xF) as usize] ^ MUL_HI[c][(x >> 4) as usize],
                    MUL[c][x as usize],
                    "c={c} x={x}"
                );
            }
        }
    }

    /// Layer 2 (Miri-sized slice of the above).
    #[test]
    fn nibble_tables_sample() {
        for &c in &[0usize, 1, 2, 91, 187, 255] {
            for x in 0..=255u8 {
                assert_eq!(
                    MUL_LO[c][(x & 0xF) as usize] ^ MUL_HI[c][(x >> 4) as usize],
                    MUL[c][x as usize]
                );
            }
        }
    }
}
