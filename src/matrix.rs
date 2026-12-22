//! The Backblaze/klauspost systematic encoding matrix over GF(2^8), and the
//! closed-form interpolation rows that generate it and every decode matrix.
//!
//! The code is polynomial evaluation: the k data shards are the values at
//! points `0..k` of the unique polynomial of degree < k through them, and
//! parity shard p is that polynomial's value at point `k + p`. Any k shards
//! determine the polynomial, so encoding and decoding are the same operation —
//! evaluate at some points given the values at k others — and both take their
//! coefficients from [`interpolation_rows`].
#![forbid(unsafe_code)]

use crate::gf;

/// Row-major byte matrix over GF(2^8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl Matrix {
    pub(crate) fn row_count(&self) -> usize {
        self.rows
    }

    pub(crate) fn col_count(&self) -> usize {
        self.cols
    }

    /// Rows `r0..r1` as one contiguous row-major slice (the kernel's
    /// row-major coefficient-block shape).
    pub(crate) fn row_block(&self, r0: usize, r1: usize) -> &[u8] {
        debug_assert!(r0 <= r1 && r1 <= self.rows);
        &self.data[r0 * self.cols..r1 * self.cols]
    }
}

/// Coefficients that evaluate, at each of `targets`, the polynomial of degree
/// < k given by its values at the k points `sources`: row-major
/// `targets.len() × k`, in the kernels' coefficient-block layout.
///
/// Points are shard indices. They must be < 256, `sources` must be distinct,
/// and no target may be a source.
///
/// This is Lagrange interpolation. With `Z(x) = Π_j (x − s_j)`, the
/// coefficient of source `s_c` at target `x` is
/// `Z(x) / ((x − s_c) · Π_{j≠c} (s_c − s_j))`. Subtraction is XOR and products
/// are sums of discrete logs, so the block costs O(k² + k·targets) table
/// lookups.
pub(crate) fn interpolation_rows(sources: &[usize], targets: &[usize]) -> Vec<u8> {
    debug_assert!(targets.iter().all(|t| !sources.contains(t)));
    // log Π_j (x − s_j) mod 255. LOG[0] is 0, so when x is itself a source
    // its own zero factor drops out, leaving exactly Π_{j≠c} (s_c − s_j).
    // At most 255 terms of at most 254 each fit u32 with room to spare.
    let log_product = |x: usize| -> usize {
        let sum: u32 = sources.iter().map(|&s| u32::from(gf::LOG[x ^ s])).sum();
        (sum % 255) as usize
    };
    let source_logs: Vec<usize> = sources.iter().map(|&s| log_product(s)).collect();
    let mut rows = Vec::with_capacity(sources.len() * targets.len());
    for &x in targets {
        let zx = log_product(x);
        for (&s, &ds) in sources.iter().zip(&source_logs) {
            // Both subtrahends are < 255, so adding 510 keeps this positive.
            let log = zx + 510 - ds - gf::LOG[x ^ s] as usize;
            rows.push(gf::EXP[log % 255]);
        }
    }
    rows
}

/// The Backblaze/klauspost systematic encoding matrix for `k` data shards and
/// `total = k + m` total shards. The top k rows are the identity (systematic:
/// data shards pass through) and the bottom m rows generate parity.
///
/// Backblaze defines it as the `total × k` Vandermonde matrix at the distinct
/// points 0..total, right-multiplied by the inverse of its top k×k block. That
/// product maps values at points 0..k to coefficients and then to values at
/// 0..total, which is interpolation, so the parity rows come straight from
/// [`interpolation_rows`]. The tests check the two constructions byte for byte.
///
/// Why this is MDS (any k of the k+m shards suffice): a polynomial of degree
/// < k is determined by its values at any k distinct points. Note the classic
/// pitfall this construction avoids: *stacking* an identity on top of a raw
/// Vandermonde matrix is famously NOT MDS (Plank's 2005 correction); the
/// layer-4 erasure-pattern sweeps exist to catch exactly that class of bug.
pub(crate) fn systematic(k: usize, total: usize) -> Matrix {
    debug_assert!(k >= 1 && total > k && total <= 256);
    let points: Vec<usize> = (0..total).collect();
    let mut data = vec![0u8; k * k];
    for i in 0..k {
        data[i * k + i] = 1;
    }
    data.extend(interpolation_rows(&points[..k], &points[k..]));
    Matrix {
        rows: total,
        cols: k,
        data,
    }
}

/// Dense linear algebra for the test oracle: the Backblaze construction and
/// decode-by-inversion, computed from their definitions.
#[cfg(test)]
impl Matrix {
    pub(crate) fn zeroed(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![0; rows * cols],
        }
    }

    pub(crate) fn identity(n: usize) -> Self {
        let mut m = Matrix::zeroed(n, n);
        for i in 0..n {
            m.set(i, i, 1);
        }
        m
    }

    /// The (non-systematic) Vandermonde matrix with entry (r, c) = r^c, using
    /// the klauspost `galExp` convention 0^0 = 1. Row r evaluates a
    /// polynomial's coefficients at the field point r; the points 0..rows are
    /// distinct, which is what makes every square row-subset invertible.
    pub(crate) fn vandermonde(rows: usize, cols: usize) -> Self {
        let mut m = Matrix::zeroed(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                m.set(r, c, gf::exp_pow(r as u8, c));
            }
        }
        m
    }

    #[inline]
    pub(crate) fn get(&self, r: usize, c: usize) -> u8 {
        debug_assert!(r < self.rows && c < self.cols);
        self.data[r * self.cols + c]
    }

    #[inline]
    pub(crate) fn set(&mut self, r: usize, c: usize, v: u8) {
        debug_assert!(r < self.rows && c < self.cols);
        self.data[r * self.cols + c] = v;
    }

    /// Row `r` as a contiguous slice of `cols` coefficients.
    pub(crate) fn row(&self, r: usize) -> &[u8] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// A new matrix formed by gathering `indices` rows of `self`, in order.
    pub(crate) fn select_rows(&self, indices: &[usize]) -> Self {
        let mut m = Matrix::zeroed(indices.len(), self.cols);
        for (dst, &src) in indices.iter().enumerate() {
            m.data[dst * self.cols..(dst + 1) * self.cols].copy_from_slice(self.row(src));
        }
        m
    }

    pub(crate) fn sub_matrix(&self, r0: usize, c0: usize, r1: usize, c1: usize) -> Self {
        debug_assert!(r0 <= r1 && r1 <= self.rows && c0 <= c1 && c1 <= self.cols);
        let mut m = Matrix::zeroed(r1 - r0, c1 - c0);
        for r in r0..r1 {
            for c in c0..c1 {
                m.set(r - r0, c - c0, self.get(r, c));
            }
        }
        m
    }

    pub(crate) fn multiply(&self, rhs: &Matrix) -> Self {
        assert_eq!(self.cols, rhs.rows, "dimension mismatch");
        let mut out = Matrix::zeroed(self.rows, rhs.cols);
        for r in 0..self.rows {
            for c in 0..rhs.cols {
                let mut acc = 0u8;
                for i in 0..self.cols {
                    acc ^= gf::mul(self.get(r, i), rhs.get(i, c));
                }
                out.set(r, c, acc);
            }
        }
        out
    }

    /// Gauss–Jordan inversion over GF(2^8); `None` if singular. Over a field
    /// any nonzero pivot is exact, so "pivoting" is just finding one.
    pub(crate) fn invert(&self) -> Option<Matrix> {
        assert_eq!(self.rows, self.cols, "only square matrices invert");
        let n = self.rows;
        let w = 2 * n;
        // Augmented [self | I].
        let mut work = Matrix::zeroed(n, w);
        for r in 0..n {
            work.data[r * w..r * w + n].copy_from_slice(self.row(r));
            work.set(r, n + r, 1);
        }
        for col in 0..n {
            let pivot = (col..n).find(|&r| work.get(r, col) != 0)?;
            if pivot != col {
                for c in 0..w {
                    work.data.swap(pivot * w + c, col * w + c);
                }
            }
            let scale = gf::inv(work.get(col, col));
            if scale != 1 {
                for c in 0..w {
                    let v = gf::mul(work.get(col, c), scale);
                    work.set(col, c, v);
                }
            }
            for r in 0..n {
                let factor = work.get(r, col);
                if r == col || factor == 0 {
                    continue;
                }
                for c in 0..w {
                    let v = work.get(r, c) ^ gf::mul(factor, work.get(col, c));
                    work.set(r, c, v);
                }
            }
        }
        Some(work.sub_matrix(0, n, n, w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn identity_inverts_to_itself() {
        for n in 1..=8 {
            let i = Matrix::identity(n);
            assert_eq!(i.invert().unwrap(), i);
        }
    }

    /// The Backblaze definition: Vandermonde × inverse of its top square.
    fn systematic_by_inversion(k: usize, total: usize) -> Matrix {
        let vm = Matrix::vandermonde(total, k);
        let top_inv = vm.sub_matrix(0, 0, k, k).invert().unwrap();
        vm.multiply(&top_inv)
    }

    /// The closed-form encoding matrix equals the Backblaze definition.
    #[test]
    fn systematic_matches_inversion_small() {
        for k in 1..=8 {
            for m in 1..=8 {
                assert_eq!(
                    systematic(k, k + m),
                    systematic_by_inversion(k, k + m),
                    "{k}+{m}"
                );
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // hundreds of Gaussian eliminations; too slow under Miri
    fn systematic_matches_inversion_wide() {
        for k in 1..=255usize {
            for m in [1, 256 - k] {
                assert_eq!(
                    systematic(k, k + m),
                    systematic_by_inversion(k, k + m),
                    "{k}+{m}"
                );
            }
        }
    }

    /// Closed-form decode rows equal `encode rows × inverse of the source
    /// rows` for random source sets, for data and parity targets alike.
    #[test]
    #[cfg_attr(miri, ignore)] // large Gaussian eliminations; too slow under Miri
    fn decode_rows_match_inversion() {
        let mut rng = StdRng::seed_from_u64(0x11D_1A6);
        for &(k, m) in &[
            (1usize, 1usize),
            (4, 2),
            (10, 4),
            (17, 3),
            (50, 20),
            (128, 128),
        ] {
            let e = systematic_by_inversion(k, k + m);
            for _ in 0..20 {
                let mut points: Vec<usize> = (0..k + m).collect();
                for i in 0..points.len() {
                    let j = rng.random_range(i..points.len());
                    points.swap(i, j);
                }
                let (sources, targets) = points.split_at(k);
                let inverse = e.select_rows(sources).invert().unwrap();
                let want = e.select_rows(targets).multiply(&inverse);
                assert_eq!(interpolation_rows(sources, targets), want.data, "{k}+{m}");
            }
        }
    }

    #[test]
    fn vandermonde_entries() {
        let v = Matrix::vandermonde(6, 4);
        for r in 0..6 {
            for c in 0..4 {
                assert_eq!(v.get(r, c), gf::exp_pow(r as u8, c));
            }
        }
        // Row 0 is [1, 0, 0, ...] (0^0 = 1); row 1 is all ones.
        assert_eq!(v.row(0), &[1, 0, 0, 0]);
        assert_eq!(v.row(1), &[1, 1, 1, 1]);
    }

    #[test]
    fn invert_round_trip_random() {
        let mut rng = StdRng::seed_from_u64(0x11D_0001);
        for n in 1..=12 {
            // Draw random matrices until one is invertible; verify A·A⁻¹ = I.
            let inv = loop {
                let mut m = Matrix::zeroed(n, n);
                for r in 0..n {
                    for c in 0..n {
                        m.set(r, c, rng.random());
                    }
                }
                if let Some(inv) = m.invert() {
                    assert_eq!(m.multiply(&inv), Matrix::identity(n));
                    assert_eq!(inv.multiply(&m), Matrix::identity(n));
                    break inv;
                }
            };
            assert_eq!(inv.row_count(), n);
        }
    }

    #[test]
    fn singular_returns_none() {
        // Duplicate rows.
        let mut m = Matrix::zeroed(3, 3);
        for c in 0..3 {
            m.set(0, c, c as u8 + 1);
            m.set(1, c, c as u8 + 1);
            m.set(2, c, 7);
        }
        assert!(m.invert().is_none());
        // All-zero matrix.
        assert!(Matrix::zeroed(2, 2).invert().is_none());
    }

    /// Layer 4 construction unit check: systematic top block is the identity
    /// and the parity block has m rows (small configs; big ones below).
    #[test]
    fn systematic_top_is_identity_small() {
        for &(k, m) in &[(1usize, 1usize), (4, 2), (10, 4)] {
            let e = systematic(k, k + m);
            assert_eq!(e.row_count(), k + m);
            assert_eq!(e.col_count(), k);
            assert_eq!(e.sub_matrix(0, 0, k, k), Matrix::identity(k));
            assert_eq!(e.row_block(k, k + m).len(), m * k);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // large Gaussian eliminations; too slow under Miri
    fn systematic_top_is_identity_large() {
        for &(k, m) in &[(10usize, 30usize), (50, 20), (1, 255), (255, 1), (128, 128)] {
            let e = systematic(k, k + m);
            assert_eq!(e.row_count(), k + m);
            assert_eq!(e.col_count(), k);
            assert_eq!(e.sub_matrix(0, 0, k, k), Matrix::identity(k));
        }
    }

    /// Any k rows of the systematic matrix are invertible (spot MDS check on
    /// top of the layer-4 erasure sweeps; exhaustive for 4+2).
    #[test]
    fn all_row_subsets_invertible_4p2() {
        let e = systematic(4, 6);
        // Every 4-subset of the 6 rows.
        for a in 0..6usize {
            for b in a + 1..6 {
                for c in b + 1..6 {
                    for d in c + 1..6 {
                        let sub = e.select_rows(&[a, b, c, d]);
                        assert!(sub.invert().is_some(), "rows {a},{b},{c},{d} singular");
                    }
                }
            }
        }
    }
}
