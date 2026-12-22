//! Additive FFT over GF(2^8): wide encodes in O(n log n) row operations.
//!
//! Encoding evaluates, at points `k..k + m`, the polynomial of degree < k
//! whose values at points `0..k` are the data shards (see `matrix`). The
//! matrix does that in `k·m` products. The Lin–Chung–Han transform does it in
//! about `n·log2 n`, because the points `0..2^r` form a linear space over
//! GF(2). Both compute the same function, so the parity bytes are identical.
//!
//! ## The transform
//!
//! Let `s_j(x) = Π_{a < 2^j} (x − a)`, scaled to `ŝ_j = s_j / s_j(2^j)`. It is
//! GF(2)-linear, zero on `0..2^j`, and one at `2^j`. Polynomials are written
//! in the basis `X_i = Π ŝ_j` over the set bits j of i. A polynomial of
//! degree < 2^(j+1) then splits into coefficient halves as `lo + ŝ_j·hi`, and
//! on the points `off..off + 2^(j+1)` (`off` a multiple of the length) `ŝ_j`
//! takes two values: `w = ŝ_j(off)` on the lower half and `w + 1` on the
//! upper. So one butterfly per coefficient pair, `(lo + w·hi, lo + w·hi +
//! hi)`, reduces the problem to two half-size ones. [`Builder::forward`]
//! applies this recursively, and [`Builder::inverse`] undoes it.
//!
//! ## Programs
//!
//! A [`Program`] is the transform for one shape, flattened to a list of
//! operations on whole rows. [`Builder`] records operations on abstract
//! values and simplifies as it goes (zero operands vanish, multiplications by
//! one disappear). [`Builder::finish`] drops operations no output needs and
//! assigns scratch rows, reusing each as soon as its value is dead.
//! `kernels::fft` executes programs at every SIMD level.
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use crate::gf;

/// Row operation kinds. Operands are `a, b, c, d = src` with factors
/// `u, v, w`; results go to `dst` in the same order. `+` is XOR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Two inverse layers: butterflies `(a, b; u)` and `(c, d; v)`, then
    /// `(a, c; w)` and `(b, d; w)`.
    Inverse4,
    /// Two forward layers: butterflies `(a, c; w)` and `(b, d; w)`, then
    /// `(a, b; u)` and `(c, d; v)`.
    Forward4,
    /// One inverse butterfly: `b' = a + b`, `a' = a + u·b'`.
    Inverse2,
    /// One forward butterfly: `a' = a + u·b`, `b' = a' + b`.
    Forward2,
    /// `a + u·b`.
    MulAdd,
    /// `a + u·b + v·c + w·d`.
    MulAdd3,
    /// `u·a`.
    Mul,
    /// `a + b`.
    Add,
}

impl Kind {
    /// How many of `src` and of `dst` this kind uses.
    pub(crate) fn arity(self) -> (usize, usize) {
        match self {
            Kind::Inverse4 | Kind::Forward4 => (4, 4),
            Kind::Inverse2 | Kind::Forward2 => (2, 2),
            Kind::MulAdd3 => (4, 1),
            Kind::MulAdd | Kind::Add => (2, 1),
            Kind::Mul => (1, 1),
        }
    }

    /// Relative run time, fitted with `KernelKind::fft_products`.
    fn cost(self) -> usize {
        match self {
            Kind::Inverse4 | Kind::Forward4 => 4,
            Kind::Inverse2 | Kind::Forward2 | Kind::MulAdd3 => 2,
            Kind::MulAdd | Kind::Mul | Kind::Add => 1,
        }
    }
}

/// One row operation. Unused `src`/`dst` slots hold row 0 and are ignored.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Op {
    pub(crate) kind: Kind,
    pub(crate) factors: [u8; 3],
    pub(crate) src: [u16; 4],
    pub(crate) dst: [u16; 4],
}

/// Most scratch rows a program may use.
pub(crate) const MAX_SCRATCH_ROWS: usize = 256;

/// A straight-line sequence of row operations computing `outputs` rows from
/// `inputs` rows. Rows are numbered inputs first, then outputs, then scratch.
///
/// Every program satisfies these invariants, which the unsafe executor relies
/// on ([`Program::new`] checks them):
/// - every row index is below `inputs + outputs + scratch`;
/// - no operation writes an input row, and one operation's destinations are
///   distinct;
/// - every row an operation reads is an input or was written earlier;
/// - every output row is written.
#[derive(Debug)]
pub(crate) struct Program {
    ops: Vec<Op>,
    inputs: usize,
    outputs: usize,
    scratch: usize,
}

impl Program {
    fn new(ops: Vec<Op>, inputs: usize, outputs: usize, scratch: usize) -> Self {
        assert!(inputs + outputs <= 256 && scratch <= MAX_SCRATCH_ROWS);
        let mut written = vec![false; inputs + outputs + scratch];
        written[..inputs].fill(true);
        for op in &ops {
            let (reads, writes) = op.kind.arity();
            let dst = &op.dst[..writes];
            assert!(op.src[..reads].iter().all(|&r| written[usize::from(r)]));
            assert!(dst.iter().all(|&r| usize::from(r) >= inputs));
            assert!((1..writes).all(|i| !dst[..i].contains(&dst[i])));
            for &r in dst {
                written[usize::from(r)] = true;
            }
        }
        assert!(written[..inputs + outputs].iter().all(|&w| w));
        Program {
            ops,
            inputs,
            outputs,
            scratch,
        }
    }

    pub(crate) fn ops(&self) -> &[Op] {
        &self.ops
    }

    pub(crate) fn inputs(&self) -> usize {
        self.inputs
    }

    pub(crate) fn outputs(&self) -> usize {
        self.outputs
    }

    pub(crate) fn scratch(&self) -> usize {
        self.scratch
    }

    /// Relative run time per byte position. `KernelKind::fft_products`
    /// converts it to matrix products.
    pub(crate) fn cost(&self) -> usize {
        self.ops.iter().map(|op| op.kind.cost()).sum()
    }

    /// The encode program for `k` data and `m` parity shards: data rows in,
    /// parity rows out.
    pub(crate) fn encode(k: usize, m: usize) -> Self {
        debug_assert!(k >= 1 && m >= 1 && k + m <= 256);
        let mut b = Builder::new(k);
        // The first k of n points are known; so are the top n − k
        // coefficients, which are zero because the degree is < k.
        let n = k.next_power_of_two();
        let mut known = b.inputs();
        known.resize(n, ZERO);
        let (coefficients, mut parity) = b.interpolate(&known, 0, k);
        let mut off = n;
        while parity.len() < m {
            parity.extend(b.forward(&coefficients, off));
            off += n;
        }
        b.finish(&parity[..m])
    }

    /// The program rebuilding the shards `missing` from the k shards
    /// `chosen`, for a code of `total` shards. Rows follow the order of the
    /// two slices.
    ///
    /// Let f be the data polynomial, E the points of `0..n` outside `chosen`
    /// (n is `total` rounded up to a power of two), and Λ the polynomial with
    /// roots E. The product f·Λ has degree < n and is known on all of `0..n`:
    /// zero on E, `f·Λ` on `chosen`. An inverse transform gives its
    /// coefficients. At a point e of E its derivative is `f(e)·Λ'(e)`, so
    /// differentiating, transforming forward and dividing by `Λ'(e)` yields
    /// f(e).
    pub(crate) fn decode(total: usize, chosen: &[usize], missing: &[usize]) -> Self {
        let n = total.next_power_of_two();
        let mut erased = vec![true; n];
        for &c in chosen {
            erased[c] = false;
        }
        // The log of Π (x − e) over E without x: Λ(x) at a chosen x, Λ'(x) at
        // an erased x. LOG[0] is 0, so e = x adds nothing.
        let roots: Vec<usize> = (0..n).filter(|&e| erased[e]).collect();
        let locator_log = |x: usize| {
            let sum: usize = roots.iter().map(|&e| usize::from(gf::LOG[x ^ e])).sum();
            sum % 255
        };
        let mut b = Builder::new(chosen.len());
        let mut values = vec![ZERO; n];
        for (input, &c) in b.inputs().into_iter().zip(chosen) {
            values[c] = b.mul(gf::EXP[locator_log(c)], input);
        }
        let coefficients = b.inverse(&values, 0);
        let derivative = b.differentiate(&coefficients);
        let values = b.forward(&derivative, 0);
        let outputs: Vec<Value> = missing
            .iter()
            .map(|&e| b.mul(gf::EXP[255 - locator_log(e)], values[e]))
            .collect();
        b.finish(&outputs)
    }
}

/// `ŝ_j(x)` for every level j and point x (module docs).
fn subspace_polynomials() -> &'static [[u8; 256]; 8] {
    static TABLE: OnceLock<[[u8; 256]; 8]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [[0u8; 256]; 8];
        // s_0(x) = x, and s_{j+1}(x) = s_j(x)·(s_j(x) + s_j(2^j)).
        let mut s: [u8; 256] = core::array::from_fn(|x| x as u8);
        for (j, normalized) in table.iter_mut().enumerate() {
            let top = s[1 << j];
            let scale = gf::inv(top);
            for (out, s) in normalized.iter_mut().zip(&mut s) {
                *out = gf::mul(*s, scale);
                *s = gf::mul(*s, *s ^ top);
            }
        }
        table
    })
}

/// The derivative of `ŝ_j` for every level j. It is a constant, because a
/// GF(2)-linear polynomial has only `x^(2^i)` terms.
fn subspace_derivatives() -> [u8; 8] {
    // The x coefficient of s_{j+1} = s_j² + s_j(2^j)·s_j is s_j(2^j) times
    // that of s_j, and ŝ_j divides it by s_j(2^j).
    let mut coefficient = 1;
    core::array::from_fn(|j| {
        let top = (0..1usize << j).fold(1u8, |p, a| gf::mul(p, ((1 << j) ^ a) as u8));
        let normalized = gf::mul(coefficient, gf::inv(top));
        coefficient = gf::mul(coefficient, top);
        normalized
    })
}

/// A value computed by a [`Builder`]: an input row or an operation's result.
type Value = u32;

/// The all-zero row. Operations on it simplify away.
const ZERO: Value = 0;

/// An operation on values: kind, factors, sources, results.
type ValueOp = (Kind, [u8; 3], [Value; 4], [Value; 4]);

/// Records row operations in static single-assignment form: each operation
/// defines fresh values.
struct Builder {
    ops: Vec<ValueOp>,
    inputs: usize,
    next: Value,
    twiddles: &'static [[u8; 256]; 8],
}

impl Builder {
    fn new(inputs: usize) -> Self {
        Builder {
            ops: Vec::new(),
            inputs,
            next: inputs as Value + 1,
            twiddles: subspace_polynomials(),
        }
    }

    fn inputs(&self) -> Vec<Value> {
        (1..=self.inputs as Value).collect()
    }

    /// Records one operation and returns its results.
    fn push(&mut self, kind: Kind, factors: [u8; 3], src: [Value; 4]) -> [Value; 4] {
        let mut dst = [ZERO; 4];
        for d in &mut dst[..kind.arity().1] {
            *d = self.next;
            self.next += 1;
        }
        self.ops.push((kind, factors, src, dst));
        dst
    }

    /// `a + b`.
    fn add(&mut self, a: Value, b: Value) -> Value {
        match (a, b) {
            (ZERO, x) | (x, ZERO) => x,
            _ if a == b => ZERO,
            _ => self.push(Kind::Add, [0; 3], [a, b, ZERO, ZERO])[0],
        }
    }

    /// `f·a`.
    fn mul(&mut self, f: u8, a: Value) -> Value {
        match (f, a) {
            (0, _) | (_, ZERO) => ZERO,
            (1, _) => a,
            _ => self.push(Kind::Mul, [f, 0, 0], [a, ZERO, ZERO, ZERO])[0],
        }
    }

    /// `a + f·b`.
    fn mul_add(&mut self, a: Value, f: u8, b: Value) -> Value {
        match (a, f, b) {
            (_, 0, _) | (_, _, ZERO) => a,
            (ZERO, _, _) => self.mul(f, b),
            (_, 1, _) => self.add(a, b),
            _ => self.push(Kind::MulAdd, [f, 0, 0], [a, b, ZERO, ZERO])[0],
        }
    }

    /// `a + Σ f·b` over `terms`.
    fn mul_add_all(&mut self, mut a: Value, terms: &[(u8, Value)]) -> Value {
        for group in terms.chunks(3) {
            a = match *group {
                [(u, b), (v, c), (w, d)] if a != ZERO => {
                    self.push(Kind::MulAdd3, [u, v, w], [a, b, c, d])[0]
                }
                _ => group.iter().fold(a, |a, &(f, b)| self.mul_add(a, f, b)),
            };
        }
        a
    }

    /// Coefficients of `p' + p`, where p has `coefficients`.
    ///
    /// By the product rule `X_i' = Σ ŝ_b'·X_(i − 2^b)` over the set bits b of
    /// i. The decoder reads the result only where p is zero, so including p
    /// is harmless, and it gives every sum a row to accumulate onto.
    fn differentiate(&mut self, coefficients: &[Value]) -> Vec<Value> {
        let n = coefficients.len();
        let slopes = subspace_derivatives();
        (0..n)
            .map(|i| {
                let terms: Vec<(u8, Value)> = (0..n.trailing_zeros() as usize)
                    .filter(|b| i >> b & 1 == 0)
                    .map(|b| (slopes[b], coefficients[i | 1 << b]))
                    .filter(|&(_, v)| v != ZERO)
                    .collect();
                self.mul_add_all(coefficients[i], &terms)
            })
            .collect()
    }

    fn inverse2(&mut self, a: Value, b: Value, f: u8) -> (Value, Value) {
        if a == ZERO || b == ZERO || f == 0 {
            let b = self.add(a, b);
            return (self.mul_add(a, f, b), b);
        }
        let [a, b, ..] = self.push(Kind::Inverse2, [f, 0, 0], [a, b, ZERO, ZERO]);
        (a, b)
    }

    fn forward2(&mut self, a: Value, b: Value, f: u8) -> (Value, Value) {
        if a == ZERO || b == ZERO || f == 0 {
            let a = self.mul_add(a, f, b);
            return (a, self.add(a, b));
        }
        let [a, b, ..] = self.push(Kind::Forward2, [f, 0, 0], [a, b, ZERO, ZERO]);
        (a, b)
    }

    fn inverse4(&mut self, src: [Value; 4], factors: [u8; 3]) -> [Value; 4] {
        if !src.contains(&ZERO) {
            return self.push(Kind::Inverse4, factors, src);
        }
        let ([a, b, c, d], [u, v, w]) = (src, factors);
        let (a, b) = self.inverse2(a, b, u);
        let (c, d) = self.inverse2(c, d, v);
        let (a, c) = self.inverse2(a, c, w);
        let (b, d) = self.inverse2(b, d, w);
        [a, b, c, d]
    }

    fn forward4(&mut self, src: [Value; 4], factors: [u8; 3]) -> [Value; 4] {
        if !src.contains(&ZERO) {
            return self.push(Kind::Forward4, factors, src);
        }
        let ([a, b, c, d], [u, v, w]) = (src, factors);
        let (a, c) = self.forward2(a, c, w);
        let (b, d) = self.forward2(b, d, w);
        let (a, b) = self.forward2(a, b, u);
        let (c, d) = self.forward2(c, d, v);
        [a, b, c, d]
    }

    /// `ŝ_j(off)` where `half = 2^j`: the factor joining two halves of that
    /// length at `off`.
    fn twiddle(&self, half: usize, off: usize) -> u8 {
        self.twiddles[half.trailing_zeros() as usize][off]
    }

    /// Factors for two layers over four quarters of length `q` at `off`.
    fn twiddles4(&self, q: usize, off: usize) -> [u8; 3] {
        [
            self.twiddle(q, off),
            self.twiddle(q, off + 2 * q),
            self.twiddle(2 * q, off),
        ]
    }

    /// Coefficients of the polynomial with `values` at the points
    /// `off..off + values.len()`. The length is a power of two dividing `off`.
    fn inverse(&mut self, values: &[Value], off: usize) -> Vec<Value> {
        let n = values.len();
        match n {
            1 => values.to_vec(),
            2 => {
                let (a, b) = self.inverse2(values[0], values[1], self.twiddle(1, off));
                vec![a, b]
            }
            _ => {
                let q = n / 4;
                let mut out = Vec::with_capacity(n);
                for t in 0..4 {
                    out.extend(self.inverse(&values[t * q..(t + 1) * q], off + t * q));
                }
                let factors = self.twiddles4(q, off);
                for i in 0..q {
                    let at = [i, q + i, 2 * q + i, 3 * q + i];
                    let new = self.inverse4(at.map(|j| out[j]), factors);
                    for (j, v) in at.into_iter().zip(new) {
                        out[j] = v;
                    }
                }
                out
            }
        }
    }

    /// Values at the points `off..off + coefficients.len()`: the inverse of
    /// [`Self::inverse`].
    fn forward(&mut self, coefficients: &[Value], off: usize) -> Vec<Value> {
        let n = coefficients.len();
        match n {
            1 => coefficients.to_vec(),
            2 => {
                let (a, b) = self.forward2(coefficients[0], coefficients[1], self.twiddle(1, off));
                vec![a, b]
            }
            _ => {
                let q = n / 4;
                let mut work = coefficients.to_vec();
                let factors = self.twiddles4(q, off);
                for i in 0..q {
                    let at = [i, q + i, 2 * q + i, 3 * q + i];
                    let new = self.forward4(at.map(|j| work[j]), factors);
                    for (j, v) in at.into_iter().zip(new) {
                        work[j] = v;
                    }
                }
                (0..4)
                    .flat_map(|t| self.forward(&work[t * q..(t + 1) * q], off + t * q))
                    .collect()
            }
        }
    }

    /// Solves for a polynomial of degree < n known partly by value and partly
    /// by coefficient: `known[..p]` are its values at points `off..off + p`,
    /// and `known[p..]` are its coefficients `p..n`. Returns all n
    /// coefficients and the values at the remaining points
    /// `off + p..off + n`.
    fn interpolate(&mut self, known: &[Value], off: usize, p: usize) -> (Vec<Value>, Vec<Value>) {
        let n = known.len();
        if p == n {
            return (self.inverse(known, off), Vec::new());
        }
        if p == 0 {
            return (known.to_vec(), self.forward(known, off));
        }
        // f = lo + ŝ·hi restricts to `lower = lo + w·hi` on the lower half of
        // the points and `upper = lower + hi` on the upper half.
        let h = n / 2;
        let w = self.twiddle(h, off);
        let (known_lo, known_hi) = known.split_at(h);
        if p >= h {
            // Every lower value is known, so `lower` is too. That turns each
            // known coefficient of `hi` into one of `upper`.
            let lower = self.inverse(known_lo, off);
            let values = p - h;
            let mut half = known_hi.to_vec();
            for i in values..h {
                half[i] = self.add(lower[i], known_hi[i]);
            }
            let (upper, rest) = self.interpolate(&half, off + h, values);
            let mut lo = Vec::with_capacity(n);
            let mut hi = Vec::with_capacity(h);
            for i in 0..h {
                let (a, b) = if i < values {
                    self.inverse2(lower[i], upper[i], w)
                } else {
                    (self.mul_add(lower[i], w, known_hi[i]), known_hi[i])
                };
                lo.push(a);
                hi.push(b);
            }
            lo.extend(hi);
            (lo, rest)
        } else {
            // All of `hi` is known, which turns each known coefficient of
            // `lo` into one of `lower`.
            let mut half = known_lo.to_vec();
            for i in p..h {
                half[i] = self.mul_add(known_lo[i], w, known_hi[i]);
            }
            let (lower, mut rest) = self.interpolate(&half, off, p);
            let upper: Vec<Value> = (0..h).map(|i| self.add(lower[i], known_hi[i])).collect();
            rest.extend(self.forward(&upper, off + h));
            let mut out = known.to_vec();
            for i in 0..p {
                out[i] = self.mul_add(lower[i], w, known_hi[i]);
            }
            (out, rest)
        }
    }

    /// Compiles the recorded operations into a program producing `outputs`.
    fn finish(mut self, outputs: &[Value]) -> Program {
        // Each output needs its own computed row, so copy one that is an
        // input or repeats an earlier output.
        let mut outputs = outputs.to_vec();
        for i in 0..outputs.len() {
            let v = outputs[i];
            assert_ne!(v, ZERO, "an output cannot be identically zero");
            if v <= self.inputs as Value || outputs[..i].contains(&v) {
                outputs[i] = self.push(Kind::Mul, [1, 0, 0], [v, ZERO, ZERO, ZERO])[0];
            }
        }

        // Keep operations some output depends on, noting each value's last use.
        let mut live = vec![false; self.next as usize];
        for &v in &outputs {
            live[v as usize] = true;
        }
        let mut last_use = vec![0; self.next as usize];
        let mut keep = vec![false; self.ops.len()];
        for (i, (kind, _, src, dst)) in self.ops.iter().enumerate().rev() {
            let (reads, writes) = kind.arity();
            if dst[..writes].iter().any(|&v| live[v as usize]) {
                keep[i] = true;
                for &v in &src[..reads] {
                    last_use[v as usize] = last_use[v as usize].max(i);
                    live[v as usize] = true;
                }
            }
        }

        // Assign rows in program order. An operation may write over a row it
        // reads: executors load every operand of a position before storing.
        const UNASSIGNED: u16 = u16::MAX;
        let first_scratch = (self.inputs + outputs.len()) as u16;
        let mut rows = vec![UNASSIGNED; self.next as usize];
        for (row, v) in self
            .inputs()
            .into_iter()
            .chain(outputs.iter().copied())
            .enumerate()
        {
            rows[v as usize] = row as u16;
        }
        let mut free = Vec::new();
        let mut scratch = 0;
        let mut ops = Vec::new();
        for (i, (kind, factors, src, dst)) in self.ops.into_iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let (reads, writes) = kind.arity();
            let mut op = Op {
                kind,
                factors,
                src: [0; 4],
                dst: [0; 4],
            };
            for (slot, &v) in op.src.iter_mut().zip(&src[..reads]) {
                *slot = rows[v as usize];
            }
            for (n, &v) in src[..reads].iter().enumerate() {
                let row = rows[v as usize];
                if last_use[v as usize] == i && row >= first_scratch && !src[..n].contains(&v) {
                    free.push(row);
                }
            }
            for (slot, &v) in op.dst.iter_mut().zip(&dst[..writes]) {
                if rows[v as usize] == UNASSIGNED {
                    rows[v as usize] = free.pop().unwrap_or_else(|| {
                        scratch += 1;
                        first_scratch + scratch - 1
                    });
                }
                *slot = rows[v as usize];
            }
            // A result nothing reads still needs somewhere to go; its row is
            // free again right after.
            for (&row, &v) in op.dst.iter().zip(&dst[..writes]) {
                if !live[v as usize] {
                    free.push(row);
                }
            }
            ops.push(op);
        }
        Program::new(ops, self.inputs, outputs.len(), usize::from(scratch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix;

    /// Runs a program on whole rows with table arithmetic.
    fn interpret(program: &Program, inputs: &[Vec<u8>]) -> Vec<Vec<u8>> {
        let len = inputs[0].len();
        let mut rows = inputs.to_vec();
        rows.resize(
            inputs.len() + program.outputs + program.scratch,
            vec![0; len],
        );
        for op in &program.ops {
            let (reads, writes) = op.kind.arity();
            let [u, v, w] = op.factors.map(|f| &gf::MUL[usize::from(f)]);
            for x in 0..len {
                let mut s = [0u8; 4];
                for (s, &r) in s.iter_mut().zip(&op.src[..reads]) {
                    *s = rows[usize::from(r)][x];
                }
                let [mut a, mut b, mut c, mut d] = s;
                match op.kind {
                    Kind::Inverse4 => {
                        b ^= a;
                        a ^= u[usize::from(b)];
                        d ^= c;
                        c ^= v[usize::from(d)];
                        c ^= a;
                        a ^= w[usize::from(c)];
                        d ^= b;
                        b ^= w[usize::from(d)];
                    }
                    Kind::Forward4 => {
                        a ^= w[usize::from(c)];
                        c ^= a;
                        b ^= w[usize::from(d)];
                        d ^= b;
                        a ^= u[usize::from(b)];
                        b ^= a;
                        c ^= v[usize::from(d)];
                        d ^= c;
                    }
                    Kind::Inverse2 => {
                        b ^= a;
                        a ^= u[usize::from(b)];
                    }
                    Kind::Forward2 => {
                        a ^= u[usize::from(b)];
                        b ^= a;
                    }
                    Kind::MulAdd => a ^= u[usize::from(b)],
                    Kind::MulAdd3 => {
                        a ^= u[usize::from(b)] ^ v[usize::from(c)] ^ w[usize::from(d)];
                    }
                    Kind::Mul => a = u[usize::from(a)],
                    Kind::Add => a ^= b,
                }
                for (&r, v) in op.dst[..writes].iter().zip([a, b, c, d]) {
                    rows[usize::from(r)][x] = v;
                }
            }
        }
        rows[inputs.len()..inputs.len() + program.outputs].to_vec()
    }

    /// The coefficient block a program computes. Position x of the input rows
    /// holds unit vector x, so output row o reads out coefficient row o.
    fn coefficients(program: &Program) -> Vec<u8> {
        let k = program.inputs;
        let units: Vec<Vec<u8>> = (0..k)
            .map(|i| (0..k).map(|x| u8::from(x == i)).collect())
            .collect();
        interpret(program, &units).concat()
    }

    fn check_encode(k: usize, m: usize) -> usize {
        let program = Program::encode(k, m);
        let matrix = matrix::systematic(k, k + m);
        assert!(
            coefficients(&program) == matrix.row_block(k, k + m),
            "{k}+{m}"
        );
        program.scratch
    }

    #[test]
    fn encode_matches_matrix_small() {
        let max = if cfg!(miri) { 5 } else { 9 };
        for k in 1..=max {
            for m in 1..=max {
                check_encode(k, m);
            }
        }
    }

    /// Every valid shape. Programs are linear, so equal coefficient blocks
    /// mean equal parity for all data.
    #[test]
    #[cfg_attr(miri, ignore)] // 32,640 shapes; too slow under Miri
    fn encode_matches_matrix_every_shape() {
        let next = std::sync::atomic::AtomicUsize::new(1);
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k > 255 {
                            break;
                        }
                        for m in 1..=256 - k {
                            check_encode(k, m);
                        }
                    }
                });
            }
        });
    }

    fn check_decode(total: usize, chosen: &[usize], missing: &[usize]) {
        let program = Program::decode(total, chosen, missing);
        assert!(
            coefficients(&program) == matrix::interpolation_rows(chosen, missing),
            "total={total} chosen={chosen:?} missing={missing:?}"
        );
    }

    /// Every way to lose `total − k` shards.
    #[test]
    fn decode_matches_matrix_every_pattern_small() {
        let max = if cfg!(miri) { 5 } else { 10 };
        for total in 2..=max {
            for present in 1u32..(1 << total) - 1 {
                let (chosen, missing): (Vec<usize>, Vec<usize>) =
                    (0..total).partition(|i| present >> i & 1 == 1);
                check_decode(total, &chosen, &missing);
            }
        }
    }

    /// Random patterns on wide codes, including shards that are present but
    /// unused and missing shards nobody asked for.
    #[test]
    #[cfg_attr(miri, ignore)] // slow under Miri
    fn decode_matches_matrix_wide() {
        use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
        let mut rng = StdRng::seed_from_u64(0xDEC0DE);
        for (k, total) in [
            (16, 32),
            (20, 32),
            (50, 70),
            (64, 128),
            (100, 150),
            (128, 256),
            (200, 256),
            (255, 256),
            (1, 256),
        ] {
            for _ in 0..40 {
                let mut order: Vec<usize> = (0..total).collect();
                order.shuffle(&mut rng);
                let (chosen, rest) = order.split_at_mut(k);
                chosen.sort_unstable();
                let missing = &mut rest[..(total - k).div_ceil(2)];
                missing.sort_unstable();
                check_decode(total, chosen, missing);
                rest.sort_unstable();
                check_decode(total, chosen, rest);
            }
        }
    }
}
