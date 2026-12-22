//! Executes [`fft::Program`](crate::fft::Program)s at every SIMD level.
//!
//! One generic loop nest, [`run_strip`], implements each row operation over
//! the [`Vector`] trait; a level supplies only its load, store, XOR and
//! constant multiply. Each level's entry point carries the level's
//! `#[target_feature]`, and everything below it is `#[inline(always)]`, so
//! the intrinsics compile to single instructions there.
//!
//! Rows are processed in strips short enough that the scratch rows stay in L2
//! and fit in a fixed stack buffer, so execution never allocates.
//!
//! # Safety
//! The executor trusts the invariants `Program` checks at construction (row
//! indices in range, inputs never written, no row read before it is written)
//! and the row lengths that [`KernelKind::run_program`] asserts. Rows do not
//! overlap: outputs are distinct `&mut` slices and scratch is private.
#![allow(unsafe_code)]

use core::mem::MaybeUninit;

use super::{KernelKind, RowVec};
use crate::fft::{Kind, MAX_SCRATCH_ROWS, Op, Program};
use crate::gf;

/// Every span handed to a level is a multiple of this many bytes, which every
/// vector width divides.
const BLOCK: usize = 64;

/// Stack bytes holding a strip's scratch rows.
const SCRATCH_BYTES: usize = 128 << 10;

/// Longest strip. Longer ones push the rows of wide programs out of L2.
const MAX_STRIP: usize = 1024;

/// Most rows a program can address: 256 shards plus scratch.
const MAX_PROGRAM_ROWS: usize = 256 + MAX_SCRATCH_ROWS;

#[repr(C, align(64))]
struct Scratch([MaybeUninit<u8>; SCRATCH_BYTES]);

/// One SIMD level's row arithmetic on `WIDTH`-byte vectors.
///
/// # Safety
/// Methods may use the level's CPU features, so call them only where those
/// are present. `load` and `store` need `WIDTH` valid bytes at `p`, with no
/// alignment requirement.
trait Vector: Copy {
    const WIDTH: usize;
    /// A constant prepared for [`mul`](Self::mul).
    type Factor: Copy;
    unsafe fn factor(c: u8) -> Self::Factor;
    unsafe fn load(p: *const u8) -> Self;
    unsafe fn store(self, p: *mut u8);
    unsafe fn xor(self, other: Self) -> Self;
    unsafe fn mul(self, f: Self::Factor) -> Self;
}

/// Runs `ops` over `len` bytes of the rows at `rows`.
///
/// # Safety
/// `V`'s CPU features are present; `len` is a multiple of [`BLOCK`]; the ops
/// come from one `Program` and every row they name has `len` valid bytes at
/// its pointer in `rows`.
#[inline(always)]
unsafe fn run_strip<V: Vector>(ops: &[Op], rows: *const *mut u8, len: usize) {
    // SAFETY: see the function contract.
    unsafe {
        for op in ops {
            let [s0, s1, s2, s3] = op.src.map(|r| (*rows.add(usize::from(r))).cast_const());
            let [d0, d1, d2, d3] = op.dst.map(|r| *rows.add(usize::from(r)));
            let [fu, fv, fw] = op.factors;
            let mut x = 0;
            match op.kind {
                Kind::Inverse4 => {
                    let (u, v, w) = (V::factor(fu), V::factor(fv), V::factor(fw));
                    while x < len {
                        let a = V::load(s0.add(x));
                        let b = V::load(s1.add(x)).xor(a);
                        let c = V::load(s2.add(x));
                        let d = V::load(s3.add(x)).xor(c);
                        let a = a.xor(b.mul(u));
                        let c = c.xor(d.mul(v)).xor(a);
                        let d = d.xor(b);
                        a.xor(c.mul(w)).store(d0.add(x));
                        b.xor(d.mul(w)).store(d1.add(x));
                        c.store(d2.add(x));
                        d.store(d3.add(x));
                        x += V::WIDTH;
                    }
                }
                Kind::Forward4 => {
                    let (u, v, w) = (V::factor(fu), V::factor(fv), V::factor(fw));
                    while x < len {
                        let c = V::load(s2.add(x));
                        let d = V::load(s3.add(x));
                        let a = V::load(s0.add(x)).xor(c.mul(w));
                        let b = V::load(s1.add(x)).xor(d.mul(w));
                        let c = c.xor(a);
                        let d = d.xor(b);
                        let a = a.xor(b.mul(u));
                        let c = c.xor(d.mul(v));
                        a.store(d0.add(x));
                        b.xor(a).store(d1.add(x));
                        c.store(d2.add(x));
                        d.xor(c).store(d3.add(x));
                        x += V::WIDTH;
                    }
                }
                Kind::Inverse2 => {
                    let u = V::factor(fu);
                    while x < len {
                        let a = V::load(s0.add(x));
                        let b = V::load(s1.add(x)).xor(a);
                        a.xor(b.mul(u)).store(d0.add(x));
                        b.store(d1.add(x));
                        x += V::WIDTH;
                    }
                }
                Kind::Forward2 => {
                    let u = V::factor(fu);
                    while x < len {
                        let b = V::load(s1.add(x));
                        let a = V::load(s0.add(x)).xor(b.mul(u));
                        a.store(d0.add(x));
                        b.xor(a).store(d1.add(x));
                        x += V::WIDTH;
                    }
                }
                Kind::MulAdd => {
                    let u = V::factor(fu);
                    while x < len {
                        let b = V::load(s1.add(x));
                        V::load(s0.add(x)).xor(b.mul(u)).store(d0.add(x));
                        x += V::WIDTH;
                    }
                }
                Kind::MulAdd3 => {
                    let (u, v, w) = (V::factor(fu), V::factor(fv), V::factor(fw));
                    while x < len {
                        let a = V::load(s0.add(x)).xor(V::load(s1.add(x)).mul(u));
                        let b = V::load(s2.add(x)).mul(v);
                        let c = V::load(s3.add(x)).mul(w);
                        a.xor(b.xor(c)).store(d0.add(x));
                        x += V::WIDTH;
                    }
                }
                Kind::Mul => {
                    let u = V::factor(fu);
                    while x < len {
                        V::load(s0.add(x)).mul(u).store(d0.add(x));
                        x += V::WIDTH;
                    }
                }
                Kind::Add => {
                    while x < len {
                        let b = V::load(s1.add(x));
                        V::load(s0.add(x)).xor(b).store(d0.add(x));
                        x += V::WIDTH;
                    }
                }
            }
        }
    }
}

impl KernelKind {
    /// How many GF products the matrix kernel computes in the time this level
    /// takes to run `program`, per byte position. Fitted, together with
    /// `Kind::cost`, to timings of both algorithms on some 400 shapes per
    /// level on the reference box. AVX-512 and NEON borrow the factor of the
    /// level that multiplies the same way.
    pub(crate) fn fft_products(self, program: &Program) -> usize {
        self.cost_in_products(program.cost())
    }

    fn cost_in_products(self, cost: usize) -> usize {
        let tenths = match self {
            KernelKind::Scalar => 10,
            KernelKind::Avx2 => 15,
            KernelKind::Ssse3 | KernelKind::Neon => 17,
            KernelKind::Avx2Gfni | KernelKind::Avx512Gfni => 28,
        };
        cost * tenths / 10
    }

    /// Fewest data shards for which `Auto` considers the FFT. Below it the
    /// matrix kernel holds every input in registers, which the products model
    /// does not capture. `None` keeps the level on the matrix: neither
    /// AVX-512 nor NEON has been timed on real hardware.
    fn fft_min_data(self) -> Option<usize> {
        match self {
            KernelKind::Scalar => Some(1),
            KernelKind::Ssse3 | KernelKind::Avx2 => Some(4),
            KernelKind::Avx2Gfni => Some(16),
            KernelKind::Avx512Gfni | KernelKind::Neon => None,
        }
    }

    /// The encode FFT for `k + m` where it beats the matrix at this level.
    pub(crate) fn encode_fft(self, k: usize, m: usize) -> Option<Program> {
        if k < self.fft_min_data()? {
            return None;
        }
        let program = Program::encode(k, m);
        (self.fft_products(&program) <= k * m).then_some(program)
    }

    /// The FFT rebuilding `missing` from `chosen` (see [`Program::decode`])
    /// where it beats the matrix at this level. It costs about the same
    /// however few shards are missing, so it wins when many are.
    pub(crate) fn decode_fft(
        self,
        total: usize,
        chosen: &[usize],
        missing: &[usize],
    ) -> Option<Program> {
        let (k, products) = (chosen.len(), chosen.len() * missing.len());
        // Compiling takes longer than a small matrix decode, so stop early when
        // the matrix would beat even the cheapest FFT decodes, which cost about
        // 5/8·n·log2 n.
        let n = total.next_power_of_two();
        let least = n * n.ilog2() as usize * 5 / 8;
        if k < self.fft_min_data()? || products < self.cost_in_products(least) {
            return None;
        }
        let program = Program::decode(total, chosen, missing);
        (self.fft_products(&program) <= products).then_some(program)
    }

    /// Computes `outputs` from `inputs` by running `program` at this level.
    ///
    /// Panics unless the row counts match the program and every row has the
    /// same length.
    pub(crate) fn run_program(
        self,
        program: &Program,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
    ) {
        assert!(inputs.len() == program.inputs() && outputs.len() == program.outputs());
        let len = inputs[0].len();
        assert!(
            inputs.iter().all(|r| r.len() == len) && outputs.iter().all(|r| r.len() == len),
            "all input and output rows must share one length"
        );
        if len < BLOCK {
            self.run_program_short(program, outputs, inputs);
            return;
        }
        let strip = match program.scratch() {
            0 => MAX_STRIP,
            rows => (SCRATCH_BYTES / rows).min(MAX_STRIP) & !(BLOCK - 1),
        };
        let mut scratch = MaybeUninit::<Scratch>::uninit();
        let base = scratch.as_mut_ptr().cast::<u8>();
        let shards = inputs.len() + outputs.len();
        let mut rows = [core::ptr::null_mut::<u8>(); MAX_PROGRAM_ROWS];
        for (r, row) in rows[shards..shards + program.scratch()]
            .iter_mut()
            .enumerate()
        {
            *row = base.wrapping_add(r * strip);
        }
        // Whole blocks strip by strip, then one block ending at the last byte
        // to cover an odd tail. Outputs depend only on inputs, so the bytes
        // that block computes twice come out the same.
        let whole = len & !(BLOCK - 1);
        let mut from = 0;
        while from < len {
            let n = strip.min(whole - from);
            let (start, n) = if n == 0 {
                (len - BLOCK, BLOCK)
            } else {
                (from, n)
            };
            for (row, r) in rows.iter_mut().zip(inputs) {
                *row = r[start..start + n].as_ptr().cast_mut();
            }
            for (row, r) in rows[inputs.len()..].iter_mut().zip(outputs.iter_mut()) {
                *row = r[start..start + n].as_mut_ptr();
            }
            // SAFETY: `self` came from a codec, so its CPU features are
            // present. `n` is a multiple of BLOCK. Shard pointers cover `n`
            // bytes by the slicing above, and each scratch row has
            // `strip >= n` bytes inside `scratch`. Input rows are only read
            // and scratch is written before it is read (`Program`).
            unsafe { self.run_strip(program.ops(), rows.as_ptr(), n) };
            from = start + n;
        }
    }

    /// [`run_program`](Self::run_program) for rows shorter than a block: runs
    /// on zero-padded copies.
    #[inline(never)] // keeps the copies off the normal path's frame
    fn run_program_short(self, program: &Program, outputs: &mut [&mut [u8]], inputs: &[&[u8]]) {
        let len = inputs[0].len();
        let mut blocks = [[0u8; BLOCK]; 256];
        let (block_in, block_out) = blocks.split_at_mut(inputs.len());
        let mut padded_in: RowVec<&[u8]> = RowVec::new();
        for (block, row) in block_in.iter_mut().zip(inputs) {
            block[..len].copy_from_slice(row);
            padded_in.push(block);
        }
        let mut padded_out: RowVec<&mut [u8]> = RowVec::new();
        for block in block_out.iter_mut().take(outputs.len()) {
            padded_out.push(block);
        }
        self.run_program(program, padded_out.as_mut_slice(), padded_in.as_slice());
        for (row, block) in outputs.iter_mut().zip(padded_out.as_slice()) {
            row.copy_from_slice(&block[..len]);
        }
    }

    /// Dispatches [`run_strip`] to this level.
    ///
    /// # Safety
    /// As [`run_strip`], with this level's CPU features present.
    unsafe fn run_strip(self, ops: &[Op], rows: *const *mut u8, len: usize) {
        // SAFETY: forwarded caller contract.
        unsafe {
            match self {
                KernelKind::Scalar => run_strip::<Scalar>(ops, rows, len),
                #[cfg(target_arch = "x86_64")]
                KernelKind::Ssse3 => x86::ssse3(ops, rows, len),
                #[cfg(target_arch = "x86_64")]
                KernelKind::Avx2 => x86::avx2(ops, rows, len),
                #[cfg(target_arch = "x86_64")]
                KernelKind::Avx2Gfni => x86::avx2_gfni(ops, rows, len),
                #[cfg(target_arch = "x86_64")]
                KernelKind::Avx512Gfni => x86::avx512_gfni(ops, rows, len),
                #[cfg(target_arch = "aarch64")]
                KernelKind::Neon => aarch64::neon(ops, rows, len),
                _ => unreachable!("kernel level not supported on this target"),
            }
        }
    }
}

/// One byte at a time through the product table.
#[derive(Clone, Copy)]
struct Scalar(u8);

impl Vector for Scalar {
    const WIDTH: usize = 1;
    type Factor = &'static [u8; 256];

    #[inline(always)]
    unsafe fn factor(c: u8) -> Self::Factor {
        &gf::MUL[usize::from(c)]
    }

    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        // SAFETY: trait contract.
        Scalar(unsafe { *p })
    }

    #[inline(always)]
    unsafe fn store(self, p: *mut u8) {
        // SAFETY: trait contract.
        unsafe { *p = self.0 }
    }

    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        Scalar(self.0 ^ other.0)
    }

    #[inline(always)]
    unsafe fn mul(self, f: Self::Factor) -> Self {
        Scalar(f[usize::from(self.0)])
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    use super::{Op, Vector, run_strip};
    use crate::gf::{GFNI_AFFINE, MUL_HI, MUL_LO};

    /// # Safety
    /// As [`run_strip`], with SSSE3 present.
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn ssse3(ops: &[Op], rows: *const *mut u8, len: usize) {
        // SAFETY: forwarded caller contract.
        unsafe { run_strip::<Ssse3>(ops, rows, len) }
    }

    /// # Safety
    /// As [`run_strip`], with AVX2 present.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(ops: &[Op], rows: *const *mut u8, len: usize) {
        // SAFETY: forwarded caller contract.
        unsafe { run_strip::<Avx2>(ops, rows, len) }
    }

    /// # Safety
    /// As [`run_strip`], with AVX2 and GFNI present.
    #[target_feature(enable = "avx2,gfni")]
    pub(super) unsafe fn avx2_gfni(ops: &[Op], rows: *const *mut u8, len: usize) {
        // SAFETY: forwarded caller contract.
        unsafe { run_strip::<Avx2Gfni>(ops, rows, len) }
    }

    /// # Safety
    /// As [`run_strip`], with AVX-512F, AVX-512BW and GFNI present.
    #[target_feature(enable = "avx512f,avx512bw,gfni")]
    pub(super) unsafe fn avx512_gfni(ops: &[Op], rows: *const *mut u8, len: usize) {
        // SAFETY: forwarded caller contract.
        unsafe { run_strip::<Avx512Gfni>(ops, rows, len) }
    }

    #[derive(Clone, Copy)]
    struct Ssse3(__m128i);

    impl Vector for Ssse3 {
        const WIDTH: usize = 16;
        /// Products of the low and high nibble.
        type Factor = (__m128i, __m128i);

        #[inline(always)]
        unsafe fn factor(c: u8) -> Self::Factor {
            let c = usize::from(c);
            // SAFETY: trait contract; both tables are 16 bytes.
            unsafe {
                (
                    _mm_loadu_si128(MUL_LO[c].as_ptr().cast()),
                    _mm_loadu_si128(MUL_HI[c].as_ptr().cast()),
                )
            }
        }

        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: trait contract.
            Ssse3(unsafe { _mm_loadu_si128(p.cast()) })
        }

        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            // SAFETY: trait contract.
            unsafe { _mm_storeu_si128(p.cast(), self.0) }
        }

        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            // SAFETY: trait contract.
            Ssse3(unsafe { _mm_xor_si128(self.0, other.0) })
        }

        #[inline(always)]
        unsafe fn mul(self, (lo, hi): Self::Factor) -> Self {
            // SAFETY: trait contract.
            unsafe {
                let nibble = _mm_set1_epi8(0x0F);
                let l = _mm_and_si128(self.0, nibble);
                let h = _mm_and_si128(_mm_srli_epi64::<4>(self.0), nibble);
                Ssse3(_mm_xor_si128(
                    _mm_shuffle_epi8(lo, l),
                    _mm_shuffle_epi8(hi, h),
                ))
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Avx2(__m256i);

    impl Vector for Avx2 {
        const WIDTH: usize = 32;
        /// Products of the low and high nibble, one copy per 128-bit lane.
        type Factor = (__m256i, __m256i);

        #[inline(always)]
        unsafe fn factor(c: u8) -> Self::Factor {
            let c = usize::from(c);
            // SAFETY: trait contract; both tables are 16 bytes.
            unsafe {
                (
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(MUL_LO[c].as_ptr().cast())),
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(MUL_HI[c].as_ptr().cast())),
                )
            }
        }

        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: trait contract.
            Avx2(unsafe { _mm256_loadu_si256(p.cast()) })
        }

        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            // SAFETY: trait contract.
            unsafe { _mm256_storeu_si256(p.cast(), self.0) }
        }

        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            // SAFETY: trait contract.
            Avx2(unsafe { _mm256_xor_si256(self.0, other.0) })
        }

        #[inline(always)]
        unsafe fn mul(self, (lo, hi): Self::Factor) -> Self {
            // SAFETY: trait contract.
            unsafe {
                let nibble = _mm256_set1_epi8(0x0F);
                let l = _mm256_and_si256(self.0, nibble);
                let h = _mm256_and_si256(_mm256_srli_epi64::<4>(self.0), nibble);
                Avx2(_mm256_xor_si256(
                    _mm256_shuffle_epi8(lo, l),
                    _mm256_shuffle_epi8(hi, h),
                ))
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Avx2Gfni(__m256i);

    impl Vector for Avx2Gfni {
        const WIDTH: usize = 32;
        /// The affine matrix, repeated in every quadword.
        type Factor = __m256i;

        #[inline(always)]
        unsafe fn factor(c: u8) -> Self::Factor {
            // SAFETY: trait contract.
            unsafe { _mm256_set1_epi64x(GFNI_AFFINE[usize::from(c)] as i64) }
        }

        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: trait contract.
            Avx2Gfni(unsafe { _mm256_loadu_si256(p.cast()) })
        }

        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            // SAFETY: trait contract.
            unsafe { _mm256_storeu_si256(p.cast(), self.0) }
        }

        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            // SAFETY: trait contract.
            Avx2Gfni(unsafe { _mm256_xor_si256(self.0, other.0) })
        }

        #[inline(always)]
        unsafe fn mul(self, f: Self::Factor) -> Self {
            // SAFETY: trait contract.
            Avx2Gfni(unsafe { _mm256_gf2p8affine_epi64_epi8::<0>(self.0, f) })
        }
    }

    #[derive(Clone, Copy)]
    struct Avx512Gfni(__m512i);

    impl Vector for Avx512Gfni {
        const WIDTH: usize = 64;
        /// The affine matrix, repeated in every quadword.
        type Factor = __m512i;

        #[inline(always)]
        unsafe fn factor(c: u8) -> Self::Factor {
            // SAFETY: trait contract.
            unsafe { _mm512_set1_epi64(GFNI_AFFINE[usize::from(c)] as i64) }
        }

        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: trait contract.
            Avx512Gfni(unsafe { _mm512_loadu_si512(p.cast()) })
        }

        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            // SAFETY: trait contract.
            unsafe { _mm512_storeu_si512(p.cast(), self.0) }
        }

        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            // SAFETY: trait contract.
            Avx512Gfni(unsafe { _mm512_xor_si512(self.0, other.0) })
        }

        #[inline(always)]
        unsafe fn mul(self, f: Self::Factor) -> Self {
            // SAFETY: trait contract.
            Avx512Gfni(unsafe { _mm512_gf2p8affine_epi64_epi8::<0>(self.0, f) })
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use core::arch::aarch64::*;

    use super::{Op, Vector, run_strip};
    use crate::gf::{MUL_HI, MUL_LO};

    /// # Safety
    /// As [`run_strip`], with NEON present.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon(ops: &[Op], rows: *const *mut u8, len: usize) {
        // SAFETY: forwarded caller contract.
        unsafe { run_strip::<Neon>(ops, rows, len) }
    }

    #[derive(Clone, Copy)]
    struct Neon(uint8x16_t);

    impl Vector for Neon {
        const WIDTH: usize = 16;
        /// Products of the low and high nibble.
        type Factor = (uint8x16_t, uint8x16_t);

        #[inline(always)]
        unsafe fn factor(c: u8) -> Self::Factor {
            let c = usize::from(c);
            // SAFETY: trait contract; both tables are 16 bytes.
            unsafe { (vld1q_u8(MUL_LO[c].as_ptr()), vld1q_u8(MUL_HI[c].as_ptr())) }
        }

        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            // SAFETY: trait contract.
            Neon(unsafe { vld1q_u8(p) })
        }

        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            // SAFETY: trait contract.
            unsafe { vst1q_u8(p, self.0) }
        }

        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            // SAFETY: trait contract.
            Neon(unsafe { veorq_u8(self.0, other.0) })
        }

        #[inline(always)]
        unsafe fn mul(self, (lo, hi): Self::Factor) -> Self {
            // SAFETY: trait contract.
            unsafe {
                let l = vandq_u8(self.0, vdupq_n_u8(0x0F));
                let h = vshrq_n_u8::<4>(self.0);
                Neon(veorq_u8(vqtbl1q_u8(lo, l), vqtbl1q_u8(hi, h)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore)] // safe arithmetic only; slow under Miri
    fn auto_picks_the_fft_for_wide_codes() {
        let fft = |kind: KernelKind, k, m| kind.encode_fft(k, m).is_some();
        for (k, m) in [(64, 64), (100, 50), (128, 128), (200, 56)] {
            assert!(fft(KernelKind::Scalar, k, m), "{k}+{m}");
            assert!(fft(KernelKind::Ssse3, k, m), "{k}+{m}");
            assert!(fft(KernelKind::Avx2, k, m), "{k}+{m}");
            assert!(fft(KernelKind::Avx2Gfni, k, m), "{k}+{m}");
            assert!(!fft(KernelKind::Avx512Gfni, k, m), "{k}+{m}");
            assert!(!fft(KernelKind::Neon, k, m), "{k}+{m}");
        }
        for (k, m) in [(2, 1), (4, 2), (10, 4), (17, 3), (10, 30), (200, 4)] {
            assert!(!fft(KernelKind::Avx2Gfni, k, m), "{k}+{m}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // safe arithmetic only; slow under Miri
    fn auto_decodes_heavy_loss_with_the_fft() {
        // Lose the first `lost` shards of a k + m code.
        let fft = |kind: KernelKind, k: usize, m: usize, lost: usize| {
            let chosen: Vec<usize> = (lost..lost + k).collect();
            let missing: Vec<usize> = (0..lost).collect();
            kind.decode_fft(k + m, &chosen, &missing).is_some()
        };
        for (k, m) in [(128, 128), (200, 56)] {
            assert!(fft(KernelKind::Avx2Gfni, k, m, m), "{k}+{m}");
            assert!(fft(KernelKind::Avx2, k, m, m), "{k}+{m}");
            assert!(!fft(KernelKind::Avx2Gfni, k, m, 2), "{k}+{m}");
            assert!(!fft(KernelKind::Avx512Gfni, k, m, m), "{k}+{m}");
            assert!(!fft(KernelKind::Neon, k, m, m), "{k}+{m}");
        }
        for (k, m) in [(4, 2), (10, 4), (17, 3), (50, 20)] {
            assert!(!fft(KernelKind::Avx2Gfni, k, m, m), "{k}+{m}");
        }
    }
}
