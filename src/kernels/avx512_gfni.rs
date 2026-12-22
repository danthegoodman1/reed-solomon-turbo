//! AVX-512 + GFNI kernel: the GF(2^8) row operation on 64-byte vectors via
//! 512-bit `vgf2p8affineqb`, with AVX-512BW k-masked loads/stores covering
//! the tail — so arbitrary lengths never need a scalar loop.
//!
//! Work layout: an output-major path with register-resident accumulator
//! tiles of up to [`MAX_TILE`] rows, an input-major path (`m > MAX_TILE`,
//! `k <= IN_MAJOR_MAX_K`) with register-resident inputs, and a fully hoisted
//! `m <= 2` × `k <= 4` marquee shape. Main loops cover 128 bytes per
//! iteration (2× unroll) where the register budget allows, then one 64-byte
//! block; the final `len % 64` bytes run as one k-masked block per row.
//!
//! This level deliberately keeps a simpler layout than the AVX2+GFNI
//! kernel: that kernel's extra specializations (input-unrolled K-const
//! tiles, non-temporal stores) were adopted from measurements on the Arrow
//! Lake reference box, and this machine has no AVX-512 to measure on —
//! correctness here is certified bit-exactly by the Intel SDE suite runs
//! (`scripts/sde-test.sh`), while perf tuning waits for real hardware
//! (CI/cloud validation per PLAN.md; expected fine: wider vectors, same
//! instruction family klauspost uses there). If a non-temporal-store path
//! is added here, it must base its size threshold on the whole-operation
//! working-set hint (`KernelKind::mul_add_rows_span`), not this call's
//! length — under byte-range threading each call is only one chunk (see
//! the measured rationale in `avx2_gfni.rs`).
//!
//! # Safety
//! All `unsafe` lives in `#[target_feature]` functions over raw pointers.
//! Shared contract, established by the safe shape assertions in
//! [`mul_add_rows`] before any pointer is formed: every input and output row
//! holds at least `len` bytes; outputs never alias inputs or each other
//! (guaranteed by `&mut` exclusivity at the public API); the `avx512f`,
//! `avx512bw`, and `gfni` CPU features are present (verified at codec
//! construction). Masked loads/stores only touch the selected bytes, so the
//! tail block never reads or writes past a slice.
#![allow(unsafe_code)]

use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::{MAX_ROWS, align_frame};
use crate::gf::GFNI_AFFINE;

/// Vector width in bytes.
const VW: usize = 64;
/// Widest output-major tile (accumulators held in registers).
const MAX_TILE: usize = 10;
/// Input-major: most inputs held in registers at once.
const IN_MAJOR_MAX_K: usize = 12;
/// Input-major: output rows per precomputed-operand chunk.
const IN_MAJOR_CHUNK: usize = 32;

/// Row operation at the AVX-512+GFNI level; shape contract identical to
/// [`super::scalar::mul_add_rows`] (shapes are asserted, so violations
/// panic — they cannot reach the raw-pointer loops).
///
/// # Safety
/// Caller must guarantee the `avx512f`, `avx512bw`, and `gfni` CPU features
/// are present (`KernelKind` construction paths verify this).
pub(crate) unsafe fn mul_add_rows(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
) {
    if outputs.is_empty() {
        assert!(coeffs.is_empty(), "coefficients without outputs");
        return;
    }
    let len = super::assert_shapes(outputs, inputs, coeffs);
    if inputs.is_empty() || len == 0 {
        super::scalar::mul_add_rows(outputs, inputs, coeffs, accumulate);
        return;
    }
    let rem = len % VW;
    let main = len - rem;
    // SAFETY: shapes asserted above; features guaranteed by our caller.
    unsafe {
        if main > 0 {
            vector_pass(outputs, inputs, coeffs, accumulate, main);
        }
        if rem > 0 {
            masked_tail(outputs, inputs, coeffs, accumulate, main, rem);
        }
    }
}

/// One k-masked 64-byte block per output row covering positions
/// `[off, off + rem)`, `rem < 64`.
///
/// # Safety
/// avx512f+avx512bw+gfni present; shapes validated by [`mul_add_rows`];
/// `off + rem <=` row length.
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn masked_tail(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    off: usize,
    rem: usize,
) {
    // SAFETY: masked ops touch only the `rem` selected in-bounds bytes.
    unsafe {
        let mask: __mmask64 = (1u64 << rem) - 1;
        let k = inputs.len();
        for (o, out) in outputs.iter_mut().enumerate() {
            let op = out.as_mut_ptr().add(off);
            let mut acc = if accumulate {
                _mm512_maskz_loadu_epi8(mask, op.cast_const().cast())
            } else {
                _mm512_setzero_si512()
            };
            for (i, inp) in inputs.iter().enumerate() {
                let x = _mm512_maskz_loadu_epi8(mask, inp.as_ptr().add(off).cast());
                let mm = _mm512_set1_epi64(GFNI_AFFINE[coeffs[o * k + i] as usize] as i64);
                acc = _mm512_xor_si512(acc, _mm512_gf2p8affine_epi64_epi8::<0>(x, mm));
            }
            _mm512_mask_storeu_epi8(op.cast(), mask, acc);
        }
    }
}

/// Dispatches tile passes over positions `[0, len)`, `len` a multiple of
/// [`VW`].
///
/// # Safety
/// avx512f+avx512bw+gfni present; shapes validated by [`mul_add_rows`].
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn vector_pass(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    len: usize,
) {
    align_frame::<__m512i>();
    let k = inputs.len();
    let m = outputs.len();
    // Raw input pointer table; only entries `..k` (plus the few padding
    // slots a specialization writes itself) are ever initialized and read.
    let mut ins_store = MaybeUninit::<[*const u8; MAX_ROWS]>::uninit();
    let ins = ins_store.as_mut_ptr().cast::<*const u8>();
    // SAFETY: writes stay within the MAX_ROWS array (k <= MAX_ROWS).
    unsafe {
        for (i, inp) in inputs.iter().enumerate() {
            ins.add(i).write(inp.as_ptr());
        }
        if m > MAX_TILE && k <= IN_MAJOR_MAX_K {
            in_major(outputs, ins, k, coeffs, accumulate, len);
        } else {
            out_major(outputs, ins, k, coeffs, accumulate, len);
        }
    }
}

/// Generates an output-major tile kernel: `N` output rows with accumulators
/// in registers, dynamic input count, 128-byte main blocks (2× unroll) plus
/// at most one 64-byte block.
macro_rules! gfni512_tile_u2 {
    ($name:ident, $( $i:tt : $op:ident $ap:ident $va:ident $vb:ident ),+ ) => {
        /// # Safety
        /// avx512f+avx512bw+gfni present; `outs` points at as many valid
        /// distinct output pointers as this tile has rows, `ins` at `k`
        /// input pointers, `aff` at the row-major `rows × k` affine
        /// operands; every row has at least `len` bytes (`len` a multiple of
        /// [`VW`]) and inputs never alias outputs.
        #[target_feature(enable = "avx512f,avx512bw,gfni")]
        unsafe fn $name(
            outs: *const *mut u8,
            ins: *const *const u8,
            k: usize,
            aff: *const u64,
            len: usize,
            accumulate: bool,
        ) {
            // SAFETY: see the function contract.
            unsafe {
                $( let $op = *outs.add($i); let $ap = aff.add($i * k); )+
                let mut off = 0usize;
                while off + 2 * VW <= len {
                    $(
                        let mut $va;
                        let mut $vb;
                        if accumulate {
                            $va = _mm512_loadu_si512($op.add(off).cast());
                            $vb = _mm512_loadu_si512($op.add(off + VW).cast());
                        } else {
                            $va = _mm512_setzero_si512();
                            $vb = _mm512_setzero_si512();
                        }
                    )+
                    for i in 0..k {
                        let p = (*ins.add(i)).add(off);
                        let xa = _mm512_loadu_si512(p.cast());
                        let xb = _mm512_loadu_si512(p.add(VW).cast());
                        $(
                            let mm = _mm512_set1_epi64(*$ap.add(i) as i64);
                            $va = _mm512_xor_si512($va, _mm512_gf2p8affine_epi64_epi8::<0>(xa, mm));
                            $vb = _mm512_xor_si512($vb, _mm512_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        )+
                    }
                    $(
                        _mm512_storeu_si512($op.add(off).cast(), $va);
                        _mm512_storeu_si512($op.add(off + VW).cast(), $vb);
                    )+
                    off += 2 * VW;
                }
                if off < len {
                    $(
                        let mut $va = if accumulate {
                            _mm512_loadu_si512($op.add(off).cast())
                        } else {
                            _mm512_setzero_si512()
                        };
                    )+
                    for i in 0..k {
                        let x = _mm512_loadu_si512((*ins.add(i)).add(off).cast());
                        $(
                            let mm = _mm512_set1_epi64(*$ap.add(i) as i64);
                            $va = _mm512_xor_si512($va, _mm512_gf2p8affine_epi64_epi8::<0>(x, mm));
                        )+
                    }
                    $( _mm512_storeu_si512($op.add(off).cast(), $va); )+
                }
            }
        }
    };
}

/// As [`gfni512_tile_u2`] but without the 2× unroll (wide tiles).
macro_rules! gfni512_tile_u1 {
    ($name:ident, $( $i:tt : $op:ident $ap:ident $va:ident ),+ ) => {
        /// # Safety
        /// As the `gfni512_tile_u2` kernels.
        #[target_feature(enable = "avx512f,avx512bw,gfni")]
        unsafe fn $name(
            outs: *const *mut u8,
            ins: *const *const u8,
            k: usize,
            aff: *const u64,
            len: usize,
            accumulate: bool,
        ) {
            // SAFETY: see the function contract.
            unsafe {
                $( let $op = *outs.add($i); let $ap = aff.add($i * k); )+
                let mut off = 0usize;
                while off + VW <= len {
                    $(
                        let mut $va = if accumulate {
                            _mm512_loadu_si512($op.add(off).cast())
                        } else {
                            _mm512_setzero_si512()
                        };
                    )+
                    for i in 0..k {
                        let x = _mm512_loadu_si512((*ins.add(i)).add(off).cast());
                        $(
                            let mm = _mm512_set1_epi64(*$ap.add(i) as i64);
                            $va = _mm512_xor_si512($va, _mm512_gf2p8affine_epi64_epi8::<0>(x, mm));
                        )+
                    }
                    $( _mm512_storeu_si512($op.add(off).cast(), $va); )+
                    off += VW;
                }
            }
        }
    };
}

gfni512_tile_u2!(tile1, 0: o0 p0 a0 b0);
gfni512_tile_u2!(tile2, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1);
gfni512_tile_u2!(tile3, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1, 2: o2 p2 a2 b2);
gfni512_tile_u2!(tile4, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1, 2: o2 p2 a2 b2, 3: o3 p3 a3 b3);
gfni512_tile_u2!(tile5, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1, 2: o2 p2 a2 b2, 3: o3 p3 a3 b3,
    4: o4 p4 a4 b4);
gfni512_tile_u1!(tile6, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5);
gfni512_tile_u1!(tile7, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6);
gfni512_tile_u1!(tile8, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6, 7: o7 p7 a7);
gfni512_tile_u1!(tile9, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6, 7: o7 p7 a7, 8: o8 p8 a8);
gfni512_tile_u1!(tile10, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6, 7: o7 p7 a7, 8: o8 p8 a8, 9: o9 p9 a9);

/// Output-major pass: consecutive tiles of up to [`MAX_TILE`] output rows,
/// each doing one full pass over the inputs.
///
/// # Safety
/// avx512f+avx512bw+gfni present; shapes validated; `ins` holds `k` valid
/// input pointers with room for up to 4 padding slots.
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn out_major(
    outputs: &mut [&mut [u8]],
    ins: *mut *const u8,
    k: usize,
    coeffs: &[u8],
    accumulate: bool,
    len: usize,
) {
    // SAFETY: pointer tables sized by the module invariants; see contract.
    unsafe {
        let m = outputs.len();
        // Hoisted marquee shape (4+2 encode/reconstruct): pad the inputs to
        // exactly 4 by repeating input 0 with an all-zero affine operand.
        if m <= 2 && k <= 4 {
            for i in k..4 {
                ins.add(i).write(*ins);
            }
            let mut aff = [0u64; 8];
            for (o, row) in coeffs.chunks_exact(k).enumerate() {
                for (i, &c) in row.iter().enumerate() {
                    aff[o * 4 + i] = GFNI_AFFINE[c as usize];
                }
            }
            let mut outs = [core::ptr::null_mut::<u8>(); 2];
            for (slot, out) in outs.iter_mut().zip(outputs.iter_mut()) {
                *slot = out.as_mut_ptr();
            }
            if m == 1 {
                tile1_k4(
                    outs.as_ptr(),
                    ins.cast_const(),
                    aff.as_ptr(),
                    len,
                    accumulate,
                );
            } else {
                tile2_k4(
                    outs.as_ptr(),
                    ins.cast_const(),
                    aff.as_ptr(),
                    len,
                    accumulate,
                );
            }
            return;
        }
        let ins = ins.cast_const();
        let mut o0 = 0usize;
        while o0 < m {
            let t = (m - o0).min(MAX_TILE);
            let mut aff_store = MaybeUninit::<[u64; MAX_TILE * (MAX_ROWS - 1)]>::uninit();
            let aff = aff_store.as_mut_ptr().cast::<u64>();
            for (j, &c) in coeffs[o0 * k..(o0 + t) * k].iter().enumerate() {
                aff.add(j).write(GFNI_AFFINE[c as usize]);
            }
            let mut outs = [core::ptr::null_mut::<u8>(); MAX_TILE];
            for (slot, out) in outs.iter_mut().zip(outputs[o0..o0 + t].iter_mut()) {
                *slot = out.as_mut_ptr();
            }
            let outs = outs.as_ptr();
            match t {
                1 => tile1(outs, ins, k, aff, len, accumulate),
                2 => tile2(outs, ins, k, aff, len, accumulate),
                3 => tile3(outs, ins, k, aff, len, accumulate),
                4 => tile4(outs, ins, k, aff, len, accumulate),
                5 => tile5(outs, ins, k, aff, len, accumulate),
                6 => tile6(outs, ins, k, aff, len, accumulate),
                7 => tile7(outs, ins, k, aff, len, accumulate),
                8 => tile8(outs, ins, k, aff, len, accumulate),
                9 => tile9(outs, ins, k, aff, len, accumulate),
                _ => tile10(outs, ins, k, aff, len, accumulate),
            }
            o0 += t;
        }
    }
}

/// Fully hoisted 1-output × 4-input tile; see the AVX2 sibling.
///
/// # Safety
/// As [`tile2_k4`], with a single output row.
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn tile1_k4(
    outs: *const *mut u8,
    ins: *const *const u8,
    aff: *const u64,
    len: usize,
    accumulate: bool,
) {
    // SAFETY: see the function contract.
    unsafe {
        let o0 = *outs;
        let p0 = *ins;
        let p1 = *ins.add(1);
        let p2 = *ins.add(2);
        let p3 = *ins.add(3);
        let m0 = _mm512_set1_epi64(*aff as i64);
        let m1 = _mm512_set1_epi64(*aff.add(1) as i64);
        let m2 = _mm512_set1_epi64(*aff.add(2) as i64);
        let m3 = _mm512_set1_epi64(*aff.add(3) as i64);
        let mut off = 0usize;
        while off + 2 * VW <= len {
            let mut va;
            let mut vb;
            if accumulate {
                va = _mm512_loadu_si512(o0.add(off).cast());
                vb = _mm512_loadu_si512(o0.add(off + VW).cast());
            } else {
                va = _mm512_setzero_si512();
                vb = _mm512_setzero_si512();
            }
            let xa = _mm512_loadu_si512(p0.add(off).cast());
            let xb = _mm512_loadu_si512(p0.add(off + VW).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m0));
            vb = _mm512_xor_si512(vb, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m0));
            let xa = _mm512_loadu_si512(p1.add(off).cast());
            let xb = _mm512_loadu_si512(p1.add(off + VW).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m1));
            vb = _mm512_xor_si512(vb, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m1));
            let xa = _mm512_loadu_si512(p2.add(off).cast());
            let xb = _mm512_loadu_si512(p2.add(off + VW).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m2));
            vb = _mm512_xor_si512(vb, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m2));
            let xa = _mm512_loadu_si512(p3.add(off).cast());
            let xb = _mm512_loadu_si512(p3.add(off + VW).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m3));
            vb = _mm512_xor_si512(vb, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m3));
            _mm512_storeu_si512(o0.add(off).cast(), va);
            _mm512_storeu_si512(o0.add(off + VW).cast(), vb);
            off += 2 * VW;
        }
        if off < len {
            let mut va = if accumulate {
                _mm512_loadu_si512(o0.add(off).cast())
            } else {
                _mm512_setzero_si512()
            };
            let x0 = _mm512_loadu_si512(p0.add(off).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(x0, m0));
            let x1 = _mm512_loadu_si512(p1.add(off).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(x1, m1));
            let x2 = _mm512_loadu_si512(p2.add(off).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(x2, m2));
            let x3 = _mm512_loadu_si512(p3.add(off).cast());
            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>(x3, m3));
            _mm512_storeu_si512(o0.add(off).cast(), va);
        }
    }
}

/// Fully hoisted 2-output × 4-input marquee tile; see the AVX2 sibling.
///
/// # Safety
/// avx512f+avx512bw+gfni present; `outs` holds 2 valid distinct output
/// pointers, `ins` exactly 4 input pointers (padding slots repeat input 0),
/// `aff` the 2×4 operand block (stride 4); rows have at least `len` bytes;
/// inputs never alias outputs.
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn tile2_k4(
    outs: *const *mut u8,
    ins: *const *const u8,
    aff: *const u64,
    len: usize,
    accumulate: bool,
) {
    // SAFETY: see the function contract.
    unsafe {
        let o0 = *outs;
        let o1 = *outs.add(1);
        let p0 = *ins;
        let p1 = *ins.add(1);
        let p2 = *ins.add(2);
        let p3 = *ins.add(3);
        let m00 = _mm512_set1_epi64(*aff as i64);
        let m01 = _mm512_set1_epi64(*aff.add(1) as i64);
        let m02 = _mm512_set1_epi64(*aff.add(2) as i64);
        let m03 = _mm512_set1_epi64(*aff.add(3) as i64);
        let m10 = _mm512_set1_epi64(*aff.add(4) as i64);
        let m11 = _mm512_set1_epi64(*aff.add(5) as i64);
        let m12 = _mm512_set1_epi64(*aff.add(6) as i64);
        let m13 = _mm512_set1_epi64(*aff.add(7) as i64);
        let mut off = 0usize;
        while off + 2 * VW <= len {
            let mut va0;
            let mut vb0;
            let mut va1;
            let mut vb1;
            if accumulate {
                va0 = _mm512_loadu_si512(o0.add(off).cast());
                vb0 = _mm512_loadu_si512(o0.add(off + VW).cast());
                va1 = _mm512_loadu_si512(o1.add(off).cast());
                vb1 = _mm512_loadu_si512(o1.add(off + VW).cast());
            } else {
                va0 = _mm512_setzero_si512();
                vb0 = _mm512_setzero_si512();
                va1 = _mm512_setzero_si512();
                vb1 = _mm512_setzero_si512();
            }
            let xa = _mm512_loadu_si512(p0.add(off).cast());
            let xb = _mm512_loadu_si512(p0.add(off + VW).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m00));
            vb0 = _mm512_xor_si512(vb0, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m00));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m10));
            vb1 = _mm512_xor_si512(vb1, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m10));
            let xa = _mm512_loadu_si512(p1.add(off).cast());
            let xb = _mm512_loadu_si512(p1.add(off + VW).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m01));
            vb0 = _mm512_xor_si512(vb0, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m01));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m11));
            vb1 = _mm512_xor_si512(vb1, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m11));
            let xa = _mm512_loadu_si512(p2.add(off).cast());
            let xb = _mm512_loadu_si512(p2.add(off + VW).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m02));
            vb0 = _mm512_xor_si512(vb0, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m02));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m12));
            vb1 = _mm512_xor_si512(vb1, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m12));
            let xa = _mm512_loadu_si512(p3.add(off).cast());
            let xb = _mm512_loadu_si512(p3.add(off + VW).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m03));
            vb0 = _mm512_xor_si512(vb0, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m03));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(xa, m13));
            vb1 = _mm512_xor_si512(vb1, _mm512_gf2p8affine_epi64_epi8::<0>(xb, m13));
            _mm512_storeu_si512(o0.add(off).cast(), va0);
            _mm512_storeu_si512(o0.add(off + VW).cast(), vb0);
            _mm512_storeu_si512(o1.add(off).cast(), va1);
            _mm512_storeu_si512(o1.add(off + VW).cast(), vb1);
            off += 2 * VW;
        }
        if off < len {
            let mut va0;
            let mut va1;
            if accumulate {
                va0 = _mm512_loadu_si512(o0.add(off).cast());
                va1 = _mm512_loadu_si512(o1.add(off).cast());
            } else {
                va0 = _mm512_setzero_si512();
                va1 = _mm512_setzero_si512();
            }
            let x0 = _mm512_loadu_si512(p0.add(off).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(x0, m00));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(x0, m10));
            let x1 = _mm512_loadu_si512(p1.add(off).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(x1, m01));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(x1, m11));
            let x2 = _mm512_loadu_si512(p2.add(off).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(x2, m02));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(x2, m12));
            let x3 = _mm512_loadu_si512(p3.add(off).cast());
            va0 = _mm512_xor_si512(va0, _mm512_gf2p8affine_epi64_epi8::<0>(x3, m03));
            va1 = _mm512_xor_si512(va1, _mm512_gf2p8affine_epi64_epi8::<0>(x3, m13));
            _mm512_storeu_si512(o0.add(off).cast(), va0);
            _mm512_storeu_si512(o1.add(off).cast(), va1);
        }
    }
}

/// Generates an input-major kernel: `$kp` inputs pinned in registers (2×
/// unroll), all output rows streamed per position block.
macro_rules! gfni512_in_major_u2 {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident $xa:ident $xb:ident ),+ ) => {
        /// # Safety
        /// avx512f+avx512bw+gfni present; `outs` points at `n_out` valid
        /// distinct output pointers, `ins` at `$kp` input pointers (padding
        /// slots repeat input 0), `aff` at the row-major `n_out × $kp`
        /// operand block; every row has at least `len` bytes (`len` a
        /// multiple of [`VW`]) and inputs never alias outputs.
        #[target_feature(enable = "avx512f,avx512bw,gfni")]
        unsafe fn $name(
            outs: *const *mut u8,
            n_out: usize,
            ins: *const *const u8,
            aff: *const u64,
            len: usize,
            accumulate: bool,
        ) {
            // SAFETY: see the function contract.
            unsafe {
                $( let $p = *ins.add($i); )+
                let mut off = 0usize;
                while off + 2 * VW <= len {
                    $(
                        let $xa = _mm512_loadu_si512($p.add(off).cast());
                        let $xb = _mm512_loadu_si512($p.add(off + VW).cast());
                    )+
                    for o in 0..n_out {
                        let op = (*outs.add(o)).add(off);
                        let ap = aff.add(o * $kp);
                        let mut va;
                        let mut vb;
                        if accumulate {
                            va = _mm512_loadu_si512(op.cast());
                            vb = _mm512_loadu_si512(op.add(VW).cast());
                        } else {
                            va = _mm512_setzero_si512();
                            vb = _mm512_setzero_si512();
                        }
                        $(
                            let mm = _mm512_set1_epi64(*ap.add($i) as i64);
                            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>($xa, mm));
                            vb = _mm512_xor_si512(vb, _mm512_gf2p8affine_epi64_epi8::<0>($xb, mm));
                        )+
                        _mm512_storeu_si512(op.cast(), va);
                        _mm512_storeu_si512(op.add(VW).cast(), vb);
                    }
                    off += 2 * VW;
                }
                if off < len {
                    $( let $xa = _mm512_loadu_si512($p.add(off).cast()); )+
                    for o in 0..n_out {
                        let op = (*outs.add(o)).add(off);
                        let ap = aff.add(o * $kp);
                        let mut va = if accumulate {
                            _mm512_loadu_si512(op.cast())
                        } else {
                            _mm512_setzero_si512()
                        };
                        $(
                            let mm = _mm512_set1_epi64(*ap.add($i) as i64);
                            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>($xa, mm));
                        )+
                        _mm512_storeu_si512(op.cast(), va);
                    }
                }
            }
        }
    };
}

/// As [`gfni512_in_major_u2`] without the unroll (larger `$kp`).
macro_rules! gfni512_in_major_u1 {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident $xa:ident ),+ ) => {
        /// # Safety
        /// As the `gfni512_in_major_u2` kernels.
        #[target_feature(enable = "avx512f,avx512bw,gfni")]
        unsafe fn $name(
            outs: *const *mut u8,
            n_out: usize,
            ins: *const *const u8,
            aff: *const u64,
            len: usize,
            accumulate: bool,
        ) {
            // SAFETY: see the function contract.
            unsafe {
                $( let $p = *ins.add($i); )+
                let mut off = 0usize;
                while off + VW <= len {
                    $( let $xa = _mm512_loadu_si512($p.add(off).cast()); )+
                    for o in 0..n_out {
                        let op = (*outs.add(o)).add(off);
                        let ap = aff.add(o * $kp);
                        let mut va = if accumulate {
                            _mm512_loadu_si512(op.cast())
                        } else {
                            _mm512_setzero_si512()
                        };
                        $(
                            let mm = _mm512_set1_epi64(*ap.add($i) as i64);
                            va = _mm512_xor_si512(va, _mm512_gf2p8affine_epi64_epi8::<0>($xa, mm));
                        )+
                        _mm512_storeu_si512(op.cast(), va);
                    }
                    off += VW;
                }
            }
        }
    };
}

gfni512_in_major_u2!(in_major_k2, 2, 0: p0 x0a x0b, 1: p1 x1a x1b);
gfni512_in_major_u2!(in_major_k4, 4, 0: p0 x0a x0b, 1: p1 x1a x1b, 2: p2 x2a x2b,
    3: p3 x3a x3b);
gfni512_in_major_u2!(in_major_k6, 6, 0: p0 x0a x0b, 1: p1 x1a x1b, 2: p2 x2a x2b,
    3: p3 x3a x3b, 4: p4 x4a x4b, 5: p5 x5a x5b);
gfni512_in_major_u1!(in_major_k8, 8, 0: p0 x0, 1: p1 x1, 2: p2 x2, 3: p3 x3, 4: p4 x4,
    5: p5 x5, 6: p6 x6, 7: p7 x7);
gfni512_in_major_u1!(in_major_k10, 10, 0: p0 x0, 1: p1 x1, 2: p2 x2, 3: p3 x3, 4: p4 x4,
    5: p5 x5, 6: p6 x6, 7: p7 x7, 8: p8 x8, 9: p9 x9);
gfni512_in_major_u1!(in_major_k12, 12, 0: p0 x0, 1: p1 x1, 2: p2 x2, 3: p3 x3, 4: p4 x4,
    5: p5 x5, 6: p6 x6, 7: p7 x7, 8: p8 x8, 9: p9 x9, 10: p10 x10, 11: p11 x11);

/// Input-major pass; see the AVX2 sibling for the layout rationale.
///
/// # Safety
/// avx512f+avx512bw+gfni present; shapes validated; `ins` holds `k` valid
/// input pointers with room for padding up to [`IN_MAJOR_MAX_K`].
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn in_major(
    outputs: &mut [&mut [u8]],
    ins: *mut *const u8,
    k: usize,
    coeffs: &[u8],
    accumulate: bool,
    len: usize,
) {
    // SAFETY: pointer tables sized by the module invariants; see contract.
    unsafe {
        let m = outputs.len();
        let kp = match k {
            1 | 2 => 2,
            3 | 4 => 4,
            5 | 6 => 6,
            7 | 8 => 8,
            9 | 10 => 10,
            _ => 12,
        };
        for i in k..kp {
            ins.add(i).write(*ins);
        }
        let ins = ins.cast_const();
        let mut o0 = 0usize;
        while o0 < m {
            let chunk = (m - o0).min(IN_MAJOR_CHUNK);
            let mut aff = [0u64; IN_MAJOR_CHUNK * IN_MAJOR_MAX_K];
            let mut outs = [core::ptr::null_mut::<u8>(); IN_MAJOR_CHUNK];
            for o in 0..chunk {
                for i in 0..k {
                    aff[o * kp + i] = GFNI_AFFINE[coeffs[(o0 + o) * k + i] as usize];
                }
                outs[o] = outputs[o0 + o].as_mut_ptr();
            }
            let outs = outs.as_ptr();
            match kp {
                2 => in_major_k2(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                4 => in_major_k4(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                6 => in_major_k6(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                8 => in_major_k8(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                10 => in_major_k10(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                _ => in_major_k12(outs, chunk, ins, aff.as_ptr(), len, accumulate),
            }
            o0 += chunk;
        }
    }
}
