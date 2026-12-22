//! AVX2 `pshufb` kernel: the GF(2^8) row operation on 32-byte vectors via
//! the classic low/high-nibble table-lookup identity
//! `c·x = MUL_LO[c][x & 15] ^ MUL_HI[c][x >> 4]` (each 16-byte const table
//! row is one shuffle table, broadcast to both 128-bit lanes).
//!
//! Output-major tiles of up to [`MAX_TILE`] output rows keep their
//! accumulators in registers across one pass over all inputs per position
//! block; the nibble split of each input vector is shared by every output in
//! the tile. Main loops cover 64 bytes per iteration (2× unroll), then one
//! 32-byte block; the final `len % 32` bytes run through the scalar tail.
//! This level is the pre-GFNI compatibility path — the perf targets are
//! carried by the GFNI kernels — so it skips their extra
//! input-major/hoisted-constant specializations.
//!
//! # Safety
//! All `unsafe` lives in `#[target_feature]` functions over raw pointers.
//! Shared contract, established by the safe shape assertions in
//! [`mul_add_rows`] before any pointer is formed: every input and output row
//! holds at least `len` bytes; outputs never alias inputs or each other
//! (guaranteed by `&mut` exclusivity at the public API); the `avx2` CPU
//! feature is present (verified at codec construction).
#![allow(unsafe_code)]

use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::{MAX_ROWS, align_frame};
use crate::gf::{MUL_HI, MUL_LO};

/// Vector width in bytes.
const VW: usize = 32;
/// Widest output tile.
const MAX_TILE: usize = 4;

/// Row operation at the AVX2 (pshufb) level; shape contract identical to
/// [`super::scalar::mul_add_rows`] (shapes are asserted, so violations
/// panic — they cannot reach the raw-pointer loops).
///
/// # Safety
/// Caller must guarantee the `avx2` CPU feature is present (`KernelKind`
/// construction paths verify this).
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
    if inputs.is_empty() || len < VW {
        super::scalar::mul_add_rows(outputs, inputs, coeffs, accumulate);
        return;
    }
    let vec_len = len - len % VW;
    // SAFETY: shapes asserted above; features guaranteed by our caller.
    unsafe { out_major(outputs, inputs, coeffs, accumulate, vec_len) };
    if vec_len < len {
        super::scalar_tail(outputs, inputs, coeffs, accumulate, vec_len);
    }
}

/// Generates an output-major tile kernel: `N` output rows with accumulators
/// in registers, dynamic input count, 64-byte main blocks (2× unroll) plus
/// at most one 32-byte block. Entries are `index: out_ptr coeffrow_ptr accA
/// accB` idents.
macro_rules! pshufb_tile_u2 {
    ($name:ident, $( $i:tt : $op:ident $cp:ident $va:ident $vb:ident ),+ ) => {
        /// # Safety
        /// avx2 present; `outs` points at as many valid distinct output
        /// pointers as this tile has rows, `ins` at `k` input pointers,
        /// `crow` at the row-major `rows × k` coefficient block; every row
        /// has at least `len` bytes (`len` a multiple of [`VW`]) and inputs
        /// never alias outputs.
        #[target_feature(enable = "avx2")]
        unsafe fn $name(
            outs: *const *mut u8,
            ins: *const *const u8,
            k: usize,
            crow: *const u8,
            len: usize,
            accumulate: bool,
        ) {
            // SAFETY: see the function contract.
            unsafe {
                let nib = _mm256_set1_epi8(0x0f);
                $( let $op = *outs.add($i); let $cp = crow.add($i * k); )+
                let mut off = 0usize;
                while off + 2 * VW <= len {
                    $(
                        let mut $va;
                        let mut $vb;
                        if accumulate {
                            $va = _mm256_loadu_si256($op.add(off).cast());
                            $vb = _mm256_loadu_si256($op.add(off + VW).cast());
                        } else {
                            $va = _mm256_setzero_si256();
                            $vb = _mm256_setzero_si256();
                        }
                    )+
                    for i in 0..k {
                        let p = (*ins.add(i)).add(off);
                        let xa = _mm256_loadu_si256(p.cast());
                        let xb = _mm256_loadu_si256(p.add(VW).cast());
                        let la = _mm256_and_si256(xa, nib);
                        let ha = _mm256_and_si256(_mm256_srli_epi16::<4>(xa), nib);
                        let lb = _mm256_and_si256(xb, nib);
                        let hb = _mm256_and_si256(_mm256_srli_epi16::<4>(xb), nib);
                        $(
                            let c = *$cp.add(i) as usize;
                            let tl = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                MUL_LO[c].as_ptr().cast(),
                            ));
                            let th = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                MUL_HI[c].as_ptr().cast(),
                            ));
                            $va = _mm256_xor_si256($va, _mm256_xor_si256(
                                _mm256_shuffle_epi8(tl, la),
                                _mm256_shuffle_epi8(th, ha),
                            ));
                            $vb = _mm256_xor_si256($vb, _mm256_xor_si256(
                                _mm256_shuffle_epi8(tl, lb),
                                _mm256_shuffle_epi8(th, hb),
                            ));
                        )+
                    }
                    $(
                        _mm256_storeu_si256($op.add(off).cast(), $va);
                        _mm256_storeu_si256($op.add(off + VW).cast(), $vb);
                    )+
                    off += 2 * VW;
                }
                if off < len {
                    $(
                        let mut $va = if accumulate {
                            _mm256_loadu_si256($op.add(off).cast())
                        } else {
                            _mm256_setzero_si256()
                        };
                    )+
                    for i in 0..k {
                        let x = _mm256_loadu_si256((*ins.add(i)).add(off).cast());
                        let l = _mm256_and_si256(x, nib);
                        let h = _mm256_and_si256(_mm256_srli_epi16::<4>(x), nib);
                        $(
                            let c = *$cp.add(i) as usize;
                            let tl = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                MUL_LO[c].as_ptr().cast(),
                            ));
                            let th = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                MUL_HI[c].as_ptr().cast(),
                            ));
                            $va = _mm256_xor_si256($va, _mm256_xor_si256(
                                _mm256_shuffle_epi8(tl, l),
                                _mm256_shuffle_epi8(th, h),
                            ));
                        )+
                    }
                    $( _mm256_storeu_si256($op.add(off).cast(), $va); )+
                }
            }
        }
    };
}

pshufb_tile_u2!(tile1, 0: o0 c0 v0 w0);
pshufb_tile_u2!(tile2, 0: o0 c0 v0 w0, 1: o1 c1 v1 w1);
pshufb_tile_u2!(tile3, 0: o0 c0 v0 w0, 1: o1 c1 v1 w1, 2: o2 c2 v2 w2);
pshufb_tile_u2!(tile4, 0: o0 c0 v0 w0, 1: o1 c1 v1 w1, 2: o2 c2 v2 w2, 3: o3 c3 v3 w3);

/// Output-major pass: consecutive tiles of up to [`MAX_TILE`] output rows.
///
/// # Safety
/// avx2 present; shapes validated by [`mul_add_rows`].
#[target_feature(enable = "avx2")]
unsafe fn out_major(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    len: usize,
) {
    align_frame::<__m256i>();
    // SAFETY: pointer tables sized by the module invariants; see contract.
    unsafe {
        let k = inputs.len();
        let m = outputs.len();
        let mut ins_store = MaybeUninit::<[*const u8; MAX_ROWS]>::uninit();
        let ins = ins_store.as_mut_ptr().cast::<*const u8>();
        for (i, inp) in inputs.iter().enumerate() {
            ins.add(i).write(inp.as_ptr());
        }
        let ins = ins.cast_const();
        let mut o0 = 0usize;
        while o0 < m {
            let t = (m - o0).min(MAX_TILE);
            let crow = coeffs.as_ptr().add(o0 * k);
            let mut outs = [core::ptr::null_mut::<u8>(); MAX_TILE];
            for (slot, out) in outs.iter_mut().zip(outputs[o0..o0 + t].iter_mut()) {
                *slot = out.as_mut_ptr();
            }
            let outs = outs.as_ptr();
            match t {
                1 => tile1(outs, ins, k, crow, len, accumulate),
                2 => tile2(outs, ins, k, crow, len, accumulate),
                3 => tile3(outs, ins, k, crow, len, accumulate),
                _ => tile4(outs, ins, k, crow, len, accumulate),
            }
            o0 += t;
        }
    }
}
