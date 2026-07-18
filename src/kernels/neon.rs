//! NEON `vqtbl1q_u8` kernel: the GF(2^8) row operation on 16-byte vectors
//! via the low/high-nibble table-lookup identity
//! `c·x = MUL_LO[c][x & 15] ^ MUL_HI[c][x >> 4]` (each 16-byte const table
//! row is one `tbl` shuffle table — the same tables the x86 `pshufb`
//! kernels use).
//!
//! Same tiling as the SSSE3/AVX2 pshufb kernels at 128-bit width:
//! output-major tiles of up to [`MAX_TILE`] output rows keep their
//! accumulators in registers across one pass over all inputs per position
//! block; the nibble split of each input vector is shared by every output
//! in the tile. Main loops cover 64 bytes per iteration (4× unroll — wider
//! than the x86 pshufb kernels' 2× because aarch64 has 32 vector registers,
//! so a 4-output × 4-vector tile plus nibble temporaries and two live table
//! registers still fits without spilling), then 16-byte blocks, then the
//! scalar tail for `len % 16`. On aarch64 `vshrq_n_u8` shifts per byte, so
//! the high nibble needs no mask (x86's narrowest shift is 16-bit).
//!
//! # Feature baseline
//! NEON (AdvSIMD, target feature `neon`/`asimd`) is part of the
//! architectural baseline of every aarch64 target this crate supports —
//! `aarch64-unknown-linux-gnu`, `aarch64-unknown-linux-musl`, and
//! `aarch64-apple-darwin` all enable it unconditionally — so unlike the
//! x86-64 levels there is nothing to runtime-detect. `KernelKind::supported`
//! still checks `cfg!(target_feature = "neon")` as a defensive guard for
//! hypothetical aarch64 targets built with the feature disabled, and this
//! module keeps the same `#[target_feature]`/unsafe-contract structure as
//! the x86 kernels.
//!
//! # No non-temporal-store path
//! Unlike the AVX2+GFNI kernel there is no streaming-store flavor and the
//! `mul_add_rows_span` whole-operation working-set hint is ignored (the
//! dispatch does not even forward it here): aarch64 has no equivalent of
//! x86's `movntdq` write-combining stores. The closest instruction, `STNP`,
//! is only a cache-allocation *hint* with no stable Rust intrinsic, and
//! Apple/ARM cores manage streaming writes well in hardware. Revisit only
//! with M-series measurements in hand (Phase 6).
//!
//! # Phase 6 tuning candidates (measure on Apple Silicon before adopting)
//! This is deliberately one conservative structure; QEMU certifies
//! correctness but says nothing about speed. Candidates to race on the M3
//! Max, none implemented here:
//! - Unroll depth 2× or 8× instead of 4× (M-series has 4 128-bit SIMD
//!   pipes; deeper unroll hides `tbl` latency but costs accumulator
//!   registers and narrows the widest no-spill tile).
//! - `vld1q_u8_x2`/`x4` paired loads (LDP fusion) and interleaved
//!   load/compute scheduling instead of relying on out-of-order execution.
//! - `vqtbl2q_u8` 32-byte tables (fold the lo/hi pair into one two-register
//!   lookup per coefficient, halving table-register pressure per input).
//! - `veor3q_u8` three-way XOR (FEAT_SHA3, present on Apple M-series but
//!   not baseline — would need runtime detection and a separate level, the
//!   policy the x86 GFNI levels follow).
//! - Wider output tiles (6/8 rows at 2× unroll) or an input-major variant
//!   with fully hoisted table registers for wide-output configs, mirroring
//!   the x86 kconst/input-major families.
//!
//! # Safety
//! All `unsafe` lives in `#[target_feature]` functions over raw pointers.
//! Shared contract, established by the safe shape assertions in
//! [`mul_add_rows`] before any pointer is formed: every input and output row
//! holds at least `len` bytes; outputs never alias inputs or each other
//! (guaranteed by `&mut` exclusivity at the public API); the `neon` CPU
//! feature is present (aarch64 baseline; see above).
#![allow(unsafe_code)]

use core::arch::aarch64::*;
use core::mem::MaybeUninit;

use super::MAX_ROWS;
use crate::gf::{MUL_HI, MUL_LO};

/// Vector width in bytes.
const VW: usize = 16;
/// Widest output tile.
const MAX_TILE: usize = 4;

/// Row operation at the NEON level; shape contract identical to
/// [`super::scalar::mul_add_rows`] (shapes are asserted, so violations
/// panic — they cannot reach the raw-pointer loops).
///
/// # Safety
/// Caller must guarantee the `neon` CPU feature is present (`KernelKind`
/// construction paths verify this; it is the aarch64 baseline).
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
/// in registers, dynamic input count, 64-byte main blocks (4× unroll) plus
/// 16-byte blocks for the remaining multiple of [`VW`]. Entries are
/// `index: out_ptr coeffrow_ptr accA accB accC accD` idents.
macro_rules! neon_tile_u4 {
    ($name:ident, $( $i:tt : $op:ident $cp:ident $va:ident $vb:ident $vc:ident $vd:ident ),+ ) => {
        /// # Safety
        /// neon present; `outs` points at as many valid distinct output
        /// pointers as this tile has rows, `ins` at `k` input pointers,
        /// `crow` at the row-major `rows × k` coefficient block; every row
        /// has at least `len` bytes (`len` a multiple of [`VW`]) and inputs
        /// never alias outputs.
        #[target_feature(enable = "neon")]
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
                let nib = vdupq_n_u8(0x0f);
                $( let $op = *outs.add($i); let $cp = crow.add($i * k); )+
                let mut off = 0usize;
                while off + 4 * VW <= len {
                    $(
                        let mut $va;
                        let mut $vb;
                        let mut $vc;
                        let mut $vd;
                        if accumulate {
                            $va = vld1q_u8($op.add(off));
                            $vb = vld1q_u8($op.add(off + VW));
                            $vc = vld1q_u8($op.add(off + 2 * VW));
                            $vd = vld1q_u8($op.add(off + 3 * VW));
                        } else {
                            $va = vdupq_n_u8(0);
                            $vb = vdupq_n_u8(0);
                            $vc = vdupq_n_u8(0);
                            $vd = vdupq_n_u8(0);
                        }
                    )+
                    for i in 0..k {
                        let p = (*ins.add(i)).add(off);
                        let xa = vld1q_u8(p);
                        let xb = vld1q_u8(p.add(VW));
                        let xc = vld1q_u8(p.add(2 * VW));
                        let xd = vld1q_u8(p.add(3 * VW));
                        let la = vandq_u8(xa, nib);
                        let ha = vshrq_n_u8::<4>(xa);
                        let lb = vandq_u8(xb, nib);
                        let hb = vshrq_n_u8::<4>(xb);
                        let lc = vandq_u8(xc, nib);
                        let hc = vshrq_n_u8::<4>(xc);
                        let ld = vandq_u8(xd, nib);
                        let hd = vshrq_n_u8::<4>(xd);
                        $(
                            let c = *$cp.add(i) as usize;
                            let tl = vld1q_u8(MUL_LO[c].as_ptr());
                            let th = vld1q_u8(MUL_HI[c].as_ptr());
                            $va = veorq_u8($va, veorq_u8(
                                vqtbl1q_u8(tl, la),
                                vqtbl1q_u8(th, ha),
                            ));
                            $vb = veorq_u8($vb, veorq_u8(
                                vqtbl1q_u8(tl, lb),
                                vqtbl1q_u8(th, hb),
                            ));
                            $vc = veorq_u8($vc, veorq_u8(
                                vqtbl1q_u8(tl, lc),
                                vqtbl1q_u8(th, hc),
                            ));
                            $vd = veorq_u8($vd, veorq_u8(
                                vqtbl1q_u8(tl, ld),
                                vqtbl1q_u8(th, hd),
                            ));
                        )+
                    }
                    $(
                        vst1q_u8($op.add(off), $va);
                        vst1q_u8($op.add(off + VW), $vb);
                        vst1q_u8($op.add(off + 2 * VW), $vc);
                        vst1q_u8($op.add(off + 3 * VW), $vd);
                    )+
                    off += 4 * VW;
                }
                while off < len {
                    $(
                        let mut $va = if accumulate {
                            vld1q_u8($op.add(off))
                        } else {
                            vdupq_n_u8(0)
                        };
                    )+
                    for i in 0..k {
                        let x = vld1q_u8((*ins.add(i)).add(off));
                        let l = vandq_u8(x, nib);
                        let h = vshrq_n_u8::<4>(x);
                        $(
                            let c = *$cp.add(i) as usize;
                            let tl = vld1q_u8(MUL_LO[c].as_ptr());
                            let th = vld1q_u8(MUL_HI[c].as_ptr());
                            $va = veorq_u8($va, veorq_u8(
                                vqtbl1q_u8(tl, l),
                                vqtbl1q_u8(th, h),
                            ));
                        )+
                    }
                    $( vst1q_u8($op.add(off), $va); )+
                    off += VW;
                }
            }
        }
    };
}

neon_tile_u4!(tile1, 0: o0 c0 v0 w0 y0 z0);
neon_tile_u4!(tile2, 0: o0 c0 v0 w0 y0 z0, 1: o1 c1 v1 w1 y1 z1);
neon_tile_u4!(tile3, 0: o0 c0 v0 w0 y0 z0, 1: o1 c1 v1 w1 y1 z1, 2: o2 c2 v2 w2 y2 z2);
neon_tile_u4!(
    tile4,
    0: o0 c0 v0 w0 y0 z0,
    1: o1 c1 v1 w1 y1 z1,
    2: o2 c2 v2 w2 y2 z2,
    3: o3 c3 v3 w3 y3 z3
);

/// Output-major pass: consecutive tiles of up to [`MAX_TILE`] output rows.
///
/// # Safety
/// neon present; shapes validated by [`mul_add_rows`].
#[target_feature(enable = "neon")]
unsafe fn out_major(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    len: usize,
) {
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
