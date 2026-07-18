//! AVX2 + GFNI kernel: the GF(2^8) row operation on 32-byte vectors via
//! `vgf2p8affineqb` (one instruction per constant × vector product).
//!
//! Work layout (PLAN.md 2E — position blocks with inner tiles), chosen per
//! call shape from measurements on the Arrow Lake reference box:
//!
//! - **K-const tiles** (`k <= IN_MAJOR_MAX_K`, `m <= KCONST_MAX_M`): one
//!   tile whose input loop is fully unrolled at a fixed padded width
//!   (padding repeats input 0 with all-zero operands) — hoisted input
//!   pointers and no loop-carried pointer chase measured ~30% faster than
//!   the dynamic-`k` tiles. The `m <= 2, k <= 4` members (the 4+2 marquee)
//!   additionally pin all operands in registers across the block loop.
//!   Streaming working sets (past [`NT_TOTAL_MIN`]) use non-temporal
//!   stores here.
//! - **Input-major** (`k <= IN_MAJOR_MAX_K`, `m > KCONST_MAX_M`): all `k`
//!   input vectors are held in registers per position block while every
//!   output row streams through once — inputs are read exactly once per
//!   call (e.g. 10+30 encode: 10 reads + 30 writes instead of 3 passes).
//! - **Output-major** (`k > IN_MAJOR_MAX_K`): tiles of up to [`MAX_TILE`]
//!   output rows keep their accumulators in registers across one full
//!   dynamic-`k` pass over all inputs per position block, so outputs are
//!   written exactly once and inputs are re-read only `ceil(m / MAX_TILE)`
//!   times.
//!
//! Per-(output,input) `gf2p8affineqb` operands come straight from the const
//! [`GFNI_AFFINE`] table (the table index *is* the derivation; nothing is
//! built per call) via a small per-tile stack array that the block loops
//! broadcast from. Main loops cover 64 bytes per iteration (2× unroll) where
//! the tile's register budget allows, then one 32-byte block; the final
//! `len % 32` bytes run through the scalar tail (plus, on the non-temporal
//! path, a scalar alignment head).
//!
//! # Safety
//! All `unsafe` lives in `#[target_feature]` functions over raw pointers.
//! Shared contract, established by the safe shape assertions in
//! [`mul_add_rows`] before any pointer is formed: every input and output row
//! holds at least `len` bytes; outputs never alias inputs or each other
//! (guaranteed by `&mut` exclusivity at the public API); the `avx2` and
//! `gfni` CPU features are present (verified at codec construction).
#![allow(unsafe_code)]

use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::MAX_ROWS;
use crate::gf::GFNI_AFFINE;

/// Vector width in bytes.
const VW: usize = 32;
/// Widest output-major tile (accumulators held in registers).
const MAX_TILE: usize = 10;
/// Input-major: most inputs held in registers at once.
const IN_MAJOR_MAX_K: usize = 12;
/// Input-major: output rows per precomputed-operand chunk.
const IN_MAJOR_CHUNK: usize = 32;
/// Widest K-const tile (`m <= this` with `k <= IN_MAJOR_MAX_K` uses the
/// unrolled-input tiles).
const KCONST_MAX_M: usize = 4;
/// Total working-set bytes (`(k + m) × len`) above which plain output
/// stores switch to non-temporal ones. Once the call's working set clearly
/// exceeds core-private caches, outputs see no reuse and the
/// read-for-ownership traffic of regular stores wastes cache/DRAM
/// bandwidth; streaming them instead measured 20-30% faster at 14 MiB+
/// working sets on the Arrow Lake reference box, while at <= 3.5 MiB
/// (L2-resident) regular stores win. Crossover measured between those
/// points; 8 MiB (~2.5x the 3 MiB L2) sits safely inside the winning
/// region for every gate config (Phase 5 revisits with cache-size
/// detection if profiles ask for it).
const NT_TOTAL_MIN: usize = 8 << 20;

/// Output store, compile-time selected: plain unaligned store, or a
/// non-temporal stream store when `NT` (entry has verified 32-byte
/// alignment of every output row and issues `sfence` after the pass).
///
/// # Safety
/// `p` valid for a 32-byte write; 32-byte aligned when `NT`.
#[inline]
#[target_feature(enable = "avx2,gfni")]
unsafe fn st<const NT: bool>(p: *mut u8, v: __m256i) {
    // SAFETY: caller contract.
    unsafe {
        if NT {
            _mm256_stream_si256(p.cast(), v);
        } else {
            _mm256_storeu_si256(p.cast(), v);
        }
    }
}

/// Row operation at the AVX2+GFNI level; shape contract identical to
/// [`super::scalar::mul_add_rows`] (shapes are asserted, so violations
/// panic — they cannot reach the raw-pointer loops).
///
/// `total_ws`: working-set bytes of the whole logical operation when this
/// call is one chunk of a byte-range-split parallel operation (see
/// `KernelKind::mul_add_rows_span`); `None` means this call is the whole
/// operation. Only the non-temporal-store threshold consumes it.
///
/// # Safety
/// Caller must guarantee the `avx2` and `gfni` CPU features are present
/// (`KernelKind` construction paths verify this).
pub(crate) unsafe fn mul_add_rows(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    total_ws: Option<usize>,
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
    // Non-temporal stores: only in the K-const tile family (its 2× unroll
    // writes each output line whole, so the few write-combining buffers
    // retire cleanly full — measured 20-30% off big encodes/reconstructs;
    // interleaving more / partial-line NT streams instead thrashes the WC
    // buffers, so the other layouts always use regular stores), only for
    // working sets past the cache-payoff threshold, and never when
    // accumulating (outputs are read then). They demand 32-byte-aligned
    // stores, so they are used when every output row shares one
    // misalignment (universally true for parallel allocations): a scalar
    // head then re-aligns all of them at once.
    //
    // The threshold compares the *whole operation's* working set (the
    // `total_ws` hint under byte-range threading), not this call's: whether
    // streamed outputs would be re-read from cache is a property of the
    // full operation, and per-chunk working sets fall below NT_TOTAL_MIN
    // exactly at the sizes where streaming matters most. Measured on the
    // reference box at 4+2 @ 16 MB, 8 threads × 32 chunks (512 KB chunks,
    // per-call working set 3 MB < NT_TOTAL_MIN): honoring the full-size
    // hint keeps NT stores on — encode median 1.32-1.37 ms, reconstruct
    // 1.39-1.40 ms; letting each chunk re-decide turns NT off and
    // regresses them to 1.84-1.86 ms (+37%) and 1.77-1.94 ms (+33%) — the
    // read-for-ownership write traffic saturates DRAM exactly where
    // threading is supposed to win.
    let k = inputs.len();
    let m = outputs.len();
    let mis = outputs[0].as_ptr().addr() % VW;
    let nt = !accumulate
        && k <= IN_MAJOR_MAX_K
        && m <= KCONST_MAX_M
        && total_ws.unwrap_or_else(|| (k + m).saturating_mul(len)) >= NT_TOTAL_MIN
        && outputs.iter().all(|o| o.as_ptr().addr() % VW == mis);
    let head = if nt { (VW - mis) % VW } else { 0 };
    if head > 0 {
        super::scalar_range(outputs, inputs, coeffs, accumulate, 0, head);
        let mut tin: super::RowVec<&[u8]> = super::RowVec::new();
        for inp in inputs {
            tin.push(&inp[head..]);
        }
        let mut tout: super::RowVec<&mut [u8]> = super::RowVec::new();
        for out in outputs.iter_mut() {
            tout.push(&mut out[head..]);
        }
        // SAFETY: shapes still consistent after the uniform re-slice;
        // features guaranteed by our caller.
        unsafe {
            aligned_body(
                tout.as_mut_slice(),
                tin.as_slice(),
                coeffs,
                accumulate,
                true,
            )
        };
    } else {
        // SAFETY: shapes asserted above; features guaranteed by our caller.
        unsafe { aligned_body(outputs, inputs, coeffs, accumulate, nt) };
    }
}

/// Vector main part plus scalar tail over rows whose first byte is aligned
/// for the chosen store flavor.
///
/// # Safety
/// As [`mul_add_rows`] (shapes validated, features present); when `nt`,
/// every output row is 32-byte aligned.
#[target_feature(enable = "avx2,gfni")]
unsafe fn aligned_body(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    nt: bool,
) {
    let len = outputs[0].len();
    let vec_len = len - len % VW;
    if vec_len > 0 {
        // SAFETY: forwarded caller contract.
        unsafe { vector_pass(outputs, inputs, coeffs, accumulate, vec_len, nt) };
    }
    if vec_len < len {
        super::scalar_tail(outputs, inputs, coeffs, accumulate, vec_len);
    }
}

/// Dispatches tile passes over positions `[0, len)`, `len` a multiple of
/// [`VW`].
///
/// # Safety
/// avx2+gfni present; shapes validated by [`mul_add_rows`].
#[target_feature(enable = "avx2,gfni")]
unsafe fn vector_pass(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    len: usize,
    nt: bool,
) {
    let k = inputs.len();
    // Raw input pointer table; only entries `..k` (plus the few padding
    // slots a specialization writes itself) are ever initialized and read.
    let mut ins_store = MaybeUninit::<[*const u8; MAX_ROWS]>::uninit();
    let ins = ins_store.as_mut_ptr().cast::<*const u8>();
    // SAFETY: writes stay within the MAX_ROWS array (k <= MAX_ROWS).
    unsafe {
        for (i, inp) in inputs.iter().enumerate() {
            ins.add(i).write(inp.as_ptr());
        }
        if nt {
            dispatch::<true>(outputs, ins, k, coeffs, accumulate, len);
            // Publish the streamed stores before the &mut borrows are
            // released (plain release orderings do not fence NT stores).
            _mm_sfence();
        } else {
            dispatch::<false>(outputs, ins, k, coeffs, accumulate, len);
        }
    }
}

/// Routes one validated pass to the layout specializations; see the module
/// docs for the layout choices.
///
/// # Safety
/// As [`vector_pass`]; additionally `ins` holds `k` valid input pointers
/// with room for padding up to [`IN_MAJOR_MAX_K`], and when `NT` every
/// output row is 32-byte aligned.
#[target_feature(enable = "avx2,gfni")]
unsafe fn dispatch<const NT: bool>(
    outputs: &mut [&mut [u8]],
    ins: *mut *const u8,
    k: usize,
    coeffs: &[u8],
    accumulate: bool,
    len: usize,
) {
    let m = outputs.len();
    // SAFETY: forwarded caller contract.
    unsafe {
        if k <= IN_MAJOR_MAX_K {
            // Few inputs: the input loop is fully unrolled at a fixed padded
            // width (padding repeats input 0 with zero operands).
            if m <= KCONST_MAX_M {
                kconst_tiles::<NT>(outputs, ins, k, coeffs, accumulate, len);
            } else {
                in_major::<NT>(outputs, ins, k, coeffs, accumulate, len);
            }
        } else {
            out_major::<NT>(outputs, ins, k, coeffs, accumulate, len);
        }
    }
}

/// Generates an output-major tile kernel: `N` output rows with accumulators
/// in registers, dynamic input count, 64-byte main blocks (2× unroll) plus
/// at most one 32-byte block. Each entry is `index: out_ptr aff_ptr accA
/// accB` idents.
macro_rules! gfni_tile_u2 {
    ($name:ident, $( $i:tt : $op:ident $ap:ident $va:ident $vb:ident ),+ ) => {
        /// # Safety
        /// avx2+gfni present; `outs` points at as many valid distinct output
        /// pointers as this tile has rows, `ins` at `k` input pointers,
        /// `aff` at the row-major `rows × k` affine operands; every row has
        /// at least `len` bytes (`len` a multiple of [`VW`]) and inputs
        /// never alias outputs.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
            outs: *const *mut u8,
            ins: *const *const u8,
            k: usize,
            aff: *const u64,
            len: usize,
            accumulate: bool,
        ) {
            // SAFETY: all accesses stay within the caller-guaranteed rows
            // and tables; see the function contract.
            unsafe {
                $( let $op = *outs.add($i); let $ap = aff.add($i * k); )+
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
                        $(
                            let mm = _mm256_set1_epi64x(*$ap.add(i) as i64);
                            $va = _mm256_xor_si256($va, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                            $vb = _mm256_xor_si256($vb, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        )+
                    }
                    $(
                        st::<NT>($op.add(off), $va);
                        st::<NT>($op.add(off + VW), $vb);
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
                        $(
                            let mm = _mm256_set1_epi64x(*$ap.add(i) as i64);
                            $va = _mm256_xor_si256($va, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        )+
                    }
                    $( st::<NT>($op.add(off), $va); )+
                }
            }
        }
    };
}

/// As [`gfni_tile_u2`] but without the 2× unroll (wide tiles: the
/// accumulators alone nearly fill the register file).
macro_rules! gfni_tile_u1 {
    ($name:ident, $( $i:tt : $op:ident $ap:ident $va:ident ),+ ) => {
        /// # Safety
        /// As the `gfni_tile_u2` kernels.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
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
                            _mm256_loadu_si256($op.add(off).cast())
                        } else {
                            _mm256_setzero_si256()
                        };
                    )+
                    for i in 0..k {
                        let x = _mm256_loadu_si256((*ins.add(i)).add(off).cast());
                        $(
                            let mm = _mm256_set1_epi64x(*$ap.add(i) as i64);
                            $va = _mm256_xor_si256($va, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        )+
                    }
                    $( st::<NT>($op.add(off), $va); )+
                    off += VW;
                }
            }
        }
    };
}

gfni_tile_u2!(tile1, 0: o0 p0 a0 b0);
gfni_tile_u2!(tile2, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1);
gfni_tile_u2!(tile3, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1, 2: o2 p2 a2 b2);
gfni_tile_u2!(tile4, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1, 2: o2 p2 a2 b2, 3: o3 p3 a3 b3);
gfni_tile_u2!(tile5, 0: o0 p0 a0 b0, 1: o1 p1 a1 b1, 2: o2 p2 a2 b2, 3: o3 p3 a3 b3,
    4: o4 p4 a4 b4);
gfni_tile_u1!(tile6, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5);
gfni_tile_u1!(tile7, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6);
gfni_tile_u1!(tile8, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6, 7: o7 p7 a7);
gfni_tile_u1!(tile9, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6, 7: o7 p7 a7, 8: o8 p8 a8);
gfni_tile_u1!(tile10, 0: o0 p0 a0, 1: o1 p1 a1, 2: o2 p2 a2, 3: o3 p3 a3, 4: o4 p4 a4,
    5: o5 p5 a5, 6: o6 p6 a6, 7: o7 p7 a7, 8: o8 p8 a8, 9: o9 p9 a9);

/// K-const small-m pass (`m <= KCONST_MAX_M`, `k <= IN_MAJOR_MAX_K`): one
/// tile with the input loop fully unrolled at the padded width `kp`
/// (padding repeats input 0 with all-zero affine operands, which contribute
/// nothing). Unrolling the input loop is worth ~30% on this machine over
/// the dynamic-`k` tiles (hoisted input pointers, no loop-carried pointer
/// chase), and for `m <= 2, k <= 4` the operands additionally stay pinned
/// in registers for the whole block loop (the 4+2 marquee shape).
///
/// # Safety
/// avx2+gfni present; shapes validated; `ins` holds `k` valid input
/// pointers with room for padding up to [`IN_MAJOR_MAX_K`].
#[target_feature(enable = "avx2,gfni")]
unsafe fn kconst_tiles<const NT: bool>(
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
            1..=4 => 4,
            5 | 6 => 6,
            7 | 8 => 8,
            9 | 10 => 10,
            _ => 12,
        };
        for i in k..kp {
            ins.add(i).write(*ins);
        }
        let mut aff = [0u64; KCONST_MAX_M * IN_MAJOR_MAX_K];
        for o in 0..m {
            for i in 0..k {
                aff[o * kp + i] = GFNI_AFFINE[coeffs[o * k + i] as usize];
            }
        }
        let mut outs = [core::ptr::null_mut::<u8>(); KCONST_MAX_M];
        for (slot, out) in outs.iter_mut().zip(outputs.iter_mut()) {
            *slot = out.as_mut_ptr();
        }
        let outs = outs.as_ptr();
        let ins = ins.cast_const();
        let aff = aff.as_ptr();
        match (m, kp) {
            (1, 4) => tile1_k4::<NT>(outs, ins, aff, len, accumulate),
            (1, 6) => tile1_kc6::<NT>(outs, ins, aff, len, accumulate),
            (1, 8) => tile1_kc8::<NT>(outs, ins, aff, len, accumulate),
            (1, 10) => tile1_kc10::<NT>(outs, ins, aff, len, accumulate),
            (1, 12) => tile1_kc12::<NT>(outs, ins, aff, len, accumulate),
            (2, 4) => tile2_k4::<NT>(outs, ins, aff, len, accumulate),
            (2, 6) => tile2_kc6::<NT>(outs, ins, aff, len, accumulate),
            (2, 8) => tile2_kc8::<NT>(outs, ins, aff, len, accumulate),
            (2, 10) => tile2_kc10::<NT>(outs, ins, aff, len, accumulate),
            (2, 12) => tile2_kc12::<NT>(outs, ins, aff, len, accumulate),
            (3, 4) => tile3_kc4::<NT>(outs, ins, aff, len, accumulate),
            (3, 6) => tile3_kc6::<NT>(outs, ins, aff, len, accumulate),
            (3, 8) => tile3_kc8::<NT>(outs, ins, aff, len, accumulate),
            (3, 10) => tile3_kc10::<NT>(outs, ins, aff, len, accumulate),
            (3, 12) => tile3_kc12::<NT>(outs, ins, aff, len, accumulate),
            (4, 4) => tile4_kc4::<NT>(outs, ins, aff, len, accumulate),
            (4, 6) => tile4_kc6::<NT>(outs, ins, aff, len, accumulate),
            (4, 8) => tile4_kc8::<NT>(outs, ins, aff, len, accumulate),
            (4, 10) => tile4_kc10::<NT>(outs, ins, aff, len, accumulate),
            (4, 12) => tile4_kc12::<NT>(outs, ins, aff, len, accumulate),
            _ => unreachable!("kconst_tiles requires m <= 4, k <= 12"),
        }
    }
}

/// Generates a K-const tile kernel: fixed output row count (per macro),
/// input loop fully unrolled over `$kp` pointers, 64-byte main blocks (2×
/// unroll) plus at most one 32-byte block. Entries are `index: in_ptr`.
macro_rules! gfni_tile1_kc {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident ),+ ) => {
        /// # Safety
        /// avx2+gfni present; `outs` holds 1 valid output pointer, `ins`
        /// exactly `$kp` input pointers (padding repeats input 0), `aff` the
        /// `1 × $kp` operand block; rows have at least `len` bytes (`len` a
        /// multiple of [`VW`]); inputs never alias outputs.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
            outs: *const *mut u8,
            ins: *const *const u8,
            aff: *const u64,
            len: usize,
            accumulate: bool,
        ) {
            // SAFETY: see the function contract.
            unsafe {
                let o0 = *outs;
                $( let $p = *ins.add($i); )+
                let mut off = 0usize;
                while off + 2 * VW <= len {
                    let mut va;
                    let mut vb;
                    if accumulate {
                        va = _mm256_loadu_si256(o0.add(off).cast());
                        vb = _mm256_loadu_si256(o0.add(off + VW).cast());
                    } else {
                        va = _mm256_setzero_si256();
                        vb = _mm256_setzero_si256();
                    }
                    $(
                        let xa = _mm256_loadu_si256($p.add(off).cast());
                        let xb = _mm256_loadu_si256($p.add(off + VW).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb = _mm256_xor_si256(vb, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                    )+
                    st::<NT>(o0.add(off), va);
                    st::<NT>(o0.add(off + VW), vb);
                    off += 2 * VW;
                }
                if off < len {
                    let mut va = if accumulate {
                        _mm256_loadu_si256(o0.add(off).cast())
                    } else {
                        _mm256_setzero_si256()
                    };
                    $(
                        let x = _mm256_loadu_si256($p.add(off).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                    )+
                    st::<NT>(o0.add(off), va);
                }
            }
        }
    };
}

/// As [`gfni_tile1_kc`] with 2 output rows (operand rows at strides 0 and
/// `$kp`).
macro_rules! gfni_tile2_kc {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident ),+ ) => {
        /// # Safety
        /// As the `gfni_tile1_kc` kernels, with 2 output pointers and a
        /// `2 × $kp` operand block.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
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
                $( let $p = *ins.add($i); )+
                let mut off = 0usize;
                while off + 2 * VW <= len {
                    let mut va0;
                    let mut vb0;
                    let mut va1;
                    let mut vb1;
                    if accumulate {
                        va0 = _mm256_loadu_si256(o0.add(off).cast());
                        vb0 = _mm256_loadu_si256(o0.add(off + VW).cast());
                        va1 = _mm256_loadu_si256(o1.add(off).cast());
                        vb1 = _mm256_loadu_si256(o1.add(off + VW).cast());
                    } else {
                        va0 = _mm256_setzero_si256();
                        vb0 = _mm256_setzero_si256();
                        va1 = _mm256_setzero_si256();
                        vb1 = _mm256_setzero_si256();
                    }
                    $(
                        let xa = _mm256_loadu_si256($p.add(off).cast());
                        let xb = _mm256_loadu_si256($p.add(off + VW).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb0 = _mm256_xor_si256(vb0, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        let mm = _mm256_set1_epi64x(*aff.add($kp + $i) as i64);
                        va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb1 = _mm256_xor_si256(vb1, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                    )+
                    st::<NT>(o0.add(off), va0);
                    st::<NT>(o0.add(off + VW), vb0);
                    st::<NT>(o1.add(off), va1);
                    st::<NT>(o1.add(off + VW), vb1);
                    off += 2 * VW;
                }
                if off < len {
                    let mut va0;
                    let mut va1;
                    if accumulate {
                        va0 = _mm256_loadu_si256(o0.add(off).cast());
                        va1 = _mm256_loadu_si256(o1.add(off).cast());
                    } else {
                        va0 = _mm256_setzero_si256();
                        va1 = _mm256_setzero_si256();
                    }
                    $(
                        let x = _mm256_loadu_si256($p.add(off).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        let mm = _mm256_set1_epi64x(*aff.add($kp + $i) as i64);
                        va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                    )+
                    st::<NT>(o0.add(off), va0);
                    st::<NT>(o1.add(off), va1);
                }
            }
        }
    };
}

/// As [`gfni_tile1_kc`] with 3 output rows (operand strides 0, `$kp`,
/// `2*$kp`).
macro_rules! gfni_tile3_kc {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident ),+ ) => {
        /// # Safety
        /// As the `gfni_tile1_kc` kernels, with 3 output pointers and a
        /// `3 × $kp` operand block.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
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
                let o2 = *outs.add(2);
                $( let $p = *ins.add($i); )+
                let mut off = 0usize;
                while off + 2 * VW <= len {
                    let mut va0;
                    let mut vb0;
                    let mut va1;
                    let mut vb1;
                    let mut va2;
                    let mut vb2;
                    if accumulate {
                        va0 = _mm256_loadu_si256(o0.add(off).cast());
                        vb0 = _mm256_loadu_si256(o0.add(off + VW).cast());
                        va1 = _mm256_loadu_si256(o1.add(off).cast());
                        vb1 = _mm256_loadu_si256(o1.add(off + VW).cast());
                        va2 = _mm256_loadu_si256(o2.add(off).cast());
                        vb2 = _mm256_loadu_si256(o2.add(off + VW).cast());
                    } else {
                        va0 = _mm256_setzero_si256();
                        vb0 = _mm256_setzero_si256();
                        va1 = _mm256_setzero_si256();
                        vb1 = _mm256_setzero_si256();
                        va2 = _mm256_setzero_si256();
                        vb2 = _mm256_setzero_si256();
                    }
                    $(
                        let xa = _mm256_loadu_si256($p.add(off).cast());
                        let xb = _mm256_loadu_si256($p.add(off + VW).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb0 = _mm256_xor_si256(vb0, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        let mm = _mm256_set1_epi64x(*aff.add($kp + $i) as i64);
                        va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb1 = _mm256_xor_si256(vb1, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        let mm = _mm256_set1_epi64x(*aff.add(2 * $kp + $i) as i64);
                        va2 = _mm256_xor_si256(va2, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb2 = _mm256_xor_si256(vb2, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                    )+
                    st::<NT>(o0.add(off), va0);
                    st::<NT>(o0.add(off + VW), vb0);
                    st::<NT>(o1.add(off), va1);
                    st::<NT>(o1.add(off + VW), vb1);
                    st::<NT>(o2.add(off), va2);
                    st::<NT>(o2.add(off + VW), vb2);
                    off += 2 * VW;
                }
                if off < len {
                    let mut va0;
                    let mut va1;
                    let mut va2;
                    if accumulate {
                        va0 = _mm256_loadu_si256(o0.add(off).cast());
                        va1 = _mm256_loadu_si256(o1.add(off).cast());
                        va2 = _mm256_loadu_si256(o2.add(off).cast());
                    } else {
                        va0 = _mm256_setzero_si256();
                        va1 = _mm256_setzero_si256();
                        va2 = _mm256_setzero_si256();
                    }
                    $(
                        let x = _mm256_loadu_si256($p.add(off).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        let mm = _mm256_set1_epi64x(*aff.add($kp + $i) as i64);
                        va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        let mm = _mm256_set1_epi64x(*aff.add(2 * $kp + $i) as i64);
                        va2 = _mm256_xor_si256(va2, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                    )+
                    st::<NT>(o0.add(off), va0);
                    st::<NT>(o1.add(off), va1);
                    st::<NT>(o2.add(off), va2);
                }
            }
        }
    };
}

/// As [`gfni_tile1_kc`] with 4 output rows (operand strides 0..3 × `$kp`).
macro_rules! gfni_tile4_kc {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident ),+ ) => {
        /// # Safety
        /// As the `gfni_tile1_kc` kernels, with 4 output pointers and a
        /// `4 × $kp` operand block.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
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
                let o2 = *outs.add(2);
                let o3 = *outs.add(3);
                $( let $p = *ins.add($i); )+
                let mut off = 0usize;
                while off + 2 * VW <= len {
                    let mut va0;
                    let mut vb0;
                    let mut va1;
                    let mut vb1;
                    let mut va2;
                    let mut vb2;
                    let mut va3;
                    let mut vb3;
                    if accumulate {
                        va0 = _mm256_loadu_si256(o0.add(off).cast());
                        vb0 = _mm256_loadu_si256(o0.add(off + VW).cast());
                        va1 = _mm256_loadu_si256(o1.add(off).cast());
                        vb1 = _mm256_loadu_si256(o1.add(off + VW).cast());
                        va2 = _mm256_loadu_si256(o2.add(off).cast());
                        vb2 = _mm256_loadu_si256(o2.add(off + VW).cast());
                        va3 = _mm256_loadu_si256(o3.add(off).cast());
                        vb3 = _mm256_loadu_si256(o3.add(off + VW).cast());
                    } else {
                        va0 = _mm256_setzero_si256();
                        vb0 = _mm256_setzero_si256();
                        va1 = _mm256_setzero_si256();
                        vb1 = _mm256_setzero_si256();
                        va2 = _mm256_setzero_si256();
                        vb2 = _mm256_setzero_si256();
                        va3 = _mm256_setzero_si256();
                        vb3 = _mm256_setzero_si256();
                    }
                    $(
                        let xa = _mm256_loadu_si256($p.add(off).cast());
                        let xb = _mm256_loadu_si256($p.add(off + VW).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb0 = _mm256_xor_si256(vb0, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        let mm = _mm256_set1_epi64x(*aff.add($kp + $i) as i64);
                        va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb1 = _mm256_xor_si256(vb1, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        let mm = _mm256_set1_epi64x(*aff.add(2 * $kp + $i) as i64);
                        va2 = _mm256_xor_si256(va2, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb2 = _mm256_xor_si256(vb2, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                        let mm = _mm256_set1_epi64x(*aff.add(3 * $kp + $i) as i64);
                        va3 = _mm256_xor_si256(va3, _mm256_gf2p8affine_epi64_epi8::<0>(xa, mm));
                        vb3 = _mm256_xor_si256(vb3, _mm256_gf2p8affine_epi64_epi8::<0>(xb, mm));
                    )+
                    st::<NT>(o0.add(off), va0);
                    st::<NT>(o0.add(off + VW), vb0);
                    st::<NT>(o1.add(off), va1);
                    st::<NT>(o1.add(off + VW), vb1);
                    st::<NT>(o2.add(off), va2);
                    st::<NT>(o2.add(off + VW), vb2);
                    st::<NT>(o3.add(off), va3);
                    st::<NT>(o3.add(off + VW), vb3);
                    off += 2 * VW;
                }
                if off < len {
                    let mut va0;
                    let mut va1;
                    let mut va2;
                    let mut va3;
                    if accumulate {
                        va0 = _mm256_loadu_si256(o0.add(off).cast());
                        va1 = _mm256_loadu_si256(o1.add(off).cast());
                        va2 = _mm256_loadu_si256(o2.add(off).cast());
                        va3 = _mm256_loadu_si256(o3.add(off).cast());
                    } else {
                        va0 = _mm256_setzero_si256();
                        va1 = _mm256_setzero_si256();
                        va2 = _mm256_setzero_si256();
                        va3 = _mm256_setzero_si256();
                    }
                    $(
                        let x = _mm256_loadu_si256($p.add(off).cast());
                        let mm = _mm256_set1_epi64x(*aff.add($i) as i64);
                        va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        let mm = _mm256_set1_epi64x(*aff.add($kp + $i) as i64);
                        va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        let mm = _mm256_set1_epi64x(*aff.add(2 * $kp + $i) as i64);
                        va2 = _mm256_xor_si256(va2, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                        let mm = _mm256_set1_epi64x(*aff.add(3 * $kp + $i) as i64);
                        va3 = _mm256_xor_si256(va3, _mm256_gf2p8affine_epi64_epi8::<0>(x, mm));
                    )+
                    st::<NT>(o0.add(off), va0);
                    st::<NT>(o1.add(off), va1);
                    st::<NT>(o2.add(off), va2);
                    st::<NT>(o3.add(off), va3);
                }
            }
        }
    };
}

// The (m, kp) grid below exists for measured reasons on the gate configs
// (Arrow Lake reference box):
// - tile1_k4/tile2_k4 (in the marquee section): 4+2 encode, its 1-2-output
//   reconstructs, and 4-input verify — the fully hoisted shape that holds
//   the 4KB rows at ~150ns.
// - tile4_kc10: 10+4@1MB encode — input-unrolling took the row from ~296µs
//   (dynamic-k tile4) to ~216µs, the margin that beats the 289µs gate.
// - tile2_kc10 / tile1_kc10: the 10+m reconstruct (10+4 and 10+30 lose
//   1 data + 1 parity -> 2 outputs over 10 inputs) and 10-input verify.
// The remaining kp∈{6,8,12} and m∈{3,4} corners keep the padded-width
// ladder complete for arbitrary user configs (k<=12, m<=4); they are
// differential-tested but carried by no gate — Phase 5 may trim unused
// corners if binary size ever matters.
gfni_tile1_kc!(tile1_kc6, 6, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5);
gfni_tile1_kc!(tile1_kc8, 8, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7);
gfni_tile1_kc!(tile1_kc10, 10, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9);
gfni_tile1_kc!(tile1_kc12, 12, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9, 10: p10, 11: p11);
gfni_tile2_kc!(tile2_kc6, 6, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5);
gfni_tile2_kc!(tile2_kc8, 8, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7);
gfni_tile2_kc!(tile2_kc10, 10, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9);
gfni_tile2_kc!(tile2_kc12, 12, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9, 10: p10, 11: p11);
gfni_tile3_kc!(tile3_kc4, 4, 0: p0, 1: p1, 2: p2, 3: p3);
gfni_tile3_kc!(tile3_kc6, 6, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5);
gfni_tile3_kc!(tile3_kc8, 8, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7);
gfni_tile3_kc!(tile3_kc10, 10, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9);
gfni_tile3_kc!(tile3_kc12, 12, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9, 10: p10, 11: p11);
gfni_tile4_kc!(tile4_kc4, 4, 0: p0, 1: p1, 2: p2, 3: p3);
gfni_tile4_kc!(tile4_kc6, 6, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5);
gfni_tile4_kc!(tile4_kc8, 8, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7);
gfni_tile4_kc!(tile4_kc10, 10, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9);
gfni_tile4_kc!(tile4_kc12, 12, 0: p0, 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7,
    8: p8, 9: p9, 10: p10, 11: p11);

/// Output-major pass for `k > IN_MAJOR_MAX_K`: consecutive tiles of up to
/// [`MAX_TILE`] output rows, each doing one full (dynamic-`k`) pass over
/// the inputs.
///
/// # Safety
/// avx2+gfni present; shapes validated; `ins` holds `k` valid input
/// pointers.
#[target_feature(enable = "avx2,gfni")]
unsafe fn out_major<const NT: bool>(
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
        let ins = ins.cast_const();
        let mut o0 = 0usize;
        while o0 < m {
            let t = (m - o0).min(MAX_TILE);
            // Affine operands for this tile, row-major t × k; only the
            // first t*k entries are written and read.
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
                1 => tile1::<NT>(outs, ins, k, aff, len, accumulate),
                2 => tile2::<NT>(outs, ins, k, aff, len, accumulate),
                3 => tile3::<NT>(outs, ins, k, aff, len, accumulate),
                4 => tile4::<NT>(outs, ins, k, aff, len, accumulate),
                5 => tile5::<NT>(outs, ins, k, aff, len, accumulate),
                6 => tile6::<NT>(outs, ins, k, aff, len, accumulate),
                7 => tile7::<NT>(outs, ins, k, aff, len, accumulate),
                8 => tile8::<NT>(outs, ins, k, aff, len, accumulate),
                9 => tile9::<NT>(outs, ins, k, aff, len, accumulate),
                _ => tile10::<NT>(outs, ins, k, aff, len, accumulate),
            }
            o0 += t;
        }
    }
}

/// Fully hoisted 1-output × 4-input tile: 4 affine operands pinned in
/// registers, 64-byte blocks.
///
/// # Safety
/// As [`tile2_k4`], with a single output row.
#[target_feature(enable = "avx2,gfni")]
unsafe fn tile1_k4<const NT: bool>(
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
        let m0 = _mm256_set1_epi64x(*aff as i64);
        let m1 = _mm256_set1_epi64x(*aff.add(1) as i64);
        let m2 = _mm256_set1_epi64x(*aff.add(2) as i64);
        let m3 = _mm256_set1_epi64x(*aff.add(3) as i64);
        let mut off = 0usize;
        while off + 2 * VW <= len {
            let mut va;
            let mut vb;
            if accumulate {
                va = _mm256_loadu_si256(o0.add(off).cast());
                vb = _mm256_loadu_si256(o0.add(off + VW).cast());
            } else {
                va = _mm256_setzero_si256();
                vb = _mm256_setzero_si256();
            }
            let xa = _mm256_loadu_si256(p0.add(off).cast());
            let xb = _mm256_loadu_si256(p0.add(off + VW).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m0));
            vb = _mm256_xor_si256(vb, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m0));
            let xa = _mm256_loadu_si256(p1.add(off).cast());
            let xb = _mm256_loadu_si256(p1.add(off + VW).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m1));
            vb = _mm256_xor_si256(vb, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m1));
            let xa = _mm256_loadu_si256(p2.add(off).cast());
            let xb = _mm256_loadu_si256(p2.add(off + VW).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m2));
            vb = _mm256_xor_si256(vb, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m2));
            let xa = _mm256_loadu_si256(p3.add(off).cast());
            let xb = _mm256_loadu_si256(p3.add(off + VW).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m3));
            vb = _mm256_xor_si256(vb, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m3));
            st::<NT>(o0.add(off), va);
            st::<NT>(o0.add(off + VW), vb);
            off += 2 * VW;
        }
        if off < len {
            let mut va = if accumulate {
                _mm256_loadu_si256(o0.add(off).cast())
            } else {
                _mm256_setzero_si256()
            };
            let x0 = _mm256_loadu_si256(p0.add(off).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(x0, m0));
            let x1 = _mm256_loadu_si256(p1.add(off).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(x1, m1));
            let x2 = _mm256_loadu_si256(p2.add(off).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(x2, m2));
            let x3 = _mm256_loadu_si256(p3.add(off).cast());
            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>(x3, m3));
            st::<NT>(o0.add(off), va);
        }
    }
}

/// Fully hoisted 2-output × 4-input tile (the 4+2 marquee shape): all 8
/// affine operands pinned in registers across the block loop, 64-byte
/// blocks.
///
/// # Safety
/// avx2+gfni present; `outs` holds 2 valid distinct output pointers, `ins`
/// exactly 4 input pointers (padding slots repeat input 0), `aff` the 2×4
/// operand block (stride 4); rows have at least `len` bytes; inputs never
/// alias outputs.
#[target_feature(enable = "avx2,gfni")]
unsafe fn tile2_k4<const NT: bool>(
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
        let m00 = _mm256_set1_epi64x(*aff as i64);
        let m01 = _mm256_set1_epi64x(*aff.add(1) as i64);
        let m02 = _mm256_set1_epi64x(*aff.add(2) as i64);
        let m03 = _mm256_set1_epi64x(*aff.add(3) as i64);
        let m10 = _mm256_set1_epi64x(*aff.add(4) as i64);
        let m11 = _mm256_set1_epi64x(*aff.add(5) as i64);
        let m12 = _mm256_set1_epi64x(*aff.add(6) as i64);
        let m13 = _mm256_set1_epi64x(*aff.add(7) as i64);
        let mut off = 0usize;
        while off + 2 * VW <= len {
            let mut va0;
            let mut vb0;
            let mut va1;
            let mut vb1;
            if accumulate {
                va0 = _mm256_loadu_si256(o0.add(off).cast());
                vb0 = _mm256_loadu_si256(o0.add(off + VW).cast());
                va1 = _mm256_loadu_si256(o1.add(off).cast());
                vb1 = _mm256_loadu_si256(o1.add(off + VW).cast());
            } else {
                va0 = _mm256_setzero_si256();
                vb0 = _mm256_setzero_si256();
                va1 = _mm256_setzero_si256();
                vb1 = _mm256_setzero_si256();
            }
            let xa = _mm256_loadu_si256(p0.add(off).cast());
            let xb = _mm256_loadu_si256(p0.add(off + VW).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m00));
            vb0 = _mm256_xor_si256(vb0, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m00));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m10));
            vb1 = _mm256_xor_si256(vb1, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m10));
            let xa = _mm256_loadu_si256(p1.add(off).cast());
            let xb = _mm256_loadu_si256(p1.add(off + VW).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m01));
            vb0 = _mm256_xor_si256(vb0, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m01));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m11));
            vb1 = _mm256_xor_si256(vb1, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m11));
            let xa = _mm256_loadu_si256(p2.add(off).cast());
            let xb = _mm256_loadu_si256(p2.add(off + VW).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m02));
            vb0 = _mm256_xor_si256(vb0, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m02));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m12));
            vb1 = _mm256_xor_si256(vb1, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m12));
            let xa = _mm256_loadu_si256(p3.add(off).cast());
            let xb = _mm256_loadu_si256(p3.add(off + VW).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m03));
            vb0 = _mm256_xor_si256(vb0, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m03));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(xa, m13));
            vb1 = _mm256_xor_si256(vb1, _mm256_gf2p8affine_epi64_epi8::<0>(xb, m13));
            st::<NT>(o0.add(off), va0);
            st::<NT>(o0.add(off + VW), vb0);
            st::<NT>(o1.add(off), va1);
            st::<NT>(o1.add(off + VW), vb1);
            off += 2 * VW;
        }
        if off < len {
            let mut va0;
            let mut va1;
            if accumulate {
                va0 = _mm256_loadu_si256(o0.add(off).cast());
                va1 = _mm256_loadu_si256(o1.add(off).cast());
            } else {
                va0 = _mm256_setzero_si256();
                va1 = _mm256_setzero_si256();
            }
            let x0 = _mm256_loadu_si256(p0.add(off).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(x0, m00));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(x0, m10));
            let x1 = _mm256_loadu_si256(p1.add(off).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(x1, m01));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(x1, m11));
            let x2 = _mm256_loadu_si256(p2.add(off).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(x2, m02));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(x2, m12));
            let x3 = _mm256_loadu_si256(p3.add(off).cast());
            va0 = _mm256_xor_si256(va0, _mm256_gf2p8affine_epi64_epi8::<0>(x3, m03));
            va1 = _mm256_xor_si256(va1, _mm256_gf2p8affine_epi64_epi8::<0>(x3, m13));
            st::<NT>(o0.add(off), va0);
            st::<NT>(o1.add(off), va1);
        }
    }
}

/// Generates an input-major kernel: `$kp` inputs pinned in registers (2×
/// unroll), all output rows streamed per position block. Entries are
/// `index: in_ptr vecA vecB` idents.
macro_rules! gfni_in_major_u2 {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident $xa:ident $xb:ident ),+ ) => {
        /// # Safety
        /// avx2+gfni present; `outs` points at `n_out` valid distinct output
        /// pointers, `ins` at `$kp` input pointers (padding slots repeat
        /// input 0), `aff` at the row-major `n_out × $kp` operand block;
        /// every row has at least `len` bytes (`len` a multiple of [`VW`])
        /// and inputs never alias outputs.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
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
                        let $xa = _mm256_loadu_si256($p.add(off).cast());
                        let $xb = _mm256_loadu_si256($p.add(off + VW).cast());
                    )+
                    for o in 0..n_out {
                        let op = (*outs.add(o)).add(off);
                        let ap = aff.add(o * $kp);
                        let mut va;
                        let mut vb;
                        if accumulate {
                            va = _mm256_loadu_si256(op.cast());
                            vb = _mm256_loadu_si256(op.add(VW).cast());
                        } else {
                            va = _mm256_setzero_si256();
                            vb = _mm256_setzero_si256();
                        }
                        $(
                            let mm = _mm256_set1_epi64x(*ap.add($i) as i64);
                            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>($xa, mm));
                            vb = _mm256_xor_si256(vb, _mm256_gf2p8affine_epi64_epi8::<0>($xb, mm));
                        )+
                        st::<NT>(op, va);
                        st::<NT>(op.add(VW), vb);
                    }
                    off += 2 * VW;
                }
                if off < len {
                    $( let $xa = _mm256_loadu_si256($p.add(off).cast()); )+
                    for o in 0..n_out {
                        let op = (*outs.add(o)).add(off);
                        let ap = aff.add(o * $kp);
                        let mut va = if accumulate {
                            _mm256_loadu_si256(op.cast())
                        } else {
                            _mm256_setzero_si256()
                        };
                        $(
                            let mm = _mm256_set1_epi64x(*ap.add($i) as i64);
                            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>($xa, mm));
                        )+
                        st::<NT>(op, va);
                    }
                }
            }
        }
    };
}

/// As [`gfni_in_major_u2`] without the unroll (larger `$kp`: the pinned
/// input vectors alone nearly fill the register file).
macro_rules! gfni_in_major_u1 {
    ($name:ident, $kp:tt, $( $i:tt : $p:ident $xa:ident ),+ ) => {
        /// # Safety
        /// As the `gfni_in_major_u2` kernels.
        #[target_feature(enable = "avx2,gfni")]
        unsafe fn $name<const NT: bool>(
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
                    $( let $xa = _mm256_loadu_si256($p.add(off).cast()); )+
                    for o in 0..n_out {
                        let op = (*outs.add(o)).add(off);
                        let ap = aff.add(o * $kp);
                        let mut va = if accumulate {
                            _mm256_loadu_si256(op.cast())
                        } else {
                            _mm256_setzero_si256()
                        };
                        $(
                            let mm = _mm256_set1_epi64x(*ap.add($i) as i64);
                            va = _mm256_xor_si256(va, _mm256_gf2p8affine_epi64_epi8::<0>($xa, mm));
                        )+
                        st::<NT>(op, va);
                    }
                    off += VW;
                }
            }
        }
    };
}

gfni_in_major_u2!(in_major_k2, 2, 0: p0 x0a x0b, 1: p1 x1a x1b);
gfni_in_major_u2!(in_major_k4, 4, 0: p0 x0a x0b, 1: p1 x1a x1b, 2: p2 x2a x2b, 3: p3 x3a x3b);
gfni_in_major_u2!(in_major_k6, 6, 0: p0 x0a x0b, 1: p1 x1a x1b, 2: p2 x2a x2b, 3: p3 x3a x3b,
    4: p4 x4a x4b, 5: p5 x5a x5b);
gfni_in_major_u1!(in_major_k8, 8, 0: p0 x0, 1: p1 x1, 2: p2 x2, 3: p3 x3, 4: p4 x4, 5: p5 x5,
    6: p6 x6, 7: p7 x7);
gfni_in_major_u1!(in_major_k10, 10, 0: p0 x0, 1: p1 x1, 2: p2 x2, 3: p3 x3, 4: p4 x4, 5: p5 x5,
    6: p6 x6, 7: p7 x7, 8: p8 x8, 9: p9 x9);
gfni_in_major_u1!(in_major_k12, 12, 0: p0 x0, 1: p1 x1, 2: p2 x2, 3: p3 x3, 4: p4 x4, 5: p5 x5,
    6: p6 x6, 7: p7 x7, 8: p8 x8, 9: p9 x9, 10: p10 x10, 11: p11 x11);

/// Input-major pass (`m > MAX_TILE`, `k <= IN_MAJOR_MAX_K`): inputs pinned
/// in registers, outputs streamed in chunks of [`IN_MAJOR_CHUNK`] rows (the
/// chunk's operands live in one small stack block).
///
/// # Safety
/// avx2+gfni present; shapes validated; `ins` holds `k` valid input
/// pointers with room for padding up to [`IN_MAJOR_MAX_K`].
#[target_feature(enable = "avx2,gfni")]
unsafe fn in_major<const NT: bool>(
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
        // Pad the input list to the fixed specialization width with copies
        // of input 0 carrying all-zero affine operands.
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
                2 => in_major_k2::<NT>(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                4 => in_major_k4::<NT>(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                6 => in_major_k6::<NT>(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                8 => in_major_k8::<NT>(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                10 => in_major_k10::<NT>(outs, chunk, ins, aff.as_ptr(), len, accumulate),
                _ => in_major_k12::<NT>(outs, chunk, ins, aff.as_ptr(), len, accumulate),
            }
            o0 += chunk;
        }
    }
}
