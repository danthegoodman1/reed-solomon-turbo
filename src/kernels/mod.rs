//! Kernel levels and dispatch: the one row operation every codeword path
//! routes through, at each SIMD level this crate implements.
//!
//! A [`KernelKind`] is chosen once at `ReedSolomon` construction (runtime
//! feature detection, with the `RS_TURBO_FORCE` testing override) and stored
//! in the codec; every call then statically dispatches through one `match`.
//!
//! `unsafe` is confined to the SIMD submodules in this directory. Every
//! level's entry point shares the same contract as [`scalar::mul_add_rows`]
//! and additionally requires (documented per function) that the level's CPU
//! features are present — which the two construction paths
//! (`KernelKind::select` and `ReedSolomon::new_with_kernel`) verify before a
//! `KernelKind` can ever be stored in a codec.

mod fft;
pub(crate) mod scalar;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_gfni;
#[cfg(target_arch = "x86_64")]
mod avx512_gfni;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod ssse3;

/// Maximum rows (inputs or outputs) a kernel call can see: `k + m <= 256`.
pub(crate) const MAX_ROWS: usize = 256;

/// Working-set budget (bytes, all rows together) of one position strip when
/// an operation reads its rows more than once. Sized to fit a core's L2
/// (3 MiB per P-core and 1 MiB per E-core share on the reference box), so the
/// re-reads hit L2 instead of DRAM.
const STRIP_WS: usize = 1 << 20;

/// Floor for the strip length, keeping per-strip call overhead negligible at
/// extreme row counts (256 rows × 8 KiB = 2 MiB still roughly honors the L2
/// budget).
const STRIP_MIN: usize = 8 << 10;

/// Strip length for `rows` total rows under a working-set `budget`: the
/// largest 64-byte multiple whose all-rows footprint honors it, floored at
/// [`STRIP_MIN`].
#[inline]
fn strip_len_ws(rows: usize, budget: usize) -> usize {
    ((budget / rows.max(1)).max(STRIP_MIN)) & !63
}

/// [`strip_len_ws`] at the L2 budget [`STRIP_WS`].
#[inline]
fn strip_len(rows: usize) -> usize {
    strip_len_ws(rows, STRIP_WS)
}

/// Aligns the calling function's stack frame for vectors of type `V`.
///
/// Call it first in any kernel that holds more vectors than there are
/// registers. The compiler keeps the rest on the stack, in slots only 16-byte
/// aligned unless the frame holds an aligned local. Where the frame crosses a
/// page, such a slot can straddle the boundary, and every pass of the hot loop
/// then pays for page-split loads and stores: up to 2.3x on whole operations,
/// at 3-6% of stack positions. Aligned slots never straddle.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn align_frame<V>() {
    core::hint::black_box(&mut core::mem::MaybeUninit::<V>::uninit());
}

/// Selectable kernel implementation level.
///
/// Not part of the supported public API (hence `#[doc(hidden)]`; may change
/// in any release): exposed so tests and benchmarks can force levels
/// programmatically via
/// [`ReedSolomon::new_with_kernel`](crate::ReedSolomon::new_with_kernel)
/// without racing on the `RS_TURBO_FORCE` environment variable.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelKind {
    /// Portable table-driven scalar kernel; works everywhere.
    Scalar,
    /// 128-bit `pshufb` low/high-nibble kernel (x86-64).
    Ssse3,
    /// 256-bit `pshufb` low/high-nibble kernel (x86-64).
    Avx2,
    /// 256-bit `gf2p8affineqb` kernel (x86-64, AVX2+GFNI).
    Avx2Gfni,
    /// 512-bit `gf2p8affineqb` kernel with AVX-512BW masked tails
    /// (x86-64, AVX-512F+AVX-512BW+GFNI).
    Avx512Gfni,
    /// 128-bit `vqtbl1q_u8` low/high-nibble kernel (aarch64 NEON).
    Neon,
}

impl KernelKind {
    /// Environment variable read by `ReedSolomon::new` to force a level.
    pub(crate) const FORCE_ENV: &'static str = "RS_TURBO_FORCE";

    /// Whether this level can run on the current CPU.
    ///
    /// Always true for `Scalar`. On aarch64, `Neon` needs no runtime
    /// detection: NEON (AdvSIMD) is part of the architectural baseline of
    /// every supported aarch64 target (`aarch64-unknown-linux-{gnu,musl}`,
    /// `aarch64-apple-darwin`); the compile-time feature check is a
    /// defensive guard for hypothetical no-NEON aarch64 targets (see
    /// `neon.rs`). Under Miri the detection macros are unavailable and the
    /// SIMD kernels cannot run, so every SIMD level reports unsupported and
    /// construction falls back to `Scalar`. Cross-architecture levels
    /// always report unsupported.
    pub fn supported(self) -> bool {
        match self {
            KernelKind::Scalar => true,
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            KernelKind::Ssse3 => std::arch::is_x86_feature_detected!("ssse3"),
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            KernelKind::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            KernelKind::Avx2Gfni => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("gfni")
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            KernelKind::Avx512Gfni => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("gfni")
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            KernelKind::Neon => cfg!(target_feature = "neon"),
            // Levels of other architectures, and every SIMD level under
            // Miri. (At least one enum variant always lands here — the
            // x86-64 and aarch64 arms are never compiled in together — so
            // this arm is reachable in every configuration.)
            _ => false,
        }
    }

    /// The best level available on this CPU. The candidate list is in
    /// escalation order per architecture; cross-architecture entries report
    /// unsupported and are skipped, so one list serves every target.
    pub(crate) fn best() -> Self {
        for kind in [
            KernelKind::Avx512Gfni,
            KernelKind::Avx2Gfni,
            KernelKind::Avx2,
            KernelKind::Ssse3,
            KernelKind::Neon,
        ] {
            if kind.supported() {
                return kind;
            }
        }
        KernelKind::Scalar
    }

    /// Maps a `RS_TURBO_FORCE` value to a level; panics on unknown values.
    /// (Forcing a level the running CPU cannot execute — e.g. `neon` on
    /// x86-64, or `avx512` on a non-AVX-512 part — panics in
    /// [`select`](Self::select) via the `supported()` assertion.)
    fn from_force(value: &str) -> Self {
        match value {
            "scalar" => KernelKind::Scalar,
            "ssse3" => KernelKind::Ssse3,
            "avx2" => KernelKind::Avx2,
            "gfni" => KernelKind::Avx2Gfni,
            "avx512" => KernelKind::Avx512Gfni,
            "neon" => KernelKind::Neon,
            other => panic!(
                "RS_TURBO_FORCE={other:?} is not a recognized kernel level \
                 (expected one of: scalar, ssse3, avx2, gfni, avx512, neon)"
            ),
        }
    }

    /// The level `ReedSolomon::new` uses: the `RS_TURBO_FORCE` level if the
    /// variable is set (panicking when unknown or unsupported), else the
    /// best available one.
    pub(crate) fn select() -> Self {
        match std::env::var(Self::FORCE_ENV) {
            Ok(value) => {
                let kind = Self::from_force(&value);
                assert!(
                    kind.supported(),
                    "RS_TURBO_FORCE={value} requests the {kind:?} kernel, \
                     but this CPU does not support it"
                );
                kind
            }
            Err(std::env::VarError::NotPresent) => Self::best(),
            Err(std::env::VarError::NotUnicode(raw)) => {
                panic!("RS_TURBO_FORCE has a non-unicode value {raw:?}")
            }
        }
    }

    /// The shared row operation at this level; contract and shape semantics
    /// exactly as [`scalar::mul_add_rows`]. Panics if the shapes disagree
    /// or if either row count exceeds [`MAX_ROWS`] (the SIMD levels size
    /// their pointer tables to that bound; checking here keeps the panic
    /// uniform across every level, scalar included).
    #[inline] // thin forwarder on the 4 KB hot-cache path (PLAN.md 5A)
    pub(crate) fn mul_add_rows(
        self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
    ) {
        self.mul_add_rows_span(outputs, inputs, coeffs, accumulate, None);
    }

    /// [`mul_add_rows`](Self::mul_add_rows) with an explicit working-set
    /// hint for store-flavor heuristics. `total_ws` is the byte volume
    /// `(inputs + outputs) × len` of the **whole logical operation** when
    /// this call covers only one chunk of a byte-range-split parallel
    /// operation (`None` means "this call is the whole operation").
    /// Cache-payoff decisions (the AVX2+GFNI non-temporal-store threshold)
    /// depend on whether the *operation's* working set fits in cache, not
    /// the chunk's — splitting 16 MB shards across 24 threads must not
    /// silently fall back to regular stores (measured on the reference
    /// box; see `avx2_gfni::NT_TOTAL_MIN`).
    ///
    /// Internal invariant making the SIMD dispatch sound: a `KernelKind` is
    /// only ever stored in a codec after `supported()` returned true
    /// (`select()` asserts it for the env override, `new_with_kernel`
    /// asserts it for the programmatic one, `best()` returns only detected
    /// levels), and every internal caller passes a codec-stored kind.
    #[inline] // level match + per-level call; inlining removes one hop of
    // call/spill overhead from the nanosecond-scale 4 KB rows (PLAN.md 5A)
    pub(crate) fn mul_add_rows_span(
        self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
        total_ws: Option<usize>,
    ) {
        assert!(
            outputs.len() <= MAX_ROWS && inputs.len() <= MAX_ROWS,
            "kernel row operation supports at most {MAX_ROWS} input rows and {MAX_ROWS} \
             output rows"
        );
        let len = outputs.first().map_or(0, |o| o.len());
        if outputs.len() > self.outputs_per_pass(inputs.len())
            && len > strip_len(inputs.len() + outputs.len())
        {
            self.mul_add_rows_strips(outputs, inputs, coeffs, accumulate, total_ws);
        } else {
            self.mul_add_rows_level(outputs, inputs, coeffs, accumulate, total_ws);
        }
    }

    /// Output rows this level computes per pass over `inputs` input rows: its
    /// widest output tile. An operation with more outputs than this reads
    /// every input again.
    #[inline]
    fn outputs_per_pass(self, inputs: usize) -> usize {
        match self {
            KernelKind::Avx2Gfni | KernelKind::Avx512Gfni => {
                if inputs <= 12 {
                    32
                } else {
                    10
                }
            }
            KernelKind::Ssse3 | KernelKind::Avx2 | KernelKind::Neon => 4,
            KernelKind::Scalar => 1,
        }
    }

    /// Runs a multi-pass row operation one L2-sized position strip at a time,
    /// so DRAM supplies each input once however many passes the level makes.
    /// Positions are independent, so the bytes match the unsplit call.
    #[inline(never)] // keeps the row tables off the small-shard path's frame
    fn mul_add_rows_strips(
        self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
        total_ws: Option<usize>,
    ) {
        let rows = inputs.len() + outputs.len();
        let len = outputs[0].len();
        assert!(
            outputs.iter().all(|o| o.len() == len) && inputs.iter().all(|i| i.len() == len),
            "all input and output rows must share one length"
        );
        let total_ws = total_ws.or(Some(rows * len));
        let strip = strip_len(rows);
        let mut from = 0;
        while from < len {
            let to = len.min(from + strip);
            let mut strip_in: RowVec<&[u8]> = RowVec::new();
            for row in inputs {
                strip_in.push(&row[from..to]);
            }
            let mut strip_out: RowVec<&mut [u8]> = RowVec::new();
            for row in outputs.iter_mut() {
                strip_out.push(&mut row[from..to]);
            }
            self.mul_add_rows_level(
                strip_out.as_mut_slice(),
                strip_in.as_slice(),
                coeffs,
                accumulate,
                total_ws,
            );
            from = to;
        }
    }

    /// One kernel call at this level.
    #[allow(unsafe_code)] // the one place kernel levels are invoked
    #[inline] // see mul_add_rows_span
    fn mul_add_rows_level(
        self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
        total_ws: Option<usize>,
    ) {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = total_ws; // store-flavor heuristics are x86-only: aarch64
        // has no non-temporal stores, so the NEON level ignores the hint
        // (documented in neon.rs).
        match self {
            KernelKind::Scalar => scalar::mul_add_rows(outputs, inputs, coeffs, accumulate),
            // SAFETY (each arm): `self` came from a codec, so `supported()`
            // was verified at construction — the level's target features are
            // present. Slice shape validation is done by the callee.
            #[cfg(target_arch = "x86_64")]
            KernelKind::Ssse3 => unsafe {
                ssse3::mul_add_rows(outputs, inputs, coeffs, accumulate)
            },
            #[cfg(target_arch = "x86_64")]
            KernelKind::Avx2 => unsafe { avx2::mul_add_rows(outputs, inputs, coeffs, accumulate) },
            #[cfg(target_arch = "x86_64")]
            KernelKind::Avx2Gfni => unsafe {
                avx2_gfni::mul_add_rows(outputs, inputs, coeffs, accumulate, total_ws)
            },
            #[cfg(target_arch = "x86_64")]
            KernelKind::Avx512Gfni => unsafe {
                avx512_gfni::mul_add_rows(outputs, inputs, coeffs, accumulate)
            },
            #[cfg(target_arch = "aarch64")]
            KernelKind::Neon => unsafe { neon::mul_add_rows(outputs, inputs, coeffs, accumulate) },
            // Cross-architecture levels: a codec can only store a level that
            // passed `supported()` on this CPU, so this arm never executes.
            // (It is a reachable *pattern* in every configuration — the
            // x86-64 and aarch64 arms are never compiled in together.)
            _ => unreachable!("kernel level not supported on this target"),
        }
    }
}

/// Per-codec cached encode plan (PLAN.md 5A — per-encoder cached row
/// plans, zero per-call setup): the encode coefficient block is fixed at
/// construction, so kernel families whose per-call operand preparation is
/// measurable on the nanosecond-scale hot-cache rows cache the prepared
/// form here. `Generic` means "no cached form; use the ordinary entry" —
/// the only family that currently pays enough per-call setup to matter is
/// AVX2+GFNI on its marquee shapes (`parity <= 2`, `data <= 4`).
#[derive(Debug)]
pub(crate) enum EncPlan {
    Generic,
    #[cfg(target_arch = "x86_64")]
    GfniMarquee(avx2_gfni::MarqueePlan),
}

impl KernelKind {
    /// Builds the cached encode plan for an `m × k` encode coefficient
    /// block under this kernel level.
    pub(crate) fn encode_plan(self, coeffs: &[u8], k: usize, m: usize) -> EncPlan {
        #[cfg(target_arch = "x86_64")]
        if self == KernelKind::Avx2Gfni
            && let Some(plan) = avx2_gfni::marquee_plan(coeffs, k, m)
        {
            return EncPlan::GfniMarquee(plan);
        }
        let _ = (coeffs, k, m);
        EncPlan::Generic
    }

    /// Encode-shaped row operation (`accumulate = false`, whole-operation
    /// working set) taking the codec's cached [`EncPlan`]; behaviorally
    /// identical to [`mul_add_rows`](Self::mul_add_rows) with the same
    /// arguments (asserted by the differential suites, which route every
    /// level's encode through here via the public API).
    #[inline]
    #[allow(unsafe_code)] // same feature invariant as mul_add_rows_span
    pub(crate) fn mul_add_rows_encode(
        self,
        plan: &EncPlan,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
    ) {
        match plan {
            // SAFETY: a `GfniMarquee` plan is only ever built for
            // `KernelKind::Avx2Gfni` (see `encode_plan`), and a stored
            // kind was verified supported at construction; the plan was
            // built from this codec's coefficient block.
            #[cfg(target_arch = "x86_64")]
            EncPlan::GfniMarquee(mp) => unsafe {
                avx2_gfni::encode_marquee(mp, outputs, inputs, coeffs)
            },
            EncPlan::Generic => self.mul_add_rows_span(outputs, inputs, coeffs, false, None),
        }
    }
}

/// Validates the kernel shape contract (used by every SIMD entry before any
/// raw pointer is formed) and returns the common row length. Panics on
/// violation, so a buggy internal caller fails loudly instead of unsoundly.
/// The [`MAX_ROWS`] bounds are load-bearing: the SIMD entries gather row
/// pointers into `MAX_ROWS`-sized stack tables, so an over-long row list
/// must never get past this point.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn assert_shapes(outputs: &[&mut [u8]], inputs: &[&[u8]], coeffs: &[u8]) -> usize {
    assert!(
        outputs.len() <= MAX_ROWS && inputs.len() <= MAX_ROWS,
        "kernel row operation supports at most {MAX_ROWS} input rows and {MAX_ROWS} output rows"
    );
    assert_eq!(
        coeffs.len(),
        outputs.len() * inputs.len(),
        "coefficient block must be outputs.len() x inputs.len()"
    );
    let len = outputs[0].len();
    assert!(
        outputs.iter().all(|o| o.len() == len) && inputs.iter().all(|i| i.len() == len),
        "all input and output rows must share one length"
    );
    len
}

/// Runs the scalar kernel over the byte range `from..` of every row — the
/// shared arbitrary-length tail behind the vector main loops.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn scalar_tail(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    from: usize,
) {
    let to = outputs[0].len();
    scalar_range(outputs, inputs, coeffs, accumulate, from, to);
}

/// Runs the scalar kernel over the byte range `from..to` of every row (the
/// vector kernels' head/tail escape hatch for unaligned or short spans).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn scalar_range(
    outputs: &mut [&mut [u8]],
    inputs: &[&[u8]],
    coeffs: &[u8],
    accumulate: bool,
    from: usize,
    to: usize,
) {
    let mut tin: RowVec<&[u8]> = RowVec::new();
    for inp in inputs {
        tin.push(&inp[from..to]);
    }
    let mut tout: RowVec<&mut [u8]> = RowVec::new();
    for out in outputs.iter_mut() {
        tout.push(&mut out[from..to]);
    }
    scalar::mul_add_rows(tout.as_mut_slice(), tin.as_slice(), coeffs, accumulate);
}

/// Fixed-capacity ([`MAX_ROWS`]), allocation-free vector of row references
/// for gathering kernel arguments on hot paths without initializing (and
/// paying for) a full 256-entry array per call.
///
/// Intended for reference element types only: dropping a `RowVec` never
/// drops its elements (references have nothing to drop).
pub(crate) struct RowVec<T> {
    rows: [core::mem::MaybeUninit<T>; MAX_ROWS],
    len: usize,
}

#[allow(unsafe_code)] // uninitialized-prefix pattern; kernels module owns unsafe
impl<T> RowVec<T> {
    pub(crate) fn new() -> Self {
        RowVec {
            rows: [const { core::mem::MaybeUninit::uninit() }; MAX_ROWS],
            len: 0,
        }
    }

    /// Appends a row. Panics if the [`MAX_ROWS`] capacity is exceeded.
    #[inline]
    pub(crate) fn push(&mut self, row: T) {
        self.rows[self.len].write(row);
        self.len += 1;
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: `rows[..len]` were initialized by `push`.
        unsafe { core::slice::from_raw_parts(self.rows.as_ptr().cast(), self.len) }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `rows[..len]` were initialized by `push`.
        unsafe { core::slice::from_raw_parts_mut(self.rows.as_mut_ptr().cast(), self.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn force_values_map_to_levels() {
        assert_eq!(KernelKind::from_force("scalar"), KernelKind::Scalar);
        assert_eq!(KernelKind::from_force("ssse3"), KernelKind::Ssse3);
        assert_eq!(KernelKind::from_force("avx2"), KernelKind::Avx2);
        assert_eq!(KernelKind::from_force("gfni"), KernelKind::Avx2Gfni);
        assert_eq!(KernelKind::from_force("avx512"), KernelKind::Avx512Gfni);
        assert_eq!(KernelKind::from_force("neon"), KernelKind::Neon);
    }

    #[test]
    #[should_panic(expected = "not a recognized kernel level")]
    fn unknown_force_value_panics() {
        let _ = KernelKind::from_force("neon2000");
    }

    #[test]
    fn best_is_supported_and_scalar_always_is() {
        assert!(KernelKind::Scalar.supported());
        assert!(KernelKind::best().supported());
    }
}
