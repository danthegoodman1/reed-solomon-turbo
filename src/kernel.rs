//! The single row-operation kernel every codeword path routes through.
//!
//! `encode`, `verify`, and `reconstruct` all reduce to the same operation:
//! multiply a set of input rows by a coefficient block and XOR-accumulate
//! into a set of output rows. Phase 2+ swaps in SIMD implementations
//! (SSSE3/AVX2/GFNI/AVX-512/NEON) behind this exact multi-input ×
//! multi-output signature, so kernels can tile across both rows and columns
//! without any caller changes.

use crate::gf::MUL;

pub(crate) trait Kernel: Send + Sync {
    /// For every output row `o` (with `I = inputs.len()`):
    ///
    /// `outputs[o][x] = base ^ XOR_i( coeffs[o·I + i] · inputs[i][x] )`
    ///
    /// where `base` is `outputs[o][x]` when `accumulate` is true and 0
    /// otherwise, and `coeffs` is the row-major `outputs.len() × I`
    /// coefficient block (coefficient for output `o`, input `i` at
    /// `coeffs[o*I + i]`).
    ///
    /// Contract (debug-asserted): all input and output slices share one
    /// length, and `coeffs.len() == outputs.len() * inputs.len()`.
    fn mul_add_rows(
        &self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
    );
}

/// Portable table-driven scalar kernel — the correctness reference every
/// later SIMD kernel is differentially tested against.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ScalarKernel;

impl Kernel for ScalarKernel {
    fn mul_add_rows(
        &self,
        outputs: &mut [&mut [u8]],
        inputs: &[&[u8]],
        coeffs: &[u8],
        accumulate: bool,
    ) {
        let n_in = inputs.len();
        debug_assert_eq!(coeffs.len(), outputs.len() * n_in);
        for (o, out) in outputs.iter_mut().enumerate() {
            debug_assert!(inputs.iter().all(|inp| inp.len() == out.len()));
            if !accumulate {
                out.fill(0);
            }
            for (inp, &c) in inputs.iter().zip(&coeffs[o * n_in..(o + 1) * n_in]) {
                if c == 0 {
                    continue; // zero coefficient contributes nothing
                }
                let table = &MUL[c as usize];
                for (dst, &src) in out.iter_mut().zip(inp.iter()) {
                    *dst ^= table[src as usize];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gf;

    /// Naive per-byte reference of the same contract.
    fn reference(outputs: &mut [Vec<u8>], inputs: &[Vec<u8>], coeffs: &[u8], accumulate: bool) {
        let n_in = inputs.len();
        for (o, out) in outputs.iter_mut().enumerate() {
            for (x, byte) in out.iter_mut().enumerate() {
                let mut acc = if accumulate { *byte } else { 0 };
                for (i, inp) in inputs.iter().enumerate() {
                    acc ^= gf::mul(coeffs[o * n_in + i], inp[x]);
                }
                *byte = acc;
            }
        }
    }

    #[test]
    fn matches_reference_multi_row() {
        let len = 33;
        let inputs: Vec<Vec<u8>> = (0..4)
            .map(|i| {
                (0..len)
                    .map(|j| ((i * 91 + j * 13 + 5) % 256) as u8)
                    .collect()
            })
            .collect();
        // Includes zero and one coefficients.
        let coeffs: Vec<u8> = vec![2, 0, 1, 29, 255, 91, 0, 0, 3, 3, 3, 3];
        for accumulate in [false, true] {
            let mut expect: Vec<Vec<u8>> = (0..3).map(|o| vec![(o * 17 + 1) as u8; len]).collect();
            let mut got = expect.clone();
            reference(&mut expect, &inputs, &coeffs, accumulate);

            let in_refs: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();
            let mut out_refs: Vec<&mut [u8]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
            ScalarKernel.mul_add_rows(&mut out_refs, &in_refs, &coeffs, accumulate);
            assert_eq!(got, expect, "accumulate={accumulate}");
        }
    }

    #[test]
    fn single_row_and_all_zero_coeffs() {
        let input = vec![7u8; 9];
        let in_refs: Vec<&[u8]> = vec![&input];
        // All-zero coefficients must still clear the output when not
        // accumulating, and leave it untouched when accumulating.
        let mut out = vec![0xAB; 9];
        ScalarKernel.mul_add_rows(&mut [&mut out], &in_refs, &[0], false);
        assert_eq!(out, vec![0; 9]);
        let mut out = vec![0xAB; 9];
        ScalarKernel.mul_add_rows(&mut [&mut out], &in_refs, &[0], true);
        assert_eq!(out, vec![0xAB; 9]);
        // Coefficient 1 copies.
        let mut out = vec![0xAB; 9];
        ScalarKernel.mul_add_rows(&mut [&mut out], &in_refs, &[1], false);
        assert_eq!(out, input);
    }

    #[test]
    fn empty_length_is_a_no_op() {
        let input: Vec<u8> = vec![];
        let in_refs: Vec<&[u8]> = vec![&input];
        let mut out: Vec<u8> = vec![];
        ScalarKernel.mul_add_rows(&mut [&mut out], &in_refs, &[93], false);
        assert!(out.is_empty());
    }
}
