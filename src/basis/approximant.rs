//! Shifted approximant bases.
//!
//! For an m-by-n input `F` and orders `d[j]`, the approximant module holds
//! polynomial rows `p` of length `m` whose product `(p * F)[j]` vanishes
//! modulo `x^d[j]` for every column `j`. A zero order imposes no constraint; no
//! constraints at all return `I_m`. Shifts act on the `m` coordinates of
//! `p`: the output reduces to the requested shifted form.
//!
//! [`PolynomialMatrix::approximant_basis`] starts from `I_m` and imposes
//! one coefficient constraint at a time in a fixed column/order sequence.
//! It keeps the active column of `B * F` truncated modulo `x^d[j]` in a
//! flat residual window; for column `j` and order `k`, the discrepancies
//! `delta[i] = coeff_k((B * F)[i,j])` are read from that window. When all
//! vanish the basis is kept. Otherwise the pivot minimizes its shifted
//! row-leading pair `(shifted degree, leading column)`, then row index,
//! among nonzero-discrepancy rows; every other such row cancels against the
//! old pivot row, and the pivot residual and pivot row are multiplied by
//! `x` last. All previously imposed constraints stay satisfied, so the
//! basis spans their entire solution module.
//!
//! [`approximant_basis_scalar_reference`] imposes the same constraints
//! while recomputing every discrepancy from the full row product; it is the
//! differential control for the residual window.
//!
//! Every independent scalar constraint multiplies the module index by
//! the field size and raises the determinant degree by one; redundant
//! constraints do neither. The constructor reports the
//! independent-constraint count for verification.

use alloc::vec::Vec;

use fgf::ops::mul_add_matrix_at;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::matrix::{MatrixError, PolynomialMatrix};

/// Reusable scratch buffers for scalar approximant and interpolation recurrences.
pub(crate) struct RecurrenceScratch<F: FieldBuffer> {
    pub(crate) discrepancies: Vec<Elem<F>>,
    pub(crate) product: Polynomial<F>,
    pub(crate) shift: Polynomial<F>,
}

impl<F: FieldBuffer> RecurrenceScratch<F> {
    pub(crate) fn with_rows(rows: usize) -> Self {
        Self {
            discrepancies: Vec::with_capacity(rows),
            product: Polynomial::zero(),
            shift: Polynomial::zero(),
        }
    }
}

/// Reusable scratch buffers for the residual-window approximant recurrence.
struct WindowScratch<F: FieldBuffer> {
    /// Scalar-constraint buffers shared with the baseline recurrence.
    recurrence: RecurrenceScratch<F>,
    /// Accumulator holding one packed residual row of the active column.
    acc: Polynomial<F>,
    /// Flat row-major residual window of the active column, holding `order`
    /// packed coefficients per row.
    residuals: Vec<u8>,
    /// Remaining tail of the pivot residual at the current order step.
    pivot_tail: Vec<u8>,
    /// Byte offsets of the target rows inside the residual window.
    target_offsets: Vec<usize>,
    /// Cancellation ratios aligned with `target_offsets`.
    ratios: Vec<Elem<F>>,
}

impl<F: FieldBuffer> WindowScratch<F> {
    fn with_rows(rows: usize) -> Self {
        Self {
            recurrence: RecurrenceScratch::with_rows(rows),
            acc: Polynomial::zero(),
            residuals: Vec::new(),
            pivot_tail: Vec::new(),
            target_offsets: Vec::with_capacity(rows),
            ratios: Vec::with_capacity(rows),
        }
    }
}

/// A shifted approximant basis with its independent-constraint count.
#[derive(Debug, Clone)]
pub struct ApproximantBasis<F: FieldBuffer> {
    /// Canonical m-by-m module basis.
    pub basis: PolynomialMatrix<F>,
    /// Number of independent scalar constraints imposed.
    pub independent_constraints: usize,
}

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Returns a canonical shifted row Popov approximant basis.
    ///
    /// For `F = self`, each row `p` satisfies `(p * F)[j]` congruent to
    /// zero modulo `x^orders[j]` for every column `j`.
    ///
    /// `orders` holds exactly one entry per column; a zero order imposes
    /// no constraint. `shifts` holds one entry per solution coordinate
    /// (`m` entries).
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] when the order count
    /// disagrees with the shape, [`MatrixError::ShiftCount`] when the
    /// shift count does, [`MatrixError::GeometryOverflow`] when a residual
    /// window size exceeds `usize`, and [`MatrixError::AllocationFailed`] or
    /// the polynomial and reduction errors when a buffer cannot be filled.
    pub fn approximant_basis(
        &self,
        orders: &[usize],
        shifts: &[usize],
    ) -> Result<ApproximantBasis<F>, MatrixError> {
        let (rows, columns) = self.shape();
        if orders.len() != columns {
            return Err(MatrixError::DimensionMismatch {
                context: "approximant order count",
                expected: columns,
                found: orders.len(),
            });
        }
        if shifts.len() != rows {
            return Err(MatrixError::ShiftCount {
                columns: rows,
                shifts: shifts.len(),
            });
        }
        let mut basis = PolynomialMatrix::identity(rows)?;
        let mut scratch = WindowScratch::with_rows(rows);
        let mut independent = 0usize;
        for (column, &order) in orders.iter().enumerate() {
            if order == 0 || rows == 0 {
                continue;
            }
            // A zero column imposes no constraint: every residual coefficient
            // vanishes, so skip it before sizing or allocating a window.
            if (0..rows).all(|inner| self.entry(inner, column).is_none_or(Polynomial::is_zero)) {
                continue;
            }
            let row_bytes = order
                .checked_mul(F::BYTES)
                .ok_or(MatrixError::GeometryOverflow {
                    context: "residual window row bytes",
                })?;
            let window_bytes =
                rows.checked_mul(row_bytes)
                    .ok_or(MatrixError::GeometryOverflow {
                        context: "residual window bytes",
                    })?;
            scratch.residuals.clear();
            scratch
                .residuals
                .try_reserve_exact(window_bytes)
                .map_err(|_| MatrixError::AllocationFailed {
                    entries: window_bytes,
                })?;
            scratch.residuals.resize(window_bytes, 0);
            fill_residual_window(self, &basis, column, order, &mut scratch)?;
            for k in 0..order {
                if cancel_window_constraint(&mut basis, row_bytes, k, shifts, &mut scratch)? {
                    independent += 1;
                }
            }
        }
        basis.reduce_popov(shifts)?;
        Ok(ApproximantBasis {
            basis,
            independent_constraints: independent,
        })
    }

    /// Imposes one scalar constraint `(B * F)[i,column] = 0` at `x^order`.
    ///
    /// Returns whether the constraint was independent (a nonzero
    /// discrepancy existed).
    fn impose_scalar_constraint(
        input: &PolynomialMatrix<F>,
        basis: &mut PolynomialMatrix<F>,
        column: usize,
        order: usize,
        shifts: &[usize],
        scratch: &mut RecurrenceScratch<F>,
    ) -> Result<bool, MatrixError> {
        let (rows, _) = basis.shape();
        // Discrepancies from the unchanged current basis.
        scratch.discrepancies.clear();
        for row in 0..rows {
            let delta = Self::residual_coefficient(input, basis, row, column, order);
            scratch.discrepancies.push(delta);
        }
        if scratch.discrepancies.iter().all(|delta| delta.is_zero()) {
            return Ok(false);
        }
        // Pivot: minimum shifted row-leading pair among nonzero-discrepancy
        // rows, then row index.
        let mut pivot: Option<usize> = None;
        let mut pivot_key: Option<(usize, usize)> = None;
        for (row, discrepancy) in scratch.discrepancies.iter().enumerate().take(rows) {
            if discrepancy.is_zero() {
                continue;
            }
            let key = Self::shifted_row_key(basis, row, shifts)?;
            if pivot_key.is_none_or(|current| key < current) {
                pivot_key = Some(key);
                pivot = Some(row);
            }
        }
        // A nonzero discrepancy exists above and the selection loop only
        // skips zero-discrepancy rows, so a pivot is always selected.
        let pivot = pivot.expect("a nonzero discrepancy names a pivot row");
        let pivot_inv = scratch.discrepancies[pivot].inv();
        // Cancel every other nonzero-discrepancy row against the OLD pivot.
        for (row, discrepancy) in scratch.discrepancies.iter().enumerate().take(rows) {
            if row == pivot || discrepancy.is_zero() {
                continue;
            }
            let ratio = discrepancy.mul(pivot_inv).neg();
            let (target_row, pivot_row) = basis
                .row_pair_mut(row, pivot)
                .expect("row != pivot and both indices are in bounds");
            for (target, pivot_entry) in target_row.iter_mut().zip(pivot_row) {
                if pivot_entry.is_zero() {
                    continue;
                }
                target.add_scaled_assign(ratio, pivot_entry)?;
            }
        }
        // Multiply the pivot by x last.
        let pivot_row = basis.row_mut(pivot).expect("pivot row index is in bounds");
        for entry in pivot_row {
            if entry.is_zero() {
                continue;
            }
            scratch.shift.assign_from(entry);
            entry.set_zero();
            entry.add_scaled_shifted_assign(Elem::<F>::ONE, &scratch.shift, 1)?;
        }
        Ok(true)
    }

    /// Returns the `x^order` coefficient of row `row` of `basis * input`
    /// restricted to one column without allocating a product polynomial.
    fn residual_coefficient(
        input: &PolynomialMatrix<F>,
        basis: &PolynomialMatrix<F>,
        row: usize,
        column: usize,
        order: usize,
    ) -> Elem<F> {
        let (input_rows, _) = input.shape();
        let (_, basis_columns) = basis.shape();
        let mut total = Elem::<F>::ZERO;
        for inner in 0..input_rows.min(basis_columns) {
            let Some(left) = basis.entry(row, inner) else {
                continue;
            };
            let Some(right) = input.entry(inner, column) else {
                continue;
            };
            total = total.add(left.product_coefficient(right, order));
        }
        total
    }

    /// Returns the shifted row-leading pair `(shifted degree, column)` of
    /// a basis row, or `MAX` when the row is zero.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::Reduction`] on shifted-degree overflow.
    pub(crate) fn shifted_row_key(
        basis: &PolynomialMatrix<F>,
        row: usize,
        shifts: &[usize],
    ) -> Result<(usize, usize), MatrixError> {
        let (_, columns) = basis.shape();
        let mut best: Option<(usize, usize)> = None;
        for (column, &shift) in shifts.iter().enumerate().take(columns) {
            let Some(entry) = basis.entry(row, column) else {
                continue;
            };
            let Some(degree) = entry.degree() else {
                continue;
            };
            let shifted = degree.checked_add(shift).ok_or(MatrixError::Reduction(
                crate::ReduceError::DegreeOverflow { degree, shift },
            ))?;
            if best.is_none_or(|(best_shifted, best_column)| {
                (shifted, column) > (best_shifted, best_column)
            }) {
                best = Some((shifted, column));
            }
        }
        Ok(best.unwrap_or((usize::MAX, usize::MAX)))
    }
}

/// Computes a canonical shifted row Popov approximant basis through the
/// per-constraint scalar recurrence.
///
/// Serves as the differential control for
/// [`PolynomialMatrix::approximant_basis`]. Each discrepancy is recomputed
/// from the full row product `B * F` through per-entry polynomial operations.
///
/// # Errors
///
/// Returns [`MatrixError::DimensionMismatch`] when the order count
/// disagrees with the shape, [`MatrixError::ShiftCount`] when the
/// shift count does, plus polynomial and reduction errors.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn approximant_basis_scalar_reference<F: FieldBuffer>(
    input: &PolynomialMatrix<F>,
    orders: &[usize],
    shifts: &[usize],
) -> Result<ApproximantBasis<F>, MatrixError> {
    let (rows, columns) = input.shape();
    if orders.len() != columns {
        return Err(MatrixError::DimensionMismatch {
            context: "approximant order count",
            expected: columns,
            found: orders.len(),
        });
    }
    if shifts.len() != rows {
        return Err(MatrixError::ShiftCount {
            columns: rows,
            shifts: shifts.len(),
        });
    }
    let mut basis = PolynomialMatrix::identity(rows)?;
    let mut scratch = RecurrenceScratch::with_rows(rows);
    let mut independent = 0usize;
    for (column, &order) in orders.iter().enumerate() {
        for coefficient in 0..order {
            if PolynomialMatrix::impose_scalar_constraint(
                input,
                &mut basis,
                column,
                coefficient,
                shifts,
                &mut scratch,
            )? {
                independent += 1;
            }
        }
    }
    basis.reduce_popov(shifts)?;
    Ok(ApproximantBasis {
        basis,
        independent_constraints: independent,
    })
}

/// Fills the residual window with the active column of `basis * input`
/// truncated modulo `x^order`, one packed row of `row_bytes` bytes per row.
fn fill_residual_window<F: FieldBuffer>(
    input: &PolynomialMatrix<F>,
    basis: &PolynomialMatrix<F>,
    column: usize,
    order: usize,
    scratch: &mut WindowScratch<F>,
) -> Result<(), MatrixError> {
    let (rows, _) = basis.shape();
    let (input_rows, _) = input.shape();
    let (_, basis_columns) = basis.shape();
    let row_bytes = order * F::BYTES;
    for row in 0..rows {
        scratch.acc.truncate(0);
        for inner in 0..input_rows.min(basis_columns) {
            let Some(left) = basis.entry(row, inner) else {
                continue;
            };
            if left.is_zero() {
                continue;
            }
            let Some(right) = input.entry(inner, column) else {
                continue;
            };
            if right.is_zero() {
                continue;
            }
            left.multiply_truncated_into(right, order, &mut scratch.recurrence.product)?;
            scratch.acc.add_assign(&scratch.recurrence.product)?;
        }
        let packed = scratch.acc.as_packed();
        let copy_len = packed.len().min(row_bytes);
        let start = row * row_bytes;
        scratch.residuals[start..start + copy_len].copy_from_slice(&packed[..copy_len]);
    }
    Ok(())
}

/// Imposes one scalar constraint on the active-column residual window.
///
/// Returns whether the constraint was independent. The window holds
/// `basis * input` restricted to the active column, truncated modulo
/// `x^order`, with coefficients below the current step already zero. The
/// pivot minimizes its shifted row-leading pair, then row index, among
/// nonzero-discrepancy rows; every other such row cancels against the old
/// pivot row, and the pivot shifts right by one coefficient.
fn cancel_window_constraint<F: FieldBuffer>(
    basis: &mut PolynomialMatrix<F>,
    row_bytes: usize,
    k: usize,
    shifts: &[usize],
    scratch: &mut WindowScratch<F>,
) -> Result<bool, MatrixError> {
    let rows = basis.shape().0;
    let recurrence = &mut scratch.recurrence;
    recurrence.discrepancies.clear();
    recurrence
        .discrepancies
        .try_reserve_exact(rows)
        .map_err(|_| MatrixError::AllocationFailed { entries: rows })?;
    for row in 0..rows {
        let start = row * row_bytes + k * F::BYTES;
        recurrence
            .discrepancies
            .push(F::decode(&scratch.residuals[start..start + F::BYTES]));
    }
    if recurrence.discrepancies.iter().all(|delta| delta.is_zero()) {
        return Ok(false);
    }
    // Pivot: minimum shifted row-leading pair among nonzero-discrepancy
    // rows, then row index.
    let mut pivot: Option<usize> = None;
    let mut pivot_key: Option<(usize, usize)> = None;
    for (row, discrepancy) in recurrence.discrepancies.iter().enumerate().take(rows) {
        if discrepancy.is_zero() {
            continue;
        }
        let key = PolynomialMatrix::shifted_row_key(basis, row, shifts)?;
        if pivot_key.is_none_or(|current| key < current) {
            pivot_key = Some(key);
            pivot = Some(row);
        }
    }
    // A nonzero discrepancy exists above and the selection loop only skips
    // zero-discrepancy rows, so a pivot is always selected.
    let pivot = pivot.expect("a nonzero discrepancy names a pivot row");
    let pivot_inv = recurrence.discrepancies[pivot].inv();
    let tail_start = (k + 1) * F::BYTES;
    let tail_len = row_bytes - tail_start;
    scratch.ratios.clear();
    scratch.target_offsets.clear();
    scratch
        .ratios
        .try_reserve_exact(rows)
        .map_err(|_| MatrixError::AllocationFailed { entries: rows })?;
    scratch
        .target_offsets
        .try_reserve_exact(rows)
        .map_err(|_| MatrixError::AllocationFailed { entries: rows })?;
    if tail_len > 0 {
        scratch.pivot_tail.clear();
        scratch
            .pivot_tail
            .try_reserve_exact(tail_len)
            .map_err(|_| MatrixError::AllocationFailed { entries: tail_len })?;
        scratch.pivot_tail.resize(tail_len, 0);
        let base = pivot * row_bytes;
        scratch
            .pivot_tail
            .copy_from_slice(&scratch.residuals[base + tail_start..base + row_bytes]);
    }
    // Cancel every other nonzero-discrepancy row against the OLD pivot.
    for (row, discrepancy) in recurrence.discrepancies.iter().enumerate().take(rows) {
        if row == pivot || discrepancy.is_zero() {
            continue;
        }
        let ratio = discrepancy.mul(pivot_inv).neg();
        if tail_len > 0 {
            scratch.ratios.push(ratio);
            scratch.target_offsets.push(row * row_bytes + tail_start);
        }
        let (target_row, pivot_row) = basis
            .row_pair_mut(row, pivot)
            .expect("row != pivot and both indices are in bounds");
        for (target, pivot_entry) in target_row.iter_mut().zip(pivot_row) {
            if pivot_entry.is_zero() {
                continue;
            }
            target.add_scaled_assign(ratio, pivot_entry)?;
        }
    }
    // Fan the pivot tail out over the target rows in one packed kernel call.
    if tail_len > 0 && !scratch.ratios.is_empty() {
        mul_add_matrix_at::<F>(
            &mut scratch.residuals,
            tail_len,
            &scratch.target_offsets,
            &[(&scratch.ratios, &scratch.pivot_tail)],
        );
    }
    // Shift the pivot residual right by one coefficient: `x * R` modulo
    // `x^order`. The suffix invariant keeps target rows' consumed lanes
    // below `k` untouched — they are never read again — and the pivot
    // shift copies only the active suffix `[k .. order - 1)` to
    // `[k + 1 .. order)`, zeroing lane `k`.
    if tail_len > 0 {
        let base = pivot * row_bytes;
        scratch.residuals.copy_within(
            base + k * F::BYTES..base + row_bytes - F::BYTES,
            base + tail_start,
        );
        scratch.residuals[base + k * F::BYTES..base + tail_start].fill(0);
    }
    // Multiply the pivot by x last.
    let pivot_row = basis.row_mut(pivot).expect("pivot row index is in bounds");
    for entry in pivot_row {
        if entry.is_zero() {
            continue;
        }
        recurrence.shift.assign_from(entry);
        entry.set_zero();
        entry.add_scaled_shifted_assign(Elem::<F>::ONE, &recurrence.shift, 1)?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::prime::Mersenne31;

    fn element(value: u64) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw((value % 31) as u32)
    }

    fn pseudo_polynomial(seed: u64, count: usize) -> Polynomial<Mersenne31> {
        let mut state = seed | 1;
        let mut coefficients = Vec::with_capacity(count);
        for _ in 0..count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            coefficients.push(element(state >> 33));
        }
        Polynomial::from_coefficients(&coefficients).expect("fixture polynomial reserves")
    }

    fn pseudo_matrix(
        rows: usize,
        columns: usize,
        degrees: &[usize],
    ) -> PolynomialMatrix<Mersenne31> {
        let mut seed = 1u64;
        let mut entries = Vec::with_capacity(rows * columns);
        for _ in 0..rows * columns {
            let degree = degrees[entries.len() % degrees.len()];
            seed = seed.wrapping_mul(0x9E_37_79_B9_7F_4A_7C_15).wrapping_add(1);
            entries.push(pseudo_polynomial(seed, degree));
        }
        PolynomialMatrix::from_entries(rows, columns, entries).expect("fixture matrix reserves")
    }

    #[test]
    fn approximant_basis_matches_scalar_reference() {
        let cases: [(usize, usize, &[usize], &[usize]); 6] = [
            (2, 2, &[3, 2], &[0, 1]),
            (3, 2, &[4, 1], &[0, 0, 2]),
            (2, 3, &[5, 0, 2], &[1, 3]),
            (1, 1, &[6], &[0]),
            (4, 2, &[3, 3], &[5, 4, 3, 2]),
            (2, 1, &[7], &[0, 0]),
        ];
        for (rows, columns, orders, shifts) in cases {
            let input = pseudo_matrix(rows, columns, &[1, 2, 3]);
            let reference = approximant_basis_scalar_reference(&input, orders, shifts)
                .expect("reference succeeds");
            let basis = input
                .approximant_basis(orders, shifts)
                .expect("approximant basis succeeds");
            assert_eq!(basis.basis, reference.basis);
            assert_eq!(
                basis.independent_constraints,
                reference.independent_constraints
            );
        }
    }

    #[test]
    fn approximant_basis_matches_scalar_reference_on_empty_shapes() {
        let zero_order_input = pseudo_matrix(2, 2, &[1, 2]);
        let reference =
            approximant_basis_scalar_reference(&zero_order_input, &[0, 0], &[0, 1]).unwrap();
        let no_constraint = zero_order_input
            .approximant_basis(&[0, 0], &[0, 1])
            .unwrap();
        assert_eq!(no_constraint.basis, reference.basis);
        assert_eq!(no_constraint.independent_constraints, 0);
        assert_eq!(reference.independent_constraints, 0);

        let rowless = pseudo_matrix(0, 2, &[1, 2]);
        let reference =
            approximant_basis_scalar_reference(&rowless, &[3, 2], &[]).expect("reference");
        let basis = rowless
            .approximant_basis(&[3, 2], &[])
            .expect("approximant basis");
        assert_eq!(basis.basis, reference.basis);
        assert_eq!(basis.independent_constraints, 0);
        assert_eq!(reference.independent_constraints, 0);
    }

    #[test]
    fn approximant_basis_validation_matches_scalar_reference() {
        let input = pseudo_matrix(2, 2, &[1, 2]);
        for error in [
            input.approximant_basis(&[1], &[0, 0]).unwrap_err(),
            approximant_basis_scalar_reference(&input, &[1], &[0, 0]).unwrap_err(),
        ] {
            assert_eq!(
                error,
                MatrixError::DimensionMismatch {
                    context: "approximant order count",
                    expected: 2,
                    found: 1,
                }
            );
        }
        for error in [
            input.approximant_basis(&[1, 1], &[0]).unwrap_err(),
            approximant_basis_scalar_reference(&input, &[1, 1], &[0]).unwrap_err(),
        ] {
            assert_eq!(
                error,
                MatrixError::ShiftCount {
                    columns: 2,
                    shifts: 1,
                }
            );
        }
    }

    #[test]
    fn approximant_basis_skips_zero_columns() {
        let unit = pseudo_polynomial(7, 3);
        let zero = Polynomial::zero();
        let entries = alloc::vec![unit.clone(), zero.clone(), unit, zero];
        let input = PolynomialMatrix::from_entries(2, 2, entries).expect("fixture matrix reserves");
        let reference = approximant_basis_scalar_reference(&input, &[3, 4], &[0, 1])
            .expect("reference succeeds");
        let basis = input
            .approximant_basis(&[3, 4], &[0, 1])
            .expect("approximant basis succeeds");
        assert_eq!(basis.basis, reference.basis);
        assert_eq!(
            basis.independent_constraints,
            reference.independent_constraints
        );
        let zero_matrix = PolynomialMatrix::<Mersenne31>::zeros(1, 1).expect("1x1 zero matrix");
        let result = zero_matrix
            .approximant_basis(&[usize::MAX], &[0])
            .expect("zero column with usize::MAX order succeeds without overflow");
        assert_eq!(result.basis, PolynomialMatrix::identity(1).unwrap());
        assert_eq!(result.independent_constraints, 0);
    }

    #[test]
    fn approximant_basis_reports_allocation_failure_on_huge_order() {
        let input = pseudo_matrix(1, 1, &[1]);
        let order = usize::MAX / Mersenne31::BYTES;
        let error = input.approximant_basis(&[order], &[0]).unwrap_err();
        assert!(matches!(
            error,
            MatrixError::AllocationFailed { entries } if entries == order * Mersenne31::BYTES
        ));
    }
}
