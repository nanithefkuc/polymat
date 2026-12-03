//! Row Hermite form with its left witness.

use fgf::FieldBuffer;
use poly_ring::poly::Polynomial;

use crate::matrix::{MatrixError, PolynomialMatrix};
use crate::reduction::popov::PolynomialScratch;

use super::HermiteForm;

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Reduces to row Hermite form with the left witness.
    ///
    /// Processes columns left to right: selects the lowest-degree nonzero
    /// entry at or below the current row as pivot, swaps it into place,
    /// clears entries below via exact division remainders, makes the pivot
    /// monic, and degree-reduces entries above. Rank-deficient and
    /// rectangular inputs keep their shape with zero rows last.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::GeometryOverflow`] for overflowing witness
    /// geometry, [`MatrixError::AllocationFailed`] for witness reservation,
    /// and [`MatrixError::Polynomial`] for polynomial arithmetic failures.
    pub fn hermite_form(&self) -> Result<HermiteForm<F>, MatrixError> {
        let (rows, columns) = self.shape();
        let mut form = self.clone();
        let mut witness = PolynomialMatrix::identity(rows)?;
        let mut scratch = PolynomialScratch::default();
        let mut pivot_row = 0usize;
        for column in 0..columns {
            if pivot_row >= rows {
                break;
            }
            // Select the lowest-degree nonzero entry at or below pivot_row.
            let mut selected: Option<(usize, usize)> = None;
            for row in pivot_row..rows {
                let Some(degree) = form.entry(row, column).and_then(Polynomial::degree) else {
                    continue;
                };
                if selected.is_none_or(|(_, best)| degree < best) {
                    selected = Some((row, degree));
                }
            }
            let Some((selected_row, _)) = selected else {
                continue;
            };
            form.swap_rows(pivot_row, selected_row)?;
            witness.swap_rows(pivot_row, selected_row)?;
            // Clear entries below the pivot with Euclidean remainders.
            loop {
                let pivot_entry = form.entry(pivot_row, column).cloned().unwrap_or_default();
                if pivot_entry.is_zero() {
                    break;
                }
                let mut progress = false;
                for row in pivot_row + 1..rows {
                    let Some(entry) = form.entry(row, column).filter(|entry| !entry.is_zero())
                    else {
                        continue;
                    };
                    entry
                        .div_rem_into(&pivot_entry, &mut scratch.quotient, &mut scratch.remainder)
                        .map_err(MatrixError::from_nonzero_divisor)?;
                    if scratch.remainder.is_zero() {
                        continue;
                    }
                    // Reduce row by the quotient multiple, then swap the
                    // smaller remainder upward; both are unimodular steps.
                    scratch.quotient.negate_assign();
                    form.add_row_multiple(
                        row,
                        pivot_row,
                        &scratch.quotient,
                        &mut witness,
                        &mut scratch.product,
                    )?;
                    form.swap_rows(row, pivot_row)?;
                    witness.swap_rows(row, pivot_row)?;
                    progress = true;
                    break;
                }
                if !progress {
                    break;
                }
            }
            // Eliminate below-pivot entries exactly (now all divisible).
            let pivot_entry = form.entry(pivot_row, column).cloned().unwrap_or_default();
            for row in pivot_row + 1..rows {
                let Some(entry) = form.entry(row, column).filter(|entry| !entry.is_zero()) else {
                    continue;
                };
                entry
                    .div_rem_into(&pivot_entry, &mut scratch.quotient, &mut scratch.remainder)
                    .map_err(MatrixError::from_nonzero_divisor)?;
                scratch.quotient.negate_assign();
                form.add_row_multiple(
                    row,
                    pivot_row,
                    &scratch.quotient,
                    &mut witness,
                    &mut scratch.product,
                )?;
            }
            // Monic normalization with mirrored witness scaling.
            Self::scale_row_monic(&mut form, Some(&mut witness), pivot_row, column)?;
            // Degree-reduce entries above the pivot.
            let divisor = form.entry(pivot_row, column).cloned().unwrap_or_default();
            for row in 0..pivot_row {
                let Some(entry) = form.entry(row, column).filter(|entry| !entry.is_zero()) else {
                    continue;
                };
                entry
                    .div_rem_into(&divisor, &mut scratch.quotient, &mut scratch.remainder)
                    .map_err(MatrixError::from_nonzero_divisor)?;
                if scratch.quotient.is_zero() {
                    continue;
                }
                scratch.quotient.negate_assign();
                form.add_row_multiple(
                    row,
                    pivot_row,
                    &scratch.quotient,
                    &mut witness,
                    &mut scratch.product,
                )?;
            }
            pivot_row += 1;
        }
        Ok(HermiteForm { form, witness })
    }
}
