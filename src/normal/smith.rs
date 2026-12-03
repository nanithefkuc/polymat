//! Smith form with both witnesses.

use core::mem::{swap, take};

use fgf::FieldBuffer;
use poly_ring::poly::Polynomial;

use crate::matrix::{MatrixError, PolynomialMatrix};
use crate::reduction::popov::PolynomialScratch;

use super::SmithForm;

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Reduces to Smith form with both witnesses.
    ///
    /// Repeatedly Hermite-reduces rows and (transposed) columns, repairing
    /// divisibility: when the pivot does not divide the remaining
    /// submatrix, a witnessing row or column addition restores progress.
    /// Diagonal entries are monic with `d[i]` dividing `d[i+1]`; zero rows
    /// and columns end last.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::GeometryOverflow`] for overflowing witness
    /// geometry, [`MatrixError::AllocationFailed`] for witness reservation,
    /// and [`MatrixError::Polynomial`] for polynomial arithmetic failures.
    pub fn smith_form(&self) -> Result<SmithForm<F>, MatrixError> {
        let (rows, columns) = self.shape();
        let mut form = self.clone();
        let mut left = PolynomialMatrix::identity(rows)?;
        let mut right = PolynomialMatrix::identity(columns)?;
        let mut scratch = PolynomialScratch::default();
        let diagonal = rows.min(columns);
        for pivot in 0..diagonal {
            // Every pass either breaks or strictly reduces the pivot
            // degree through a Bezout combination, so the loop terminates.
            loop {
                if !Self::smith_pivot_nonzero(&mut form, &mut left, &mut right, pivot)? {
                    break;
                }
                // Eliminate the pivot row rightward and column downward.
                Self::smith_eliminate(&mut form, &mut left, &mut right, pivot, &mut scratch)?;
                // A leftover remainder shares the pivot row or column:
                // fold it into the pivot with a Bezout step, which drops
                // the pivot degree below the remainder degree.
                if let Some((row, column)) = Self::smith_remainder(&form, pivot) {
                    if row == pivot {
                        Self::smith_column_bezout(
                            &mut form,
                            &mut right,
                            pivot,
                            column,
                            &mut scratch,
                        )?;
                    } else {
                        Self::smith_row_bezout(&mut form, &mut left, pivot, row, &mut scratch)?;
                    }
                    continue;
                }
                // Pivot row and column are clear; check the submatrix.
                match Self::smith_witness(&form, pivot, &mut scratch)? {
                    None => {
                        Self::scale_row_monic(&mut form, Some(&mut left), pivot, pivot)?;
                        break;
                    }
                    Some((row, column)) => {
                        // Fold the witness into the pivot row, then fold
                        // the resulting pivot-row entry into the pivot.
                        // The witness is not divisible by the pivot, so
                        // the Bezout combination is strictly smaller.
                        let one = Polynomial::one().map_err(MatrixError::Polynomial)?;
                        form.add_row_multiple(pivot, row, &one, &mut left, &mut scratch.product)?;
                        Self::smith_column_bezout(
                            &mut form,
                            &mut right,
                            pivot,
                            column,
                            &mut scratch,
                        )?;
                    }
                }
            }
        }
        // Order nonzero diagonal entries first (they already sit in pivot
        // order); enforce divisibility d[i] | d[i+1] is structural by the
        // repair loop above.
        Ok(SmithForm { form, left, right })
    }

    /// Moves the minimum-degree nonzero submatrix entry into the pivot
    /// position; returns whether the pivot is now nonzero.
    fn smith_pivot_nonzero(
        form: &mut PolynomialMatrix<F>,
        left: &mut PolynomialMatrix<F>,
        right: &mut PolynomialMatrix<F>,
        pivot: usize,
    ) -> Result<bool, MatrixError> {
        let (rows, columns) = form.shape();
        let mut best: Option<(usize, usize, usize)> = None;
        for row in pivot..rows {
            for column in pivot..columns {
                let Some(degree) = form.entry(row, column).and_then(Polynomial::degree) else {
                    continue;
                };
                if best.is_none_or(|(_, _, current)| degree < current) {
                    best = Some((row, column, degree));
                }
            }
        }
        let Some((row, column, _)) = best else {
            return Ok(false);
        };
        if row != pivot {
            form.swap_rows(row, pivot)?;
            left.swap_rows(row, pivot)?;
        }
        if column != pivot {
            form.swap_columns(column, pivot)?;
            right.swap_columns(column, pivot)?;
        }
        Ok(true)
    }

    /// Eliminates the pivot row rightward and column downward with
    /// quotients. Entries that are not divisible leave remainders for the
    /// Bezout steps below.
    fn smith_eliminate(
        form: &mut PolynomialMatrix<F>,
        left: &mut PolynomialMatrix<F>,
        right: &mut PolynomialMatrix<F>,
        pivot: usize,
        scratch: &mut PolynomialScratch<F>,
    ) -> Result<(), MatrixError> {
        let (rows, columns) = form.shape();
        let divisor = form.entry(pivot, pivot).cloned().unwrap_or_default();
        for column in pivot + 1..columns {
            let Some(entry) = form.entry(pivot, column).filter(|entry| !entry.is_zero()) else {
                continue;
            };
            entry
                .div_rem_into(&divisor, &mut scratch.quotient, &mut scratch.remainder)
                .map_err(MatrixError::from_nonzero_divisor)?;
            if scratch.quotient.is_zero() {
                continue;
            }
            scratch.quotient.negate_assign();
            form.add_column_multiple(
                column,
                pivot,
                &scratch.quotient,
                right,
                &mut scratch.product,
            )?;
        }
        for row in 0..rows {
            if row == pivot {
                continue;
            }
            let Some(entry) = form.entry(row, pivot).filter(|entry| !entry.is_zero()) else {
                continue;
            };
            entry
                .div_rem_into(&divisor, &mut scratch.quotient, &mut scratch.remainder)
                .map_err(MatrixError::from_nonzero_divisor)?;
            if scratch.quotient.is_zero() {
                continue;
            }
            scratch.quotient.negate_assign();
            form.add_row_multiple(row, pivot, &scratch.quotient, left, &mut scratch.product)?;
        }
        Ok(())
    }

    /// Finds a nonzero remainder in the pivot row or column: evidence the
    /// pivot does not divide its line. Returns the witness coordinates.
    fn smith_remainder(form: &PolynomialMatrix<F>, pivot: usize) -> Option<(usize, usize)> {
        let (rows, columns) = form.shape();
        for column in pivot + 1..columns {
            if form
                .entry(pivot, column)
                .is_some_and(|entry| !entry.is_zero())
            {
                return Some((pivot, column));
            }
        }
        for row in 0..rows {
            if row == pivot {
                continue;
            }
            if form.entry(row, pivot).is_some_and(|entry| !entry.is_zero()) {
                return Some((row, pivot));
            }
        }
        None
    }

    /// Folds pivot-row entry `column` into the pivot with a Bezout
    /// combination, strictly reducing the pivot degree. With
    /// `g = gcd(p, e) = s*p + t*e`, the pivot column becomes `g` and the
    /// combination matrix has determinant one.
    fn smith_column_bezout(
        form: &mut PolynomialMatrix<F>,
        right: &mut PolynomialMatrix<F>,
        pivot: usize,
        column: usize,
        scratch: &mut PolynomialScratch<F>,
    ) -> Result<(), MatrixError> {
        let pivot_entry = form.entry(pivot, pivot).cloned().unwrap_or_default();
        let other = form.entry(pivot, column).cloned().unwrap_or_default();
        let relation = pivot_entry.extended_gcd(&other)?;
        let (quotient, _) = pivot_entry
            .div_rem(&relation.gcd)
            .map_err(MatrixError::from_nonzero_divisor)?;
        let (mut other_quotient, _) = other
            .div_rem(&relation.gcd)
            .map_err(MatrixError::from_nonzero_divisor)?;
        other_quotient.negate_assign();
        for matrix in [form, right] {
            let (rows, _) = matrix.shape();
            for row in 0..rows {
                let entries = matrix.row_mut(row).expect("row index is in bounds");
                let mut pivot_value = take(&mut entries[pivot]);
                let mut other_value = take(&mut entries[column]);
                Self::bezout_pair(
                    &mut pivot_value,
                    &mut other_value,
                    &relation.a_cofactor,
                    &relation.b_cofactor,
                    &quotient,
                    &other_quotient,
                    scratch,
                )?;
                entries[pivot] = pivot_value;
                entries[column] = other_value;
            }
        }
        Ok(())
    }

    /// Replaces a pivot pair `(p, e)` by `(a * p + b * e, quotient * e +
    /// negated_other_quotient * p)`, reading the original pair for both
    /// results.
    fn bezout_pair(
        pivot: &mut Polynomial<F>,
        other: &mut Polynomial<F>,
        a_cofactor: &Polynomial<F>,
        b_cofactor: &Polynomial<F>,
        quotient: &Polynomial<F>,
        negated_other_quotient: &Polynomial<F>,
        scratch: &mut PolynomialScratch<F>,
    ) -> Result<(), MatrixError> {
        scratch.sum.set_zero();
        a_cofactor.multiply_into(pivot, &mut scratch.product)?;
        scratch.sum.add_assign(&scratch.product)?;
        b_cofactor.multiply_into(other, &mut scratch.product)?;
        scratch.sum.add_assign(&scratch.product)?;
        // The displaced original pivot feeds the second result.
        swap(pivot, &mut scratch.sum);
        quotient.multiply_into(other, &mut scratch.product)?;
        swap(other, &mut scratch.product);
        negated_other_quotient.multiply_into(&scratch.sum, &mut scratch.product)?;
        other.add_assign(&scratch.product)?;
        Ok(())
    }

    /// Folds pivot-column entry `row` into the pivot with a Bezout
    /// combination, strictly reducing the pivot degree. Mirrors
    /// [`PolynomialMatrix::smith_column_bezout`] on rows with the left
    /// witness.
    fn smith_row_bezout(
        form: &mut PolynomialMatrix<F>,
        left: &mut PolynomialMatrix<F>,
        pivot: usize,
        row: usize,
        scratch: &mut PolynomialScratch<F>,
    ) -> Result<(), MatrixError> {
        let pivot_entry = form.entry(pivot, pivot).cloned().unwrap_or_default();
        let other = form.entry(row, pivot).cloned().unwrap_or_default();
        let relation = pivot_entry.extended_gcd(&other)?;
        let (quotient, _) = pivot_entry
            .div_rem(&relation.gcd)
            .map_err(MatrixError::from_nonzero_divisor)?;
        let (mut other_quotient, _) = other
            .div_rem(&relation.gcd)
            .map_err(MatrixError::from_nonzero_divisor)?;
        other_quotient.negate_assign();
        for matrix in [form, left] {
            let (pivot_row, other_row) = matrix
                .row_pair_mut(pivot, row)
                .expect("pivot != row and both row indices are in bounds");
            for (pivot_value, other_value) in pivot_row.iter_mut().zip(other_row) {
                Self::bezout_pair(
                    pivot_value,
                    other_value,
                    &relation.a_cofactor,
                    &relation.b_cofactor,
                    &quotient,
                    &other_quotient,
                    scratch,
                )?;
            }
        }
        Ok(())
    }

    /// Finds a submatrix entry not divisible by the pivot, with the pivot
    /// row and column already clear. Returns the witness coordinates.
    fn smith_witness(
        form: &PolynomialMatrix<F>,
        pivot: usize,
        scratch: &mut PolynomialScratch<F>,
    ) -> Result<Option<(usize, usize)>, MatrixError> {
        let (rows, columns) = form.shape();
        let divisor = form.entry(pivot, pivot).cloned().unwrap_or_default();
        if divisor.is_zero() {
            return Ok(None);
        }
        for row in pivot + 1..rows {
            for column in pivot + 1..columns {
                let Some(entry) = form.entry(row, column).filter(|entry| !entry.is_zero()) else {
                    continue;
                };
                entry
                    .div_rem_into(&divisor, &mut scratch.quotient, &mut scratch.remainder)
                    .map_err(MatrixError::from_nonzero_divisor)?;
                if !scratch.remainder.is_zero() {
                    return Ok(Some((row, column)));
                }
            }
        }
        Ok(None)
    }
}
