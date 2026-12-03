//! Owned per-entry weak Popov reduction controls.

use fgf::{Elem, FieldBuffer};

use crate::matrix::{MatrixError, PolynomialMatrix};
use crate::reduction::{WeakPopovBasis, reduce_owned_basis_scratch};

/// Reduces the rows in place through per-entry polynomial row updates.
///
/// Serves as the owned-entry control for the slab reduction behind
/// [`PolynomialMatrix::reduce_weak_popov`]. A failure reported after an
/// applied row update may leave the matrix partially reduced.
///
/// # Errors
///
/// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold exactly
/// one entry per column, or the reduction error.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn reduce_weak_popov_owned_reference<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
) -> Result<(), MatrixError> {
    if shifts.len() != matrix.columns {
        return Err(MatrixError::ShiftCount {
            columns: matrix.columns,
            shifts: shifts.len(),
        });
    }
    let mut adapter = MatrixRows { matrix };
    let mut scratch = crate::WeakPopovScratch::new();
    reduce_owned_basis_scratch::<F, _>(&mut adapter, shifts, &mut scratch)
}

/// Reduces the rows in place through per-entry polynomial row updates and
/// returns the unimodular witness of every row addition.
///
/// Serves as the owned-entry control for the slab reduction behind
/// [`PolynomialMatrix::reduce_weak_popov_tracked`]. A failure reported
/// after an applied row update may leave both matrices partially reduced.
///
/// # Errors
///
/// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold exactly
/// one entry per column, or the reduction error.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn reduce_weak_popov_tracked_owned_reference<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
) -> Result<PolynomialMatrix<F>, MatrixError> {
    if shifts.len() != matrix.columns {
        return Err(MatrixError::ShiftCount {
            columns: matrix.columns,
            shifts: shifts.len(),
        });
    }
    let mut transform = PolynomialMatrix::identity(matrix.rows)?;
    {
        let mut adapter = TrackedRows {
            matrix,
            transform: &mut transform,
        };
        let mut scratch = crate::WeakPopovScratch::new();
        reduce_owned_basis_scratch::<F, _>(&mut adapter, shifts, &mut scratch)?;
    }
    Ok(transform)
}

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
/// Row view borrowing target and pivot rows out of one backing vector.
///
/// `split_at_mut` yields disjoint borrows; the cost is one split per row
/// update with no copied coefficients.
struct MatrixRows<'a, F: FieldBuffer> {
    matrix: &'a mut PolynomialMatrix<F>,
}

impl<F: FieldBuffer> WeakPopovBasis<F> for MatrixRows<'_, F> {
    type Error = MatrixError;

    fn row_count(&self) -> usize {
        self.matrix.rows
    }

    fn column_count(&self, _row: usize) -> usize {
        self.matrix.columns
    }

    fn degree(&self, row: usize, column: usize) -> Option<usize> {
        self.matrix.entries[row * self.matrix.columns + column].degree()
    }

    fn coefficient(&self, row: usize, column: usize, degree: usize) -> Elem<F> {
        self.matrix.entries[row * self.matrix.columns + column].coefficient(degree)
    }

    fn add_scaled_shifted_assign(
        &mut self,
        target: usize,
        pivot: usize,
        scale: Elem<F>,
        shift: usize,
        _shifts: &[usize],
    ) -> Result<(), Self::Error> {
        let columns = self.matrix.columns;
        let (target_base, pivot_base) = (target * columns, pivot * columns);
        for column in 0..columns {
            let (target_entry, pivot_entry) = if target_base + column < pivot_base + column {
                let (lower, upper) = self.matrix.entries.split_at_mut(pivot_base + column);
                (&mut lower[target_base + column], &upper[0])
            } else {
                let (lower, upper) = self.matrix.entries.split_at_mut(target_base + column);
                (&mut upper[0], &lower[pivot_base + column])
            };
            target_entry.add_scaled_shifted_assign(scale, pivot_entry, shift)?;
        }
        Ok(())
    }
}

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
/// Row view updating the transformation witness before the basis rows.
///
/// The witness has the same row count as the basis, so the same
/// `split_at_mut` pattern borrows disjoint rows with no copied
/// coefficients.
struct TrackedRows<'a, F: FieldBuffer> {
    matrix: &'a mut PolynomialMatrix<F>,
    transform: &'a mut PolynomialMatrix<F>,
}

impl<F: FieldBuffer> WeakPopovBasis<F> for TrackedRows<'_, F> {
    type Error = MatrixError;

    fn row_count(&self) -> usize {
        self.matrix.rows
    }

    fn column_count(&self, _row: usize) -> usize {
        self.matrix.columns
    }

    fn degree(&self, row: usize, column: usize) -> Option<usize> {
        self.matrix.entries[row * self.matrix.columns + column].degree()
    }

    fn coefficient(&self, row: usize, column: usize, degree: usize) -> Elem<F> {
        self.matrix.entries[row * self.matrix.columns + column].coefficient(degree)
    }

    fn add_scaled_shifted_assign(
        &mut self,
        target: usize,
        pivot: usize,
        scale: Elem<F>,
        shift: usize,
        _shifts: &[usize],
    ) -> Result<(), Self::Error> {
        let rows = self.transform.rows;
        let (target_base, pivot_base) = (target * rows, pivot * rows);
        for column in 0..rows {
            let (target_entry, pivot_entry) = if target_base + column < pivot_base + column {
                let (lower, upper) = self.transform.entries.split_at_mut(pivot_base + column);
                (&mut lower[target_base + column], &upper[0])
            } else {
                let (lower, upper) = self.transform.entries.split_at_mut(target_base + column);
                (&mut upper[0], &lower[pivot_base + column])
            };
            target_entry.add_scaled_shifted_assign(scale, pivot_entry, shift)?;
        }
        let columns = self.matrix.columns;
        let (target_base, pivot_base) = (target * columns, pivot * columns);
        for column in 0..columns {
            let (target_entry, pivot_entry) = if target_base + column < pivot_base + column {
                let (lower, upper) = self.matrix.entries.split_at_mut(pivot_base + column);
                (&mut lower[target_base + column], &upper[0])
            } else {
                let (lower, upper) = self.matrix.entries.split_at_mut(target_base + column);
                (&mut upper[0], &lower[pivot_base + column])
            };
            target_entry.add_scaled_shifted_assign(scale, pivot_entry, shift)?;
        }
        Ok(())
    }
}
