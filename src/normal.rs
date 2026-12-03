//! Row Hermite form, Smith form, determinant, and polynomial inverse.
//!
//! The row Hermite form uses the leftmost-pivot convention: nonzero rows
//! first with pivots in strictly increasing columns, zeros below each
//! pivot, monic pivots, and entries above each pivot degree-reduced. The
//! Smith form is diagonal with monic invariant factors `d[i]` dividing
//! `d[i+1]` and zeros last. Both come with unimodular witnesses
//! (`U * A = H`, `U * A * V = D`); every elementary row and column
//! operation below is a transvection, swap, or nonzero-constant scaling,
//! hence unimodular with nonzero-constant determinant.
//!
//! The determinant keeps its field-valued unit: it is zero on singular
//! input and one for 0-by-0. The polynomial inverse exists only for a
//! unimodular square matrix (nonzero constant determinant) and is derived
//! from the transformation certificate; a rational inverse is a different
//! operation and outside this surface.
//!
//! [`hermite`] and [`smith`] hold the two form constructions, [`det`] the
//! determinant, inverse, and Leibniz oracle; this module holds the witness
//! types and the elementary row and column operations they share.

use poly_ring::poly::Polynomial;

use fgf::{Elem, FieldBuffer, FieldElem};

use crate::matrix::{MatrixError, PolynomialMatrix};

pub(crate) mod det;
pub(crate) mod hermite;
pub(crate) mod smith;

/// A row Hermite form with its left witness.
#[derive(Debug, Clone)]
pub struct HermiteForm<F: FieldBuffer> {
    /// Row Hermite form of the input.
    pub form: PolynomialMatrix<F>,
    /// Unimodular left witness with `witness * input = form`.
    pub witness: PolynomialMatrix<F>,
}

/// A Smith form with both witnesses.
#[derive(Debug, Clone)]
pub struct SmithForm<F: FieldBuffer> {
    /// Diagonal Smith form of the input.
    pub form: PolynomialMatrix<F>,
    /// Unimodular left witness.
    pub left: PolynomialMatrix<F>,
    /// Unimodular right witness with `left * input * right = form`.
    pub right: PolynomialMatrix<F>,
}

/// Elementary row and column operations mirrored into a witness.
impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Swaps two rows in place.
    fn swap_rows(&mut self, left: usize, right: usize) -> Result<(), MatrixError> {
        if left == right {
            return Ok(());
        }
        let (_, columns) = self.shape();
        for column in 0..columns {
            let left_entry = self.entry(left, column).cloned().unwrap_or_default();
            let right_entry = self.entry(right, column).cloned().unwrap_or_default();
            self.set_entry(left, column, right_entry)?;
            self.set_entry(right, column, left_entry)?;
        }
        Ok(())
    }

    /// Swaps two columns in place.
    fn swap_columns(&mut self, left: usize, right: usize) -> Result<(), MatrixError> {
        if left == right {
            return Ok(());
        }
        let (rows, _) = self.shape();
        for row in 0..rows {
            let left_entry = self.entry(row, left).cloned().unwrap_or_default();
            let right_entry = self.entry(row, right).cloned().unwrap_or_default();
            self.set_entry(row, left, right_entry)?;
            self.set_entry(row, right, left_entry)?;
        }
        Ok(())
    }

    /// Adds `scale * pivot` to `target`, mirroring into `witness`.
    fn add_row_multiple(
        &mut self,
        target: usize,
        pivot: usize,
        scale: &Polynomial<F>,
        witness: &mut PolynomialMatrix<F>,
        product: &mut Polynomial<F>,
    ) -> Result<(), MatrixError> {
        Self::add_scaled_row(self, target, pivot, scale, product)?;
        Self::add_scaled_row(witness, target, pivot, scale, product)
    }

    /// Adds `scale * pivot` to `target` in place, holding each multiple in
    /// the reusable `product`.
    fn add_scaled_row(
        matrix: &mut PolynomialMatrix<F>,
        target: usize,
        pivot: usize,
        scale: &Polynomial<F>,
        product: &mut Polynomial<F>,
    ) -> Result<(), MatrixError> {
        let (target_row, pivot_row) = matrix
            .row_pair_mut(target, pivot)
            .expect("target != pivot and both row indices are in bounds");
        for (entry, pivot_entry) in target_row.iter_mut().zip(pivot_row) {
            if pivot_entry.is_zero() {
                continue;
            }
            scale.multiply_into(pivot_entry, product)?;
            entry.add_assign(product)?;
        }
        Ok(())
    }

    /// Adds `scale * pivot_column` to `target_column`, mirroring into the
    /// right witness. Each multiple is held in the reusable `product`.
    fn add_column_multiple(
        &mut self,
        target: usize,
        pivot: usize,
        scale: &Polynomial<F>,
        witness: &mut PolynomialMatrix<F>,
        product: &mut Polynomial<F>,
    ) -> Result<(), MatrixError> {
        Self::add_scaled_column(self, target, pivot, scale, product)?;
        Self::add_scaled_column(witness, target, pivot, scale, product)
    }

    /// Adds `scale` times column `pivot` to column `target` in place,
    /// holding each multiple in the reusable `product`.
    fn add_scaled_column(
        matrix: &mut PolynomialMatrix<F>,
        target: usize,
        pivot: usize,
        scale: &Polynomial<F>,
        product: &mut Polynomial<F>,
    ) -> Result<(), MatrixError> {
        let (rows, _) = matrix.shape();
        for row in 0..rows {
            let Some(pivot_entry) = matrix.entry(row, pivot).filter(|entry| !entry.is_zero())
            else {
                continue;
            };
            scale.multiply_into(pivot_entry, product)?;
            let entries = matrix.row_mut(row).expect("row index is in bounds");
            if let Some(entry) = entries.get_mut(target) {
                entry.add_assign(product)?;
            }
        }
        Ok(())
    }

    /// Scales one row to monic, mirroring into an optional witness.
    fn scale_row_monic(
        form: &mut PolynomialMatrix<F>,
        witness: Option<&mut PolynomialMatrix<F>>,
        row: usize,
        column: usize,
    ) -> Result<(), MatrixError> {
        let entry = form.entry(row, column).cloned().unwrap_or_default();
        let Some(leading) = entry.leading_coefficient() else {
            return Ok(());
        };
        if leading == Elem::<F>::ONE {
            return Ok(());
        }
        let inverse = leading.inv();
        let (_, columns) = form.shape();
        for other in 0..columns {
            let mut target = form.entry(row, other).cloned().unwrap_or_default();
            target.scale_assign(inverse);
            form.set_entry(row, other, target)?;
        }
        if let Some(witness) = witness {
            let (witness_rows, _) = witness.shape();
            for other in 0..witness_rows {
                let mut target = witness.entry(row, other).cloned().unwrap_or_default();
                target.scale_assign(inverse);
                witness.set_entry(row, other, target)?;
            }
        }
        Ok(())
    }
}
