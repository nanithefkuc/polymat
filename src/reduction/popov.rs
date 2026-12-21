//! Ordered weak and canonical shifted Popov forms.
//!
//! Weak Popov form gives every nonzero row a distinct shifted leading
//! column. The ordered form sorts nonzero rows by increasing leading column
//! with zero rows last. The canonical row Popov form additionally makes
//! every pivot monic and reduces every other entry in each pivot column
//! below the pivot degree. Canonical output is invariant under unimodular
//! changes of generators: two generating matrices for the same row module
//! reduce to the same nonzero rows, up to zero-row padding.
//!
//! All three transformations are unimodular row operations. Ordering is a
//! row permutation; monic scaling multiplies a row by a nonzero constant;
//! column reduction subtracts polynomial multiples of pivot rows. The
//! optional witness `U` with `U * A = R` tracks each step.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::ReduceError;
use crate::matrix::{MatrixError, PolynomialMatrix};

/// Reusable polynomial buffers for division and product temporaries.
///
/// Each buffer retains capacity across uses; contents carry no meaning between
/// calls.
pub(crate) struct PolynomialScratch<F: FieldBuffer> {
    /// Quotient of the latest [`Polynomial::div_rem_into`].
    pub(crate) quotient: Polynomial<F>,
    /// Remainder of the latest [`Polynomial::div_rem_into`].
    pub(crate) remainder: Polynomial<F>,
    /// Product temporary.
    pub(crate) product: Polynomial<F>,
    /// Accumulator for sums of products.
    pub(crate) sum: Polynomial<F>,
}

impl<F: FieldBuffer> Default for PolynomialScratch<F> {
    fn default() -> Self {
        Self {
            quotient: Polynomial::zero(),
            remainder: Polynomial::zero(),
            product: Polynomial::zero(),
            sum: Polynomial::zero(),
        }
    }
}

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Sorts nonzero rows by increasing shifted leading column, zero rows
    /// last, returning the row permutation applied.
    ///
    /// The input must already be in shifted weak Popov form under `shifts`;
    /// the routine reads leading terms without verifying that precondition.
    /// The permutation maps output positions to input rows: `result[i]`
    /// identifies the input row at output position `i`.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] unless there is one shift per
    /// column, [`MatrixError::Reduction`] wrapping
    /// [`ReduceError::DegreeOverflow`] for shifted-degree overflow, and
    /// [`MatrixError::IndexOutOfBounds`] for invalid row-copy coordinates.
    pub fn order_weak_popov(&mut self, shifts: &[usize]) -> Result<Vec<usize>, MatrixError> {
        if shifts.len() != self.shape().1 {
            return Err(MatrixError::ShiftCount {
                columns: self.shape().1,
                shifts: shifts.len(),
            });
        }
        let (rows, columns) = self.shape();
        // Zero rows sort last via `usize::MAX`; nonzero rows sort by
        // increasing leading column, then shifted degree.
        let mut keys: Vec<(usize, usize, usize)> = Vec::with_capacity(rows);
        for row in 0..rows {
            match self.leading_key(row, shifts)? {
                None => keys.push((1, usize::MAX, usize::MAX)),
                Some((shifted, column)) => keys.push((0, column, shifted)),
            }
        }
        let mut permutation: Vec<usize> = (0..rows).collect();
        permutation.sort_by_key(|&row| keys[row]);
        let snapshot = self.clone();
        for (new, &old) in permutation.iter().enumerate() {
            for column in 0..columns {
                let entry = snapshot.entry(old, column).cloned().unwrap_or_default();
                self.set_entry(new, column, entry)?;
            }
        }
        Ok(permutation)
    }

    /// Reduces to canonical shifted row Popov form.
    ///
    /// Runs weak reduction, orders rows, makes every pivot monic, and
    /// reduces every other entry in each pivot column below the pivot
    /// degree, repeating until all pivot-column inequalities hold. Zero
    /// rows end last; rectangular and rank-deficient inputs keep their
    /// shape with zero-row padding.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`PolynomialMatrix::reduce_weak_popov`],
    /// plus polynomial division, multiplication, and addition errors from
    /// the column-reduction remainders (the divisor is never zero, so in
    /// practice these are degree or reservation failures).
    pub fn reduce_popov(&mut self, shifts: &[usize]) -> Result<(), MatrixError> {
        self.reduce_weak_popov(shifts)?;
        self.order_weak_popov(shifts)?;
        self.canonicalize_popov(shifts)
    }

    /// Reduces to canonical form with the unimodular witness `U * self = R`.
    ///
    /// Ordering permutes both matrices identically; monic scaling and
    /// column reduction apply the same elementary operation to each.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`PolynomialMatrix::reduce_popov`].
    pub fn reduce_popov_tracked(
        &mut self,
        shifts: &[usize],
    ) -> Result<PolynomialMatrix<F>, MatrixError> {
        let mut transform = self.reduce_weak_popov_tracked(shifts)?;
        self.apply_permutation_tracked(shifts, &mut transform)?;
        self.canonicalize_popov_tracked(shifts, &mut transform)?;
        Ok(transform)
    }

    /// Reports whether every nonzero row has a distinct shifted leading
    /// column.
    ///
    /// A shifted-degree overflow reports `false`.
    #[must_use]
    pub fn is_weak_popov(&self, shifts: &[usize]) -> bool {
        let (rows, columns) = self.shape();
        if shifts.len() != columns {
            return false;
        }
        if rows <= 1 || columns == 0 {
            return true;
        }
        if columns <= 64 {
            let mut seen = 0u64;
            for row in 0..rows {
                let key = self.leading_key(row, shifts).unwrap_or(None);
                if let Some((_, column)) = key {
                    let bit = 1u64 << column;
                    if seen & bit != 0 {
                        return false;
                    }
                    seen |= bit;
                }
            }
            return true;
        }
        let mut seen = alloc::vec![false; columns];
        for row in 0..rows {
            let key = self.leading_key(row, shifts).unwrap_or(None);
            if let Some((_, column)) = key {
                if seen[column] {
                    return false;
                }
                seen[column] = true;
            }
        }
        true
    }

    /// Reports whether the matrix is weak Popov with nonzero rows ordered
    /// by increasing leading column and zero rows last.
    ///
    /// A shifted-degree overflow reports `false`.
    #[must_use]
    pub fn is_ordered_weak_popov(&self, shifts: &[usize]) -> bool {
        if !self.is_weak_popov(shifts) {
            return false;
        }
        let (rows, _) = self.shape();
        let mut last_column: Option<usize> = None;
        let mut seen_zero = false;
        for row in 0..rows {
            let key = self.leading_key(row, shifts).unwrap_or(None);
            match key {
                None => seen_zero = true,
                Some((_, column)) => {
                    if seen_zero {
                        return false;
                    }
                    if last_column.is_some_and(|last| column <= last) {
                        return false;
                    }
                    last_column = Some(column);
                }
            }
        }
        true
    }

    /// Reports whether the matrix is canonical row Popov: ordered weak
    /// Popov with monic pivots and every other entry in each pivot column
    /// strictly below the pivot degree.
    ///
    /// A shifted-degree overflow reports `false`.
    #[must_use]
    pub fn is_popov(&self, shifts: &[usize]) -> bool {
        if !self.is_ordered_weak_popov(shifts) {
            return false;
        }
        let (rows, _) = self.shape();
        for pivot in 0..rows {
            let Ok(key) = self.leading_key(pivot, shifts) else {
                return false;
            };
            let Some((_, pivot_column)) = key else {
                continue;
            };
            let Some(pivot_entry) = self.entry(pivot, pivot_column) else {
                return false;
            };
            if pivot_entry.leading_coefficient() != Some(Elem::<F>::ONE) {
                return false;
            }
            let Some(pivot_degree) = pivot_entry.degree() else {
                continue;
            };
            for row in 0..rows {
                if row == pivot {
                    continue;
                }
                if self
                    .entry(row, pivot_column)
                    .and_then(Polynomial::degree)
                    .is_some_and(|degree| degree >= pivot_degree)
                {
                    return false;
                }
            }
        }
        true
    }

    /// Returns the predictable degree of `combination`: the maximum over
    /// nonzero rows of `shifted row degree + combination degree`.
    ///
    /// Applies to combinations of nonzero reduced rows; it is not a
    /// guarantee of an arbitrary generating matrix.
    #[must_use]
    pub fn predictable_degree(
        &self,
        shifts: &[usize],
        combination: &[Polynomial<F>],
    ) -> Option<usize> {
        let (rows, _) = self.shape();
        let mut best: Option<usize> = None;
        for (row, factor) in combination.iter().enumerate().take(rows) {
            if factor.is_zero() {
                continue;
            }
            let Ok(Some((shifted, _))) = self.leading_key(row, shifts) else {
                continue;
            };
            let candidate = shifted.checked_add(factor.degree()?)?;
            if best.is_none_or(|current| candidate > current) {
                best = Some(candidate);
            }
        }
        best
    }

    fn leading_key(
        &self,
        row: usize,
        shifts: &[usize],
    ) -> Result<Option<(usize, usize)>, MatrixError> {
        let (_, columns) = self.shape();
        let mut best: Option<(usize, usize)> = None;
        for (column, &shift) in shifts.iter().enumerate().take(columns) {
            let Some(entry) = self.entry(row, column) else {
                continue;
            };
            let Some(degree) = entry.degree() else {
                continue;
            };
            let shifted = degree.checked_add(shift).ok_or(MatrixError::Reduction(
                ReduceError::DegreeOverflow { degree, shift },
            ))?;
            if best.is_none_or(|(best_shifted, best_column)| {
                (shifted, column) > (best_shifted, best_column)
            }) {
                best = Some((shifted, column));
            }
        }
        Ok(best)
    }

    fn canonicalize_popov(&mut self, shifts: &[usize]) -> Result<(), MatrixError> {
        self.canonicalize_popov_inner(shifts, None)
    }

    fn apply_permutation_tracked(
        &mut self,
        shifts: &[usize],
        transform: &mut PolynomialMatrix<F>,
    ) -> Result<Vec<usize>, MatrixError> {
        let permutation = self.order_weak_popov(shifts)?;
        let snapshot = transform.clone();
        let (rows, _) = transform.shape();
        for (new, &old) in permutation.iter().enumerate().take(rows) {
            for column in 0..rows {
                let entry = snapshot.entry(old, column).cloned().unwrap_or_default();
                transform.set_entry(new, column, entry)?;
            }
        }
        Ok(permutation)
    }

    fn canonicalize_popov_tracked(
        &mut self,
        shifts: &[usize],
        transform: &mut PolynomialMatrix<F>,
    ) -> Result<(), MatrixError> {
        self.canonicalize_popov_inner(shifts, Some(transform))
    }

    fn canonicalize_popov_inner(
        &mut self,
        shifts: &[usize],
        mut transform: Option<&mut PolynomialMatrix<F>>,
    ) -> Result<(), MatrixError> {
        let (rows, _) = self.shape();
        let mut scratch = PolynomialScratch::default();
        let mut pivots: Vec<(usize, usize, usize)> = Vec::with_capacity(rows);
        loop {
            pivots.clear();
            for row in 0..rows {
                if let Some((_, column)) = self.leading_key(row, shifts)? {
                    let degree = self
                        .entry(row, column)
                        .and_then(Polynomial::degree)
                        .unwrap_or(0);
                    pivots.push((row, column, degree));
                }
            }
            // Monic normalization first: scaling preserves shifted degrees.
            let mut changed = false;
            for &(row, column, _) in &pivots {
                if self.scale_pivot_monic(row, column, transform.as_deref_mut()) {
                    changed = true;
                }
            }
            if changed {
                continue;
            }
            // Column reduction: eliminate entries at or above pivot degree.
            let mut reduced = false;
            for &(pivot, pivot_column, pivot_degree) in &pivots {
                if self
                    .entry(pivot, pivot_column)
                    .is_none_or(Polynomial::is_zero)
                {
                    continue;
                }
                for row in 0..rows {
                    if row == pivot {
                        continue;
                    }
                    if self.reduce_row_against_pivot(
                        row,
                        pivot,
                        pivot_column,
                        pivot_degree,
                        transform.as_deref_mut(),
                        &mut scratch,
                    )? {
                        reduced = true;
                    }
                }
            }
            if !reduced {
                return Ok(());
            }
        }
    }

    /// Scales one pivot row to monic in place, mirroring into `transform` when
    /// given.
    ///
    /// Returns whether the row changed.
    fn scale_pivot_monic(
        &mut self,
        row: usize,
        column: usize,
        transform: Option<&mut PolynomialMatrix<F>>,
    ) -> bool {
        let Some(leading) = self
            .entry(row, column)
            .and_then(Polynomial::leading_coefficient)
        else {
            return false;
        };
        if leading == Elem::<F>::ONE {
            return false;
        }
        let inverse = leading.inv();
        if let Some(entries) = self.row_mut(row) {
            for entry in entries {
                if !entry.is_zero() {
                    entry.scale_assign(inverse);
                }
            }
        }
        if let Some(transform) = transform
            && let Some(entries) = transform.row_mut(row)
        {
            for entry in entries {
                if !entry.is_zero() {
                    entry.scale_assign(inverse);
                }
            }
        }
        true
    }

    /// Reduces one row against a pivot row, mirroring into `transform` when
    /// given. Returns whether the row changed.
    ///
    /// # Errors
    ///
    /// Returns polynomial division errors and [`MatrixError`] index errors.
    fn reduce_row_against_pivot(
        &mut self,
        row: usize,
        pivot: usize,
        pivot_column: usize,
        pivot_degree: usize,
        transform: Option<&mut PolynomialMatrix<F>>,
        scratch: &mut PolynomialScratch<F>,
    ) -> Result<bool, MatrixError> {
        let (target_row, pivot_row) = self
            .row_pair_mut(row, pivot)
            .expect("row != pivot and both row indices are in bounds");
        let Some(degree) = target_row[pivot_column].degree() else {
            return Ok(false);
        };
        if degree < pivot_degree {
            return Ok(false);
        }
        let PolynomialScratch {
            quotient,
            remainder,
            product,
            ..
        } = scratch;
        target_row[pivot_column]
            .div_rem_into(&pivot_row[pivot_column], quotient, remainder)
            .map_err(MatrixError::from_nonzero_divisor)?;
        if quotient.is_zero() {
            return Ok(false);
        }
        for (target, pivot_entry) in target_row.iter_mut().zip(pivot_row.iter()) {
            if pivot_entry.is_zero() {
                continue;
            }
            quotient.multiply_into(pivot_entry, product)?;
            target.add_scaled_assign(Elem::<F>::ONE.neg(), product)?;
        }
        if let Some(transform) = transform {
            let (target_row, pivot_row) = transform
                .row_pair_mut(row, pivot)
                .expect("row != pivot and both witness row indices are in bounds");
            for (target, pivot_entry) in target_row.iter_mut().zip(pivot_row.iter()) {
                if pivot_entry.is_zero() {
                    continue;
                }
                quotient.multiply_into(pivot_entry, product)?;
                target.add_scaled_assign(Elem::<F>::ONE.neg(), product)?;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::prime::Mersenne31;

    #[test]
    fn is_weak_popov_handles_more_than_64_columns() {
        let cols = 66usize;
        let one = Polynomial::<Mersenne31>::one().unwrap();
        let mut mat = PolynomialMatrix::<Mersenne31>::zeros(3, cols).unwrap();
        mat.set_entry(0, 0, one.clone()).unwrap();
        mat.set_entry(1, 65, one.clone()).unwrap();
        let shifts = alloc::vec![0usize; cols];
        assert!(mat.is_weak_popov(&shifts));
        mat.set_entry(2, 65, one).unwrap();
        assert!(!mat.is_weak_popov(&shifts));
    }
}
