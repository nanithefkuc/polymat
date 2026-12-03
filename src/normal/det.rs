//! Determinant, polynomial inverse, and the Leibniz minor oracle.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::matrix::{MatrixError, PolynomialMatrix};
use crate::reduction::popov::PolynomialScratch;

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Returns the determinant of a square matrix with its field unit.
    ///
    /// Zero on singular input; one for 0-by-0. Computed by Bareiss
    /// fraction-free elimination with swap-sign tracking: each row swap
    /// negates the determinant, and every division is exact over Fq\[x\].
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] for a non-square input,
    /// plus polynomial errors.
    pub fn determinant(&self) -> Result<Polynomial<F>, MatrixError> {
        let (rows, columns) = self.shape();
        if rows != columns {
            return Err(MatrixError::DimensionMismatch {
                context: "polynomial determinant shape",
                expected: rows,
                found: columns,
            });
        }
        if rows == 0 {
            return Polynomial::one().map_err(MatrixError::Polynomial);
        }
        // Bareiss fraction-free elimination: work[i,j] = (work[i,j] *
        // prev - work[i,k] * work[k,j]) / prev_prev, exact at every step
        // over the GCD domain Fq[x]. Row swaps negate the determinant.
        let mut work = self.clone();
        let mut scratch = PolynomialScratch::default();
        let mut sign = Elem::<F>::ONE;
        let mut previous = Polynomial::one().map_err(MatrixError::Polynomial)?;
        for pivot in 0..rows {
            let mut selected: Option<usize> = None;
            for row in pivot..rows {
                if selected.is_none()
                    && work.entry(row, pivot).is_some_and(|entry| !entry.is_zero())
                {
                    selected = Some(row);
                    break;
                }
            }
            let Some(selected_row) = selected else {
                return Ok(Polynomial::zero());
            };
            if selected_row != pivot {
                work.swap_rows(pivot, selected_row)?;
                sign = sign.neg();
            }
            let pivot_entry = work.entry(pivot, pivot).cloned().unwrap_or_default();
            for row in pivot + 1..rows {
                for column in pivot + 1..columns {
                    let zero = Polynomial::zero();
                    let entry = work.entry(row, column).unwrap_or(&zero);
                    let sub = work.entry(row, pivot).unwrap_or(&zero);
                    let factor = work.entry(pivot, column).unwrap_or(&zero);
                    entry.multiply_into(&pivot_entry, &mut scratch.sum)?;
                    sub.multiply_into(factor, &mut scratch.product)?;
                    scratch
                        .sum
                        .add_scaled_assign(Elem::<F>::ONE.neg(), &scratch.product)?;
                    let exact = scratch
                        .sum
                        .divide_exact(&previous)
                        .map_err(MatrixError::from_exact_division)?;
                    work.set_entry(row, column, exact)?;
                }
            }
            for row in pivot + 1..rows {
                work.set_entry(row, pivot, Polynomial::zero())?;
            }
            previous = pivot_entry;
        }
        let mut determinant = work
            .entry(rows - 1, columns - 1)
            .cloned()
            .unwrap_or_default();
        determinant.scale_assign(sign);
        Ok(determinant)
    }

    /// Returns a polynomial inverse, or `Ok(None)` for non-unimodular input.
    ///
    /// The inverse satisfies `left * self = I` and `self * left = I`.
    ///
    /// Derives the inverse from the Hermite witness: when the form is the
    /// identity, the witness is the inverse. A non-identity form (or a
    /// non-constant determinant) reports non-invertibility without error.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] for a non-square input,
    /// plus polynomial errors.
    pub fn polynomial_inverse(&self) -> Result<Option<PolynomialMatrix<F>>, MatrixError> {
        let (rows, columns) = self.shape();
        if rows != columns {
            return Err(MatrixError::DimensionMismatch {
                context: "polynomial inverse shape",
                expected: rows,
                found: columns,
            });
        }
        let determinant = self.determinant()?;
        let is_constant = determinant.degree().is_none_or(|degree| degree == 0);
        if determinant.is_zero() || !is_constant {
            return Ok(None);
        }
        let hermite = self.hermite_form()?;
        for row in 0..rows {
            for column in 0..columns {
                let entry = hermite.form.entry(row, column).cloned().unwrap_or_default();
                let expected = row == column;
                if entry.is_one() != expected || (!expected && !entry.is_zero()) {
                    return Ok(None);
                }
            }
        }
        Ok(Some(hermite.witness))
    }
}

/// Returns the Leibniz determinant of a tiny square matrix: the signed
/// sum over all permutations.
///
/// A differential oracle for [`PolynomialMatrix::determinant`] on small
/// inputs; reachable only through the `internals` facade. Production code
/// paths use Bareiss elimination.
///
/// # Errors
///
/// Returns [`MatrixError::DimensionMismatch`] for a non-square or large
/// input (more than 6 rows), plus polynomial errors.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn leibniz_determinant<F: FieldBuffer>(
    matrix: &PolynomialMatrix<F>,
) -> Result<Polynomial<F>, MatrixError> {
    let (rows, columns) = matrix.shape();
    if rows != columns {
        return Err(MatrixError::DimensionMismatch {
            context: "leibniz determinant shape",
            expected: rows,
            found: columns,
        });
    }
    if rows > 6 {
        return Err(MatrixError::DimensionMismatch {
            context: "leibniz determinant size",
            expected: 6,
            found: rows,
        });
    }
    if rows == 0 {
        return Polynomial::one().map_err(MatrixError::Polynomial);
    }
    let mut total = Polynomial::zero();
    let mut permutation: Vec<usize> = (0..rows).collect();
    loop {
        let mut term = Polynomial::one().map_err(MatrixError::Polynomial)?;
        for (row, &column) in permutation.iter().enumerate() {
            let entry = matrix.entry(row, column).cloned().unwrap_or_default();
            term = term.multiply(&entry)?;
        }
        if permutation_sign(&permutation) < 0 {
            term.scale_assign(Elem::<F>::ONE.neg());
        }
        total.add_assign(&term)?;
        if !next_permutation(&mut permutation) {
            break;
        }
    }
    Ok(total)
}

/// Returns the monic gcd of all k-by-k minors of `matrix`: the k-th
/// determinantal divisor, an independent check of Smith invariant factors.
///
/// Evaluated through the Leibniz oracle, so sizes above 6 rows report the
/// oracle's shape error. Reachable only through the `internals` facade.
///
/// # Errors
///
/// Returns [`MatrixError::DimensionMismatch`] for an out-of-range `size`,
/// plus polynomial errors.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn minor_gcd<F: FieldBuffer>(
    matrix: &PolynomialMatrix<F>,
    size: usize,
) -> Result<Polynomial<F>, MatrixError> {
    let (rows, columns) = matrix.shape();
    let limit = rows.min(columns);
    if size == 0 {
        // The smallest minor is one-by-one.
        return Err(MatrixError::DimensionMismatch {
            context: "minor gcd size",
            expected: 1,
            found: 0,
        });
    }
    if size > limit {
        return Err(MatrixError::DimensionMismatch {
            context: "minor gcd size",
            expected: limit,
            found: size,
        });
    }
    let mut accumulator: Option<Polynomial<F>> = None;
    for row_set in combinations(rows, size) {
        for column_set in combinations(columns, size) {
            let mut entries = Vec::with_capacity(size * size);
            for &row in &row_set {
                for &column in &column_set {
                    entries.push(matrix.entry(row, column).cloned().unwrap_or_default());
                }
            }
            let minor = PolynomialMatrix::from_entries(size, size, entries)?;
            let determinant = leibniz_determinant(&minor)?;
            accumulator = Some(match accumulator {
                None => determinant.monic(),
                Some(current) => current.gcd(&determinant)?,
            });
        }
    }
    Ok(accumulator.unwrap_or_default().monic())
}

/// Returns all k-subsets of `0..count` in lexicographic order.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
fn combinations(count: usize, size: usize) -> Vec<Vec<usize>> {
    let mut result = Vec::new();
    let mut current: Vec<usize> = (0..size).collect();
    if size > count {
        return result;
    }
    if size == 0 {
        result.push(Vec::new());
        return result;
    }
    loop {
        result.push(current.clone());
        let mut index = size;
        for candidate in (0..size).rev() {
            if current[candidate] + size - candidate < count {
                index = candidate;
                break;
            }
        }
        if index == size {
            break;
        }
        current[index] += 1;
        for next in index + 1..size {
            current[next] = current[next - 1] + 1;
        }
    }
    result
}

/// Returns the sign of a permutation: +1 or -1.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
fn permutation_sign(permutation: &[usize]) -> i32 {
    let mut inversions = 0usize;
    for (i, &left) in permutation.iter().enumerate() {
        for &right in &permutation[i + 1..] {
            if left > right {
                inversions += 1;
            }
        }
    }
    if inversions.is_multiple_of(2) { 1 } else { -1 }
}

/// Advances a permutation lexicographically; returns whether one exists.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
fn next_permutation(permutation: &mut [usize]) -> bool {
    let count = permutation.len();
    if count < 2 {
        return false;
    }
    let mut pivot: Option<usize> = None;
    for index in (0..count - 1).rev() {
        if permutation[index] < permutation[index + 1] {
            pivot = Some(index);
            break;
        }
    }
    let Some(pivot) = pivot else {
        return false;
    };
    for index in (pivot + 1..count).rev() {
        if permutation[index] > permutation[pivot] {
            permutation.swap(index, pivot);
            break;
        }
    }
    permutation[pivot + 1..].reverse();
    true
}
