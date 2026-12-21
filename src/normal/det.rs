//! Determinant, polynomial inverse, and the Leibniz minor oracle.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::matrix::{MatrixError, PolynomialMatrix};
use crate::reduction::popov::PolynomialScratch;

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Returns the determinant of a square matrix with its field unit.
    ///
    /// Zero on singular input; one for 0-by-0. Sizes up to 4 rows use
    /// division-free expansion: the 2-by-2 minor formula, cofactor
    /// expansion along the first row, and a Laplace expansion along the
    /// first two rows with their complementary minors. Larger sizes use
    /// Bareiss fraction-free elimination with swap-sign tracking: each row
    /// swap negates the determinant, and every division is exact over
    /// Fq\[x\].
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
        let mut scratch = PolynomialScratch::default();
        match rows {
            0 => Polynomial::one().map_err(MatrixError::Polynomial),
            1 => Ok(self.entry(0, 0).cloned().unwrap_or_default()),
            2 => {
                let mut total = Polynomial::zero();
                minor_2x2_into(
                    self.at(0, 0),
                    self.at(0, 1),
                    self.at(1, 0),
                    self.at(1, 1),
                    &mut scratch.product,
                    &mut total,
                )?;
                Ok(total)
            }
            3 => {
                let mut total = Polynomial::zero();
                let mut cofactor = Polynomial::zero();
                let complementary = [[1, 2], [0, 2], [0, 1]];
                for (column, sign) in [
                    (0, Elem::<F>::ONE),
                    (1, Elem::<F>::ONE.neg()),
                    (2, Elem::<F>::ONE),
                ] {
                    let [first, second] = complementary[column];
                    let head = self.at(0, column);
                    if head.is_zero() {
                        continue;
                    }
                    minor_2x2_into(
                        self.at(1, first),
                        self.at(1, second),
                        self.at(2, first),
                        self.at(2, second),
                        &mut scratch.product,
                        &mut cofactor,
                    )?;
                    if cofactor.is_zero() {
                        continue;
                    }
                    head.multiply_into(&cofactor, &mut scratch.product)?;
                    total.add_scaled_assign(sign, &scratch.product)?;
                }
                Ok(total)
            }
            4 => {
                // Laplace expansion along rows 0 and 1: each 2-by-2 minor
                // on columns (c0, c1) pairs with the complementary minor
                // (d0, d1) on rows 2 and 3, signed by (-1)^(1 + c0 + c1).
                let mut total = Polynomial::zero();
                let mut top = Polynomial::zero();
                let mut bottom = Polynomial::zero();
                for (c0, c1, d0, d1) in [
                    (0, 1, 2, 3),
                    (0, 2, 1, 3),
                    (0, 3, 1, 2),
                    (1, 2, 0, 3),
                    (1, 3, 0, 2),
                    (2, 3, 0, 1),
                ] {
                    minor_2x2_into(
                        self.at(0, c0),
                        self.at(0, c1),
                        self.at(1, c0),
                        self.at(1, c1),
                        &mut scratch.product,
                        &mut top,
                    )?;
                    if top.is_zero() {
                        continue;
                    }
                    minor_2x2_into(
                        self.at(2, d0),
                        self.at(2, d1),
                        self.at(3, d0),
                        self.at(3, d1),
                        &mut scratch.product,
                        &mut bottom,
                    )?;
                    if bottom.is_zero() {
                        continue;
                    }
                    top.multiply_into(&bottom, &mut scratch.product)?;
                    let sign = if (c0 + c1) % 2 == 1 {
                        Elem::<F>::ONE
                    } else {
                        Elem::<F>::ONE.neg()
                    };
                    total.add_scaled_assign(sign, &scratch.product)?;
                }
                Ok(total)
            }
            _ => self.bareiss_determinant(rows, columns, scratch),
        }
    }

    /// Returns the determinant of a square matrix of at least 5 rows by
    /// Bareiss fraction-free elimination.
    fn bareiss_determinant(
        &self,
        rows: usize,
        columns: usize,
        mut scratch: PolynomialScratch<F>,
    ) -> Result<Polynomial<F>, MatrixError> {
        // work[i,j] <- (work[i,j] * work[k,k] - work[i,k] * work[k,j]) / p,
        // where p is the pivot of step k-1 and one at step 0. Every
        // quotient is a minor of the input up to sign, so each division is
        // exact. Entries left of the active column are never read again.
        let mut work = self.clone();
        let mut sign = Elem::<F>::ONE;
        let mut previous = Polynomial::one().map_err(MatrixError::Polynomial)?;
        for pivot in 0..rows - 1 {
            // The lowest-degree nonzero entry keeps the pivot column
            // products short.
            let mut selected: Option<(usize, usize)> = None;
            for row in pivot..rows {
                let Some(entry) = work.entry(row, pivot) else {
                    continue;
                };
                let Some(degree) = entry.degree() else {
                    continue;
                };
                if selected.is_none_or(|(current, _)| degree < current) {
                    selected = Some((degree, row));
                }
            }
            let Some((_, selected_row)) = selected else {
                return Ok(Polynomial::zero());
            };
            if selected_row != pivot {
                work.swap_rows(pivot, selected_row)?;
                sign = sign.neg();
            }
            let pivot_entry = work.entry(pivot, pivot).cloned().unwrap_or_default();
            let scale = match previous.degree() {
                Some(0) => Some(FieldElem::inv(previous.coefficient(0))),
                _ => None,
            };
            for row in pivot + 1..rows {
                let (pivot_row, target) = work
                    .row_pair_mut(pivot, row)
                    .expect("pivot and target rows are distinct and in bounds");
                for column in pivot + 1..columns {
                    target[column].multiply_into(&pivot_row[pivot], &mut scratch.sum)?;
                    target[pivot].multiply_into(&pivot_row[column], &mut scratch.product)?;
                    scratch
                        .sum
                        .add_scaled_assign(Elem::<F>::ONE.neg(), &scratch.product)?;
                    if previous.is_one() {
                        core::mem::swap(&mut target[column], &mut scratch.sum);
                    } else if let Some(scale) = scale {
                        scratch.sum.scale_assign(scale);
                        core::mem::swap(&mut target[column], &mut scratch.sum);
                    } else {
                        scratch
                            .sum
                            .div_rem_into(&previous, &mut scratch.quotient, &mut scratch.remainder)
                            .map_err(MatrixError::from_nonzero_divisor)?;
                        debug_assert!(
                            scratch.remainder.is_zero(),
                            "Bareiss elimination divides exactly by its prior nonzero pivot"
                        );
                        core::mem::swap(&mut target[column], &mut scratch.quotient);
                    }
                }
            }
            previous = pivot_entry;
        }
        let last = work
            .row_mut(rows - 1)
            .and_then(|row| row.last_mut())
            .expect("a square matrix of at least five rows has a last entry");
        let mut determinant = core::mem::replace(last, Polynomial::zero());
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

/// Writes `a * d - b * c`, the determinant of a 2-by-2 polynomial block, into
/// `out`, reusing `product` as scratch.
pub(crate) fn minor_2x2_into<F: FieldBuffer>(
    a: &Polynomial<F>,
    b: &Polynomial<F>,
    c: &Polynomial<F>,
    d: &Polynomial<F>,
    product: &mut Polynomial<F>,
    out: &mut Polynomial<F>,
) -> Result<(), MatrixError> {
    a.multiply_into(d, out)?;
    if !b.is_zero() && !c.is_zero() {
        b.multiply_into(c, product)?;
        out.add_scaled_assign(Elem::<F>::ONE.neg(), product)?;
    }
    Ok(())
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
