//! Certified rank, kernels, membership, and exact solving over Fq\[x\].
//!
//! Tracked reduction produces `U * A = R` with `U` unimodular. Rows of `U`
//! matching zero rows of `R` span the left kernel. Kernel shifts index the
//! returned vectors' coordinates: input rows for the left kernel, input
//! columns for the right kernel. Right kernels and column solves transpose
//! through the row operations; rank is over Fq(x), while witnesses carry
//! Fq[x] coefficients. Reduced-input queries state their own preconditions.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::matrix::{MatrixError, PolynomialMatrix};

use crate::normal::det::minor_2x2_into;
use crate::reduction::popov::PolynomialScratch;

/// Row-module membership of `target` in the rows of `basis`.
#[derive(Debug, Clone)]
pub struct MembershipWitness<F: FieldBuffer> {
    /// Coefficients with `sum_i quotients[i] * basis[i] == target`.
    pub quotients: Vec<Polynomial<F>>,
}

/// A polynomial solution of `matrix * solution == target`.
#[derive(Debug, Clone)]
pub struct ExactSolution<F: FieldBuffer> {
    /// One particular polynomial solution.
    pub particular: Vec<Polynomial<F>>,
    /// Basis of the complete right-kernel module; empty when the solution
    /// is unique.
    pub kernel: PolynomialMatrix<F>,
}

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Returns the rank over Fq(x): the count of nonzero rows after
    /// shifted weak Popov reduction.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] unless `shifts` has one entry per
    /// input column, [`MatrixError::Reduction`] for reducer failures, and
    /// [`MatrixError::Polynomial`] for polynomial row-update failures.
    pub fn rank_weak_popov(&self, shifts: &[usize]) -> Result<usize, MatrixError> {
        let mut reduced = self.clone();
        reduced.reduce_weak_popov(shifts)?;
        Ok(reduced.nonzero_row_count())
    }

    /// Returns the shifted row degree of every row, or `None` for a zero
    /// row: the maximum of `degree + shift` over the row entries.
    ///
    /// The input must already be reduced; the query reads leading terms
    /// without verifying that precondition.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold
    /// exactly one entry per column, or the reduction error when a
    /// `degree + shift` sum overflows `usize`.
    pub fn shifted_row_degrees(&self, shifts: &[usize]) -> Result<Vec<Option<usize>>, MatrixError> {
        let (_, columns) = self.shape();
        if shifts.len() != columns {
            return Err(MatrixError::ShiftCount {
                columns,
                shifts: shifts.len(),
            });
        }
        let mut degrees = Vec::with_capacity(self.shape().0);
        for row in 0..self.shape().0 {
            degrees.push(self.checked_shifted_row_degree(row, shifts)?);
        }
        Ok(degrees)
    }

    /// Returns the `(column, shifted degree)` pivot of every row, or `None`
    /// for a zero row.
    ///
    /// The input must already be reduced; the query reads leading terms
    /// without verifying that precondition. Minimal-row selection for a
    /// consuming algorithm belongs to the engine.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold
    /// exactly one entry per column, or the reduction error when a
    /// `degree + shift` sum overflows `usize`.
    pub fn pivot_profile(
        &self,
        shifts: &[usize],
    ) -> Result<Vec<Option<(usize, usize)>>, MatrixError> {
        let (_, columns) = self.shape();
        if shifts.len() != columns {
            return Err(MatrixError::ShiftCount {
                columns,
                shifts: shifts.len(),
            });
        }
        let mut profile = Vec::with_capacity(self.shape().0);
        for row in 0..self.shape().0 {
            profile.push(self.checked_leading_key(row, shifts)?);
        }
        Ok(profile)
    }

    /// Returns a basis of the left kernel: every row `k` of the output
    /// satisfies `k * self == 0`.
    ///
    /// The output has one row per kernel generator and `m` columns, where
    /// `m` is the input row count; it is empty when the rows are
    /// independent. Completeness is certified by the tracked reduction:
    /// `U * A = R` with `U` unimodular, so the rows of `U` matching zero
    /// rows of `R` generate the entire kernel. The generators reduce to
    /// shifted weak Popov form under `shifts`, which carries one entry
    /// per kernel coordinate (`m` entries).
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold
    /// exactly one entry per input row, plus the same reduction errors as
    /// [`PolynomialMatrix::reduce_weak_popov_tracked`].
    pub fn left_kernel_weak_popov(
        &self,
        shifts: &[usize],
    ) -> Result<PolynomialMatrix<F>, MatrixError> {
        let rows = self.shape().0;
        if shifts.len() != rows {
            return Err(MatrixError::ShiftCount {
                columns: rows,
                shifts: shifts.len(),
            });
        }
        self.clone().into_left_kernel_weak_popov(shifts)
    }

    /// Consumes `self` into its left kernel in place of the clone
    /// [`PolynomialMatrix::left_kernel_weak_popov`] reduces; callers
    /// validate `shifts.len() == self.shape().0` first.
    fn into_left_kernel_weak_popov(
        self,
        shifts: &[usize],
    ) -> Result<PolynomialMatrix<F>, MatrixError> {
        let rows = self.shape().0;
        let mut reduced = self;
        let reduction_shifts = alloc::vec![0; reduced.shape().1];
        let transform = reduced.reduce_weak_popov_tracked(&reduction_shifts)?;
        let mut generators = Vec::new();
        for row in 0..reduced.shape().0 {
            if reduced.row_is_zero(row) {
                for column in 0..rows {
                    generators.push(transform.entry(row, column).cloned().unwrap_or_default());
                }
            }
        }
        if generators.is_empty() {
            return PolynomialMatrix::zeros(0, rows);
        }
        let rows_out = generators.len() / rows.max(1);
        let mut kernel = PolynomialMatrix::from_entries(rows_out, rows, generators)?;
        kernel.reduce_weak_popov(shifts)?;
        Ok(kernel)
    }

    /// Returns right-kernel vectors stored as rows of the output.
    ///
    /// Each output row transposes to a column vector annihilated by `self`.
    ///
    /// The output has one row per kernel generator and `n` columns, where
    /// independent. The generators reduce under `shifts`, which carries
    /// one entry per kernel coordinate (`n` entries). A full-rank 2-by-3
    /// input has a one-dimensional kernel, returned as the signed 2-by-2
    /// minors of its rows divided by their common gcd.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold
    /// exactly one entry per input column, plus the same errors as
    /// [`PolynomialMatrix::left_kernel_weak_popov`].
    pub fn right_kernel_weak_popov(
        &self,
        shifts: &[usize],
    ) -> Result<PolynomialMatrix<F>, MatrixError> {
        let (rows, columns) = self.shape();
        if shifts.len() != columns {
            return Err(MatrixError::ShiftCount {
                columns,
                shifts: shifts.len(),
            });
        }
        if (rows, columns) == (2, 3) {
            let at = |row, column| self.at(row, column);
            let mut scratch = PolynomialScratch::default();
            let mut minors = [Polynomial::zero(), Polynomial::zero(), Polynomial::zero()];
            minor_2x2_into(
                at(0, 1),
                at(0, 2),
                at(1, 1),
                at(1, 2),
                &mut scratch.product,
                &mut minors[0],
            )?;
            minor_2x2_into(
                at(0, 2),
                at(0, 0),
                at(1, 2),
                at(1, 0),
                &mut scratch.product,
                &mut minors[1],
            )?;
            minor_2x2_into(
                at(0, 0),
                at(0, 1),
                at(1, 0),
                at(1, 1),
                &mut scratch.product,
                &mut minors[2],
            )?;
            if minors.iter().any(|minor| !minor.is_zero()) {
                // The minors span the one-dimensional kernel of a
                // full-rank input and generate a primitive basis once
                // their common gcd is divided out.
                if !minors.iter().any(|minor| minor.degree() == Some(0)) {
                    let mut common = Polynomial::zero();
                    for minor in minors.iter().filter(|minor| !minor.is_zero()) {
                        common = if common.is_zero() {
                            minor.clone()
                        } else {
                            common.gcd(minor).map_err(MatrixError::Polynomial)?
                        };
                        if common.degree() == Some(0) {
                            break;
                        }
                    }
                    if common.degree().is_some_and(|degree| degree > 0) {
                        for minor in minors.iter_mut().filter(|minor| !minor.is_zero()) {
                            minor
                                .div_rem_into(
                                    &common,
                                    &mut scratch.quotient,
                                    &mut scratch.remainder,
                                )
                                .map_err(MatrixError::from_nonzero_divisor)?;
                            debug_assert!(
                                scratch.remainder.is_zero(),
                                "gcd divides each minor exactly"
                            );
                            core::mem::swap(minor, &mut scratch.quotient);
                        }
                    }
                }
                for (minor, &shift) in minors.iter().zip(shifts.iter()) {
                    let Some(degree) = minor.degree() else {
                        continue;
                    };
                    degree.checked_add(shift).ok_or(MatrixError::Reduction(
                        crate::ReduceError::DegreeOverflow { degree, shift },
                    ))?;
                }
                let [k0, k1, k2] = minors;
                return PolynomialMatrix::from_entries(1, columns, alloc::vec![k0, k1, k2]);
            }
        }
        self.transposed()?.into_left_kernel_weak_popov(shifts)
    }

    /// Returns polynomial quotients with `sum_i quotients[i] * self[i] ==
    /// target` for arbitrary generator rows, or `Ok(None)` when `target`
    /// lies outside the generated row module.
    ///
    /// The routine reduces a copy of the input with a tracked transform
    /// `U * A = R`, runs the reduced-basis membership below, and maps the
    /// reduced quotients back through `U` to the original row order. Use
    /// [`PolynomialMatrix::membership_reduced_weak_popov`] when the caller
    /// already holds a reduction.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] when `target` has the
    /// wrong length, plus shift, polynomial, and reduction errors.
    pub fn membership_weak_popov(
        &self,
        target: &[Polynomial<F>],
        shifts: &[usize],
    ) -> Result<Option<MembershipWitness<F>>, MatrixError> {
        let (rows, columns) = self.shape();
        if target.len() != columns {
            return Err(MatrixError::DimensionMismatch {
                context: "membership target length",
                expected: columns,
                found: target.len(),
            });
        }
        let mut reduced = self.clone();
        let transform = reduced.reduce_weak_popov_tracked(shifts)?;
        let Some(reduced_witness) = reduced.membership_reduced_weak_popov(target, shifts)? else {
            return Ok(None);
        };
        let quotients = accumulate_quotients(&transform, &reduced_witness.quotients, rows)?;
        Ok(Some(MembershipWitness { quotients }))
    }

    /// Reduces `target` against the nonzero rows of an already reduced
    /// basis, returning polynomial quotients with
    /// `sum_i quotients[i] * self[i] == target`, or `Ok(None)` when the
    /// remainder cannot be reduced and the target lies outside the
    /// generated row module.
    ///
    /// The input must be in shifted weak Popov form under `shifts`; the
    /// routine checks the shift count and the form before reading leading
    /// terms. Each step cancels the target leading term against the pivot
    /// in the same column when the pivot degree permits a polynomial
    /// multiple, and strictly decreases the target leading monomial.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold one
    /// entry per column, [`MatrixError::NotWeakPopov`] when `self` is not
    /// in shifted weak Popov form under `shifts`,
    /// [`MatrixError::DimensionMismatch`] when `target` has the wrong
    /// length, and [`MatrixError::Polynomial`] for polynomial failures.
    pub fn membership_reduced_weak_popov(
        &self,
        target: &[Polynomial<F>],
        shifts: &[usize],
    ) -> Result<Option<MembershipWitness<F>>, MatrixError> {
        let (rows, columns) = self.shape();
        if shifts.len() != columns {
            return Err(MatrixError::ShiftCount {
                columns,
                shifts: shifts.len(),
            });
        }
        if !self.is_weak_popov(shifts) {
            return Err(MatrixError::NotWeakPopov);
        }
        if target.len() != columns {
            return Err(MatrixError::DimensionMismatch {
                context: "membership target length",
                expected: columns,
                found: target.len(),
            });
        }
        let pivots = self.row_pivots(shifts);
        let mut remainder: Vec<Polynomial<F>> = target.to_vec();
        let mut quotients: Vec<Polynomial<F>> = alloc::vec![Polynomial::zero(); rows];
        while let Some((column, degree, coefficient)) = leading_at(&remainder, shifts) {
            // A leading term that no pivot can cancel leaves the remainder
            // unreduced, which proves non-membership.
            let Some((pivot, pivot_degree, pivot_coefficient)) = pivots.iter().find_map(|pivot| {
                (pivot.column == column && pivot.degree <= degree).then_some((
                    pivot.row,
                    pivot.degree,
                    pivot.coefficient,
                ))
            }) else {
                break;
            };
            let ratio = coefficient.mul(pivot_coefficient.inv());
            let shift = degree - pivot_degree;
            let pivot_row = self.row_polynomial(pivot);
            // The quotient accumulates +ratio * x^shift while the remainder
            // subtracts it; the reducer's cancelling scalar is its negation.
            let scale = ratio.neg();
            let unit = Polynomial::from_coefficients(&[Elem::<F>::ONE])
                .map_err(MatrixError::Polynomial)?;
            let mut term = Polynomial::zero();
            term.add_scaled_shifted_assign(ratio, &unit, shift)?;
            quotients[pivot].add_assign(&term)?;
            for (column, entry) in remainder.iter_mut().enumerate() {
                entry.add_scaled_shifted_assign(scale, &pivot_row[column], shift)?;
            }
        }
        if remainder.iter().any(|entry| !entry.is_zero()) {
            return Ok(None);
        }
        Ok(Some(MembershipWitness { quotients }))
    }

    /// Solves `self * solution == target` over Fq\[x\].
    ///
    /// Returns a particular polynomial solution plus the complete
    /// right-kernel basis, or `Ok(None)` when no polynomial solution
    /// exists. The equation `x z == 1` has no polynomial solution and
    /// reports `Ok(None)`; `x z == x` solves with `1`. The `shifts`
    /// argument drives only the returned kernel; the solve itself reduces
    /// the transpose under zero shifts.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] when `target` has the
    /// wrong length, plus the shift, polynomial, and reduction errors of
    /// [`PolynomialMatrix::membership_reduced_weak_popov`] and
    /// [`PolynomialMatrix::right_kernel_weak_popov`].
    ///
    /// # Panics
    ///
    /// Panics when the transpose reduction reports a different row count
    /// than the input column count; the tracked reducer preserves row
    /// counts, so this never fires on a successful reduction.
    pub fn solve_weak_popov(
        &self,
        target: &[Polynomial<F>],
        shifts: &[usize],
    ) -> Result<Option<ExactSolution<F>>, MatrixError> {
        let (rows, _) = self.shape();
        if target.len() != rows {
            return Err(MatrixError::DimensionMismatch {
                context: "solve target length",
                expected: rows,
                found: target.len(),
            });
        }
        // Column solve `A z = b` is row membership in the transpose: with
        // `R = U * A^T` reduced and `sum_i q[i] * R[i] == b`, the original
        // coordinates satisfy `(q * U) * A^T == b`, so
        // `z[j] = sum_i q[i] * U[i,j]`. The transpose has `n` rows and `m`
        // columns, so it reduces under `m` zero shifts regardless of the
        // caller-supplied column shifts.
        let (rows, columns) = self.shape();
        let transposed = self.transposed()?;
        let mut reduced = transposed;
        let row_shifts = alloc::vec![0; rows];
        let transform = reduced.reduce_weak_popov_tracked(&row_shifts)?;
        let Some(witness) = reduced.membership_reduced_weak_popov(target, &row_shifts)? else {
            return Ok(None);
        };
        assert_eq!(witness.quotients.len(), columns);
        let particular = accumulate_quotients(&transform, &witness.quotients, columns)?;
        let kernel = self.right_kernel_weak_popov(shifts)?;
        Ok(Some(ExactSolution { particular, kernel }))
    }

    fn nonzero_row_count(&self) -> usize {
        (0..self.shape().0)
            .filter(|&row| !self.row_is_zero(row))
            .count()
    }

    fn row_is_zero(&self, row: usize) -> bool {
        let (_, columns) = self.shape();
        (0..columns).all(|column| self.entry(row, column).is_none_or(Polynomial::is_zero))
    }

    fn checked_shifted_row_degree(
        &self,
        row: usize,
        shifts: &[usize],
    ) -> Result<Option<usize>, MatrixError> {
        let (_, columns) = self.shape();
        let mut best: Option<usize> = None;
        for (column, &shift) in shifts.iter().enumerate().take(columns) {
            let Some(entry) = self.entry(row, column) else {
                continue;
            };
            let Some(degree) = entry.degree() else {
                continue;
            };
            let shifted = degree.checked_add(shift).ok_or(MatrixError::Reduction(
                crate::ReduceError::DegreeOverflow { degree, shift },
            ))?;
            if best.is_none_or(|current| shifted > current) {
                best = Some(shifted);
            }
        }
        Ok(best)
    }

    fn checked_leading_key(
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
                crate::ReduceError::DegreeOverflow { degree, shift },
            ))?;
            if best.is_none_or(|(best_column, current)| (shifted, column) > (current, best_column))
            {
                best = Some((column, shifted));
            }
        }
        Ok(best)
    }

    fn row_pivots(&self, shifts: &[usize]) -> Vec<RowPivot<F>> {
        let (rows, columns) = self.shape();
        let mut pivots = Vec::new();
        for row in 0..rows {
            let mut best: Option<(usize, usize, Elem<F>)> = None;
            for (column, &shift) in shifts.iter().enumerate().take(columns) {
                let Some(entry) = self.entry(row, column) else {
                    continue;
                };
                let Some(degree) = entry.degree() else {
                    continue;
                };
                let Some(shifted) = degree.checked_add(shift) else {
                    continue;
                };
                let coefficient = entry.coefficient(degree);
                if best.is_none_or(|(best_column, current, _)| {
                    (shifted, column) > (current, best_column)
                }) {
                    best = Some((column, shifted, coefficient));
                }
            }
            if let Some((column, _, coefficient)) = best {
                let degree = self
                    .entry(row, column)
                    .and_then(Polynomial::degree)
                    .unwrap_or(0);
                pivots.push(RowPivot {
                    row,
                    column,
                    degree,
                    coefficient,
                });
            }
        }
        pivots
    }

    fn row_polynomial(&self, row: usize) -> Vec<Polynomial<F>> {
        let (_, columns) = self.shape();
        let mut entries = Vec::with_capacity(columns);
        for column in 0..columns {
            entries.push(self.entry(row, column).cloned().unwrap_or_default());
        }
        entries
    }
}

struct RowPivot<F: FieldBuffer> {
    row: usize,
    column: usize,
    degree: usize,
    coefficient: Elem<F>,
}

/// Maps reduced-basis `quotients` through unimodular `transform` into the
/// original row coordinates without cloning matrix entries or allocating
/// intermediate products.
fn accumulate_quotients<F: FieldBuffer>(
    transform: &PolynomialMatrix<F>,
    quotients: &[Polynomial<F>],
    size: usize,
) -> Result<Vec<Polynomial<F>>, MatrixError> {
    let mut mapped = alloc::vec![Polynomial::zero(); size];
    let mut contribution = Polynomial::zero();
    for (index, quotient) in quotients.iter().enumerate() {
        if quotient.is_zero() {
            continue;
        }
        let Some(row) = transform.row(index) else {
            continue;
        };
        for (entry, slot) in row.iter().zip(mapped.iter_mut()).take(size) {
            if entry.is_zero() {
                continue;
            }
            entry.multiply_into(quotient, &mut contribution)?;
            slot.add_assign(&contribution)?;
        }
    }
    Ok(mapped)
}

fn leading_at<F: FieldBuffer>(
    row: &[Polynomial<F>],
    shifts: &[usize],
) -> Option<(usize, usize, Elem<F>)> {
    let mut best: Option<(usize, usize, Elem<F>)> = None;
    for (column, entry) in row.iter().enumerate() {
        let Some(&shift) = shifts.get(column) else {
            continue;
        };
        let Some(degree) = entry.degree() else {
            continue;
        };
        let Some(shifted) = degree.checked_add(shift) else {
            continue;
        };
        let coefficient = entry.coefficient(degree);
        if best.is_none_or(|(best_column, current, _)| (shifted, column) > (current, best_column)) {
            best = Some((column, shifted, coefficient));
        }
    }
    best.map(|(column, shifted, coefficient)| {
        let shift = shifts.get(column).copied().unwrap_or(0);
        (column, shifted - shift, coefficient)
    })
}
