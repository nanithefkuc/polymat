//! Confluent interpolation bases and Padé-family module relations.
//!
//! A confluent constraint set holds triples `(point, column, multiplicity)`
//! requiring `(p * F)[column]` to vanish modulo `(x - point)^multiplicity`. The
//! solution module is a congruence module whose column moduli are products
//! of the local factors for that column; the scalar recurrence below
//! imposes one Hasse coefficient at a time in a deterministic
//! point/column/multiplicity order.
//!
//! Duplicate constraints for the same point and column merge by maximum
//! multiplicity; distinct columns stay independent even at equal points.
//! An order of zero imposes no condition. All discrepancies use Hasse
//! (Taylor) coefficients from `poly-ring`, never ordinary derivatives
//! divided by factorials, so multiplicities at and above the
//! characteristic are sound.
//!
//! Padé constructors select polynomial relations from approximant modules
//! with explicit signs, coordinate orientation, and degree constraints.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::basis::approximant::RecurrenceScratch;
use crate::matrix::{MatrixError, PolynomialMatrix};

/// One confluent interpolation constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterpolationConstraint<F: FieldBuffer> {
    /// Evaluation point.
    pub point: Elem<F>,
    /// Input column the constraint applies to.
    pub column: usize,
    /// Multiplicity: the first `multiplicity` Hasse coefficients vanish.
    pub multiplicity: usize,
}

impl<F: FieldBuffer> InterpolationConstraint<F> {
    /// Builds a constraint of `multiplicity` at `point` on `column`.
    #[must_use]
    pub const fn new(point: Elem<F>, column: usize, multiplicity: usize) -> Self {
        Self {
            point,
            column,
            multiplicity,
        }
    }
}

/// A confluent interpolation basis with its independent-constraint count.
#[derive(Debug, Clone)]
pub struct InterpolationBasis<F: FieldBuffer> {
    /// Canonical m-by-m module basis.
    pub basis: PolynomialMatrix<F>,
    /// Number of independent scalar constraints imposed.
    pub independent_constraints: usize,
}

/// A Padé-type relation `numerator - target * denominator = 0` modulo the
/// given order, with explicit orientation.
#[derive(Debug, Clone)]
pub struct PadeRelation<F: FieldBuffer> {
    /// Numerator polynomial.
    pub numerator: Polynomial<F>,
    /// Denominator polynomial.
    pub denominator: Polynomial<F>,
}

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Returns the confluent interpolation basis for `F = self` under
    /// `constraints`, reduced to canonical shifted row Popov form.
    ///
    /// Constraints merge deterministically: same point and column keep the
    /// maximum multiplicity; ordering is by column, then multiplicity,
    /// with distinct points keeping first-appearance order. `shifts` holds one entry per solution coordinate (`m`
    /// entries). Every point/column pair must name an existing column; a
    /// zero multiplicity imposes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] for a constraint column
    /// outside the input, [`MatrixError::ShiftCount`] for a shift-count
    /// mismatch, plus polynomial and reduction errors.
    pub fn interpolation_basis(
        &self,
        constraints: &[InterpolationConstraint<F>],
        shifts: &[usize],
    ) -> Result<InterpolationBasis<F>, MatrixError> {
        let (rows, columns) = self.shape();
        if shifts.len() != rows {
            return Err(MatrixError::ShiftCount {
                columns: rows,
                shifts: shifts.len(),
            });
        }
        for constraint in constraints {
            if constraint.column >= columns {
                return Err(MatrixError::DimensionMismatch {
                    context: "interpolation constraint column",
                    expected: columns,
                    found: constraint.column,
                });
            }
        }
        let merged = Self::merge_constraints(constraints, columns);
        let mut basis = PolynomialMatrix::identity(rows)?;
        let mut scratch = RecurrenceScratch::with_rows(rows);
        let mut independent = 0usize;
        for (column, point, order) in merged {
            for hasse in 0..order {
                if Self::impose_hasse_constraint(
                    self,
                    &mut basis,
                    column,
                    point,
                    hasse,
                    shifts,
                    &mut scratch,
                )? {
                    independent += 1;
                }
            }
        }
        basis.reduce_popov(shifts)?;
        Ok(InterpolationBasis {
            basis,
            independent_constraints: independent,
        })
    }

    /// Returns the local moduli per column for a constraint set: the
    /// product of `(x - point)^multiplicity` over merged constraints.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] for a constraint column
    /// outside the input, plus polynomial errors.
    pub fn interpolation_moduli(
        &self,
        constraints: &[InterpolationConstraint<F>],
    ) -> Result<Vec<Polynomial<F>>, MatrixError> {
        let (_, columns) = self.shape();
        for constraint in constraints {
            if constraint.column >= columns {
                return Err(MatrixError::DimensionMismatch {
                    context: "interpolation constraint column",
                    expected: columns,
                    found: constraint.column,
                });
            }
        }
        let merged = Self::merge_constraints(constraints, columns);
        let mut moduli = Vec::with_capacity(columns);
        for _ in 0..columns {
            moduli.push(Polynomial::one().map_err(MatrixError::Polynomial)?);
        }
        for (column, point, order) in merged {
            if order == 0 {
                continue;
            }
            let mut factor = Polynomial::one().map_err(MatrixError::Polynomial)?;
            for _ in 0..order {
                factor = factor.multiply_x_plus(point.neg())?;
            }
            let product = moduli[column].multiply(&factor)?;
            moduli[column] = product;
        }
        Ok(moduli)
    }

    /// Merges constraints by maximum multiplicity per point and column in
    /// deterministic order: by column, then multiplicity. Distinct points
    /// in the same column keep first-appearance order through the stable
    /// sort.
    fn merge_constraints(
        constraints: &[InterpolationConstraint<F>],
        columns: usize,
    ) -> Vec<(usize, Elem<F>, usize)> {
        let mut merged: Vec<(usize, Elem<F>, usize)> = Vec::new();
        for constraint in constraints {
            if constraint.column >= columns || constraint.multiplicity == 0 {
                continue;
            }
            match merged.iter_mut().find(|(column, point, _)| {
                *column == constraint.column && *point == constraint.point
            }) {
                Some(slot) => {
                    slot.2 = slot.2.max(constraint.multiplicity);
                }
                None => merged.push((constraint.column, constraint.point, constraint.multiplicity)),
            }
        }
        merged.sort_by(|left, right| left.0.cmp(&right.0).then(left.2.cmp(&right.2)));
        merged
    }

    /// Imposes one Hasse constraint `H_hasse((B * F)[column], point) = 0`.
    ///
    /// Returns whether the constraint was independent.
    fn impose_hasse_constraint(
        input: &PolynomialMatrix<F>,
        basis: &mut PolynomialMatrix<F>,
        column: usize,
        point: Elem<F>,
        hasse: usize,
        shifts: &[usize],
        scratch: &mut RecurrenceScratch<F>,
    ) -> Result<bool, MatrixError> {
        let (rows, _) = basis.shape();
        scratch.discrepancies.clear();
        for row in 0..rows {
            let delta = Self::hasse_residual(input, basis, row, column, point, hasse, scratch)?;
            scratch.discrepancies.push(delta);
        }
        if scratch.discrepancies.iter().all(|delta| delta.is_zero()) {
            return Ok(false);
        }
        let mut pivot: Option<usize> = None;
        let mut pivot_key: Option<(usize, usize)> = None;
        for (row, discrepancy) in scratch.discrepancies.iter().enumerate().take(rows) {
            if discrepancy.is_zero() {
                continue;
            }
            let key = Self::pivot_key(basis, row, shifts)?;
            if pivot_key.is_none_or(|current| key < current) {
                pivot_key = Some(key);
                pivot = Some(row);
            }
        }
        // A nonzero discrepancy exists above and the selection loop only
        // skips zero-discrepancy rows, so a pivot is always selected.
        let pivot = pivot.expect("a nonzero discrepancy names a pivot row");
        let pivot_inv = scratch.discrepancies[pivot].inv();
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
        // Multiply the pivot by (x - point) last: the factor raises the
        // Hasse valuation at `point` by exactly one while lower Hasse
        // coefficients stay zero by the ordering of imposed constraints.
        let pivot_row = basis.row_mut(pivot).expect("pivot row index is in bounds");
        for entry in pivot_row {
            if entry.is_zero() {
                continue;
            }
            scratch.shift.assign_from(entry);
            entry.set_zero();
            entry.add_scaled_shifted_assign(Elem::<F>::ONE, &scratch.shift, 1)?;
            entry.add_scaled_assign(point.neg(), &scratch.shift)?;
        }
        Ok(true)
    }

    /// Returns the `hasse`-th Hasse coefficient of row `row` of
    /// `basis * input` at `point`, restricted to one column.
    fn hasse_residual(
        input: &PolynomialMatrix<F>,
        basis: &PolynomialMatrix<F>,
        row: usize,
        column: usize,
        point: Elem<F>,
        hasse: usize,
        scratch: &mut RecurrenceScratch<F>,
    ) -> Result<Elem<F>, MatrixError> {
        let (input_rows, _) = input.shape();
        let (_, basis_columns) = basis.shape();
        let mut total = Elem::<F>::ZERO;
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
            left.multiply_into(right, &mut scratch.product)?;
            total = total.add(scratch.product.evaluate_hasse(point, hasse));
        }
        Ok(total)
    }

    /// Returns the shifted row-leading pair of a basis row for pivot
    /// selection: the shared approximant key.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::Reduction`] on shifted-degree overflow.
    fn pivot_key(
        basis: &PolynomialMatrix<F>,
        row: usize,
        shifts: &[usize],
    ) -> Result<(usize, usize), MatrixError> {
        PolynomialMatrix::shifted_row_key(basis, row, shifts)
    }

    /// Returns the scalar Padé relation for `series` of order `order`:
    /// `numerator - series * denominator = 0` modulo `x^order` with the
    /// denominator degree bounded by `denominator_degree`.
    ///
    /// The numerator degree is strictly below
    /// `order.saturating_sub(denominator_degree)`; a zero bound permits
    /// only the zero numerator. The denominator is nonzero.
    ///
    /// # Errors
    ///
    /// Returns geometry, allocation, or reduction errors as in
    /// [`Self::simultaneous_pade`].
    ///
    /// # Panics
    ///
    /// Panics if the singleton construction violates its invariant that a
    /// feasible relation always exists. A positive numerator bound gives
    /// more unknown coefficients than equations; a zero numerator bound
    /// permits `x^order` as the denominator.
    pub fn pade_relation(
        series: &Polynomial<F>,
        order: usize,
        denominator_degree: usize,
    ) -> Result<PadeRelation<F>, MatrixError> {
        // With a positive numerator bound, a nonzero solution cannot have
        // zero denominator: its numerator would be divisible by x^order
        // and below that degree. With a zero bound, x^order is feasible.
        let mut relations =
            Self::simultaneous_pade(core::slice::from_ref(series), order, denominator_degree)?
                .expect("one-series selection always finds a bounded nonzero-denominator relation");
        // The singleton construction returns one relation per series.
        let relation = relations
            .pop()
            .expect("singleton simultaneous construction holds one relation");
        Ok(relation)
    }

    /// Returns one Padé relation per series with a shared nonzero denominator.
    ///
    /// For each series `s`, the numerator `n` and shared denominator `d`
    /// satisfy `n - s * d = 0` modulo `x^order`. The denominator has
    /// degree at most `denominator_degree`. Numerator degrees are strictly
    /// below `order.saturating_sub(denominator_degree)`; a zero bound
    /// permits only zero numerators.
    ///
    /// Returns `Ok(None)` exactly when no bounded relation exists. With a
    /// positive numerator bound, selection minimizes the shifted row degree
    /// with coordinate weights balancing the two degree bounds. With a zero
    /// bound, the denominator is the least power of `x` annihilating all
    /// series modulo `x^order`.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::EmptyInput`] for an empty series list, or a
    /// geometry, allocation, or reduction error if construction fails.
    pub fn simultaneous_pade(
        series: &[Polynomial<F>],
        order: usize,
        denominator_degree: usize,
    ) -> Result<Option<Vec<PadeRelation<F>>>, MatrixError> {
        if series.is_empty() {
            return Err(MatrixError::EmptyInput {
                context: "simultaneous-pade empty series",
            });
        }
        let count = series.len();
        if denominator_degree >= order {
            let valuation = series.iter().fold(order, |valuation, polynomial| {
                polynomial
                    .coefficients()
                    .take(valuation)
                    .position(|coefficient| !coefficient.is_zero())
                    .unwrap_or(valuation)
            });
            let degree = order - valuation;
            let (entries, bytes) = degree
                .checked_add(1)
                .and_then(|count| count.checked_mul(F::BYTES).map(|bytes| (count, bytes)))
                .ok_or(MatrixError::GeometryOverflow {
                    context: "simultaneous Padé denominator",
                })?;
            if isize::try_from(bytes).is_err() {
                return Err(MatrixError::AllocationFailed { entries });
            }
            let denominator = Polynomial::one()?.shifted(degree)?;
            return Ok(Some(Self::pade_relations(
                (0..count).map(|_| Polynomial::zero()),
                denominator,
            )));
        }

        let numerator_degree = order - denominator_degree - 1;
        let limit = numerator_degree.max(denominator_degree);
        let width = count + 1;
        let mut input = PolynomialMatrix::zeros(width, count)?;
        let one = Polynomial::one()?;
        for (column, target) in series.iter().enumerate() {
            input.set_entry(column, column, one.clone())?;
            input.set_entry(count, column, target.negated())?;
        }
        let orders = alloc::vec![order; count];
        let mut shifts = alloc::vec![limit - numerator_degree; count];
        shifts.push(limit - denominator_degree);
        let result = input.approximant_basis(&orders, &shifts)?;
        let Some(selected) = Self::select_pade_minimum(&result.basis, &shifts, limit)? else {
            return Ok(None);
        };
        let relations = Self::into_pade_row(result.basis, selected);
        Ok(Some(relations))
    }

    fn select_pade_minimum(
        basis: &Self,
        shifts: &[usize],
        limit: usize,
    ) -> Result<Option<usize>, MatrixError> {
        let (rows, columns) = basis.shape();
        let mut best: Option<(usize, usize)> = None;
        for row in 0..rows {
            let denominator = basis
                .entry(row, columns - 1)
                .expect("basis row is in range");
            if denominator.is_zero() {
                continue;
            }
            // Predictable degree bounds each basis summand of a feasible
            // relation by `limit`. At least one contributing row must
            // have a nonzero denominator, and that row is itself feasible.
            let (degree, _) = Self::shifted_row_key(basis, row, shifts)?;
            if degree <= limit && best.is_none_or(|(_, current)| degree < current) {
                best = Some((row, degree));
            }
        }
        Ok(best.map(|(row, _)| row))
    }

    fn into_pade_row(basis: Self, selected: usize) -> Vec<PadeRelation<F>> {
        let ((_, width), entries) = basis.into_entries();
        let mut row = entries.into_iter().skip(selected * width).take(width);
        let denominator = row.next_back().expect("the selected row has a denominator");
        Self::pade_relations(row, denominator)
    }

    fn pade_relations(
        mut numerators: impl DoubleEndedIterator<Item = Polynomial<F>> + ExactSizeIterator,
        denominator: Polynomial<F>,
    ) -> Vec<PadeRelation<F>> {
        let mut relations = Vec::with_capacity(numerators.len());
        let last = numerators
            .next_back()
            .expect("nonempty series have at least one numerator");
        relations.extend(numerators.map(|numerator| PadeRelation {
            numerator,
            denominator: denominator.clone(),
        }));
        relations.push(PadeRelation {
            numerator: last,
            denominator,
        });
        relations
    }

    /// Returns the Hermite-Padé relation for `series` with per-row degree
    /// bounds `bounds`: `sum_i series[i] * relation[i] = 0` modulo
    /// `x^order` with `degree(relation[i]) < bounds[i]`, or `Ok(None)`
    /// when no basis row satisfies the bounds.
    ///
    /// Built as the approximant basis of the row `F = [series]` under
    /// shifts `max_bound - bounds[i]`, returning the minimum-degree basis
    /// row that satisfies every bound; the shifts guarantee a compliant
    /// row exists whenever any solution does.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::EmptyInput`] for an empty series,
    /// [`MatrixError::DimensionMismatch`] when the bound count disagrees
    /// with the series count, plus polynomial and reduction errors.
    pub fn hermite_pade(
        series: &[Polynomial<F>],
        order: usize,
        bounds: &[usize],
    ) -> Result<Option<Vec<Polynomial<F>>>, MatrixError> {
        if series.is_empty() {
            return Err(MatrixError::EmptyInput {
                context: "hermite-pade series",
            });
        }
        if bounds.len() != series.len() {
            return Err(MatrixError::DimensionMismatch {
                context: "hermite-pade series bounds",
                expected: series.len(),
                found: bounds.len(),
            });
        }
        // `bounds` matches the checked nonempty `series`, so the fold is
        // the maximum.
        let maximum = bounds.iter().copied().fold(0usize, usize::max);
        let shifts: Vec<usize> = bounds.iter().map(|bound| maximum - bound).collect();
        let input = PolynomialMatrix::from_entries(1, series.len(), series.to_vec())?;
        let transposed = input.transposed()?;
        let result = transposed.approximant_basis(&alloc::vec![order], &shifts)?;
        // Return the minimum-max-degree row across the basis rows that
        // satisfy every per-coordinate bound; normal data carries one.
        let mut best: Option<Vec<Polynomial<F>>> = None;
        let mut best_degree: Option<usize> = None;
        for candidate in 0..series.len() {
            let row_vec: Vec<Polynomial<F>> = (0..series.len())
                .map(|column| {
                    result
                        .basis
                        .entry(candidate, column)
                        .cloned()
                        .unwrap_or_default()
                })
                .collect();
            let mut compliant = true;
            for (entry, &bound) in row_vec.iter().zip(bounds) {
                if entry.degree().is_some_and(|degree| degree >= bound) {
                    compliant = false;
                    break;
                }
            }
            if !compliant {
                continue;
            }
            let degree = row_vec.iter().filter_map(Polynomial::degree).max();
            if best_degree.is_none_or(|current| degree < Some(current)) {
                best_degree = degree;
                best = Some(row_vec);
            }
        }
        Ok(best)
    }
}
