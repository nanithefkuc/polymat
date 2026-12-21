//! Confluent interpolation bases and Padé-family module relations.
//!
//! A confluent constraint set holds triples `(point, column, multiplicity)`
//! requiring `(p * F)[column]` to vanish modulo `(x - point)^multiplicity`. The
//! solution module is a congruence module whose column moduli are products
//! of the local factors for that column; [`PolynomialMatrix::interpolation_basis`]
//! imposes each merged `(column, point, multiplicity)` block through a
//! batched Hasse-jet window updated with `fgf::ops::mul_add_matrix_at` and
//! right shifts instead of recomputing full row products per derivative order.
//!
//! Duplicate constraints for the same point and column merge by maximum
//! multiplicity; distinct columns stay independent even at equal points.
//! An order of zero imposes no condition. All discrepancies use Hasse
//! (Taylor) coefficients in every characteristic without dividing by
//! factorials, so multiplicities at and above the characteristic are sound.
//!
//! Padé constructors select polynomial relations from approximant modules
//! with explicit signs, coordinate orientation, and degree constraints.

use alloc::vec::Vec;

use fgf::ops::mul_add_matrix_at;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::jet::JetPlan;
use poly_ring::poly::Polynomial;

use crate::basis::approximant::RecurrenceScratch;
use crate::matrix::{MatrixError, PolynomialMatrix};

/// Minimum polynomial length before dispatching batched jet evaluation through
/// `poly_ring::jet::JetPlan` instead of the allocation-free Horner-jet loop.
const JET_PLAN_MIN_COEFFS: usize = 16;

/// Minimum multiplicity before dispatching batched jet evaluation through
/// `poly_ring::jet::JetPlan`.
const JET_PLAN_MIN_ORDER: usize = 4;

/// Reusable workspace for batched Hasse-jet block updates.
struct JetWindowScratch<F: FieldBuffer> {
    recurrence: RecurrenceScratch<F>,
    /// Row-major jet window: `rows` rows of `order` packed elements each.
    jets: Vec<u8>,
    /// Remaining tail of the pivot jet at the current order step.
    pivot_tail: Vec<u8>,
    /// Byte offsets of target rows inside `jets`.
    target_offsets: Vec<usize>,
    /// Cancellation ratios aligned with `target_offsets`.
    ratios: Vec<Elem<F>>,
    /// Accumulated column products `(basis * input)[row, column]` per row.
    acc_rows: Vec<Polynomial<F>>,
    /// Reusable scalar jet buffer for the Horner-jet path.
    horner_jet: Vec<Elem<F>>,
    /// Reusable coefficient-major staging buffer for `JetPlan`.
    coeff_major: Vec<u8>,
    /// Reusable coefficient-major output buffer for `JetPlan`.
    jet_major: Vec<u8>,
}

impl<F: FieldBuffer> JetWindowScratch<F> {
    fn with_rows(rows: usize) -> Self {
        let mut acc_rows = Vec::with_capacity(rows);
        acc_rows.resize_with(rows, Polynomial::zero);
        Self {
            recurrence: RecurrenceScratch::with_rows(rows),
            jets: Vec::new(),
            pivot_tail: Vec::new(),
            target_offsets: Vec::with_capacity(rows),
            ratios: Vec::with_capacity(rows),
            acc_rows,
            horner_jet: Vec::new(),
            coeff_major: Vec::new(),
            jet_major: Vec::new(),
        }
    }
}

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
        let mut scratch = JetWindowScratch::with_rows(rows);
        let mut independent = 0usize;
        for (column, point, order) in merged {
            if rows == 0 || order == 0 {
                continue;
            }
            // A zero column vanishes to every order at every point.
            if (0..rows).all(|inner| self.entry(inner, column).is_none_or(Polynomial::is_zero)) {
                continue;
            }
            let row_bytes = order
                .checked_mul(F::BYTES)
                .ok_or(MatrixError::GeometryOverflow {
                    context: "interpolation jet row bytes",
                })?;
            let window_bytes =
                rows.checked_mul(row_bytes)
                    .ok_or(MatrixError::GeometryOverflow {
                        context: "interpolation jet window bytes",
                    })?;
            scratch.jets.clear();
            scratch.jets.try_reserve_exact(window_bytes).map_err(|_| {
                MatrixError::AllocationFailed {
                    entries: window_bytes,
                }
            })?;
            scratch.jets.resize(window_bytes, 0);
            fill_jet_window(self, &basis, column, point, order, &mut scratch)?;
            for k in 0..order {
                if cancel_jet_constraint(&mut basis, point, row_bytes, k, shifts, &mut scratch)? {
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

/// Fills `scratch.jets` with the Hasse jets `H_h((basis * input)[row, column], point)`
/// for `0 <= row < rows` and `0 <= h < order`.
fn fill_jet_window<F: FieldBuffer>(
    input: &PolynomialMatrix<F>,
    basis: &PolynomialMatrix<F>,
    column: usize,
    point: Elem<F>,
    order: usize,
    scratch: &mut JetWindowScratch<F>,
) -> Result<(), MatrixError> {
    let rows = basis.shape().0;
    let inner_len = input.shape().0.min(basis.shape().1);
    let bytes = F::BYTES;
    let row_bytes = order * bytes;
    let is_zero_point = point.is_zero();

    let mut max_coeffs = 0usize;
    for row in 0..rows {
        let acc = &mut scratch.acc_rows[row];
        acc.set_zero();
        for inner in 0..inner_len {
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
            if is_zero_point {
                left.multiply_truncated_into(right, order, &mut scratch.recurrence.product)?;
            } else {
                left.multiply_into(right, &mut scratch.recurrence.product)?;
            }
            acc.add_assign(&scratch.recurrence.product)?;
        }
        if is_zero_point {
            let packed = acc.as_packed();
            let copy_len = packed.len().min(row_bytes);
            let start = row * row_bytes;
            scratch.jets[start..start + copy_len].copy_from_slice(&packed[..copy_len]);
        } else {
            max_coeffs = max_coeffs.max(acc.coefficient_count());
        }
    }
    if is_zero_point || max_coeffs == 0 {
        return Ok(());
    }
    if max_coeffs > JET_PLAN_MIN_COEFFS && order > JET_PLAN_MIN_ORDER {
        fill_jets_batched_plan(rows, point, order, max_coeffs, scratch)?;
        return Ok(());
    }
    // Direct division-free Horner jet per row, reusing `scratch.horner_jet`.
    let is_one = point == Elem::<F>::ONE;
    scratch.horner_jet.clear();
    scratch.horner_jet.resize(order, Elem::<F>::ZERO);
    for row in 0..rows {
        let acc = &scratch.acc_rows[row];
        let count = acc.coefficient_count();
        if count == 0 {
            continue;
        }
        scratch.horner_jet.fill(Elem::<F>::ZERO);
        for coeff_idx in (0..count).rev() {
            let coeff = acc.coefficient(coeff_idx);
            if is_one {
                for h in (1..order).rev() {
                    scratch.horner_jet[h] = scratch.horner_jet[h].add(scratch.horner_jet[h - 1]);
                }
                scratch.horner_jet[0] = scratch.horner_jet[0].add(coeff);
            } else {
                for h in (1..order).rev() {
                    scratch.horner_jet[h] = point
                        .mul(scratch.horner_jet[h])
                        .add(scratch.horner_jet[h - 1]);
                }
                scratch.horner_jet[0] = point.mul(scratch.horner_jet[0]).add(coeff);
            }
        }
        let row_start = row * row_bytes;
        for (h, &value) in scratch.horner_jet.iter().enumerate() {
            let offset = row_start + h * bytes;
            F::encode(&mut scratch.jets[offset..offset + bytes], value);
        }
    }
    Ok(())
}

/// Evaluates all `rows` jets simultaneously through `poly_ring::jet::JetPlan`.
fn fill_jets_batched_plan<F: FieldBuffer>(
    rows: usize,
    point: Elem<F>,
    order: usize,
    max_coeffs: usize,
    scratch: &mut JetWindowScratch<F>,
) -> Result<(), MatrixError> {
    let bytes = F::BYTES;
    let row_bytes = order * bytes;
    let coeff_bytes = max_coeffs
        .checked_mul(rows)
        .and_then(|lanes| lanes.checked_mul(bytes))
        .ok_or(MatrixError::GeometryOverflow {
            context: "interpolation jet input bytes",
        })?;
    let out_bytes = order
        .checked_mul(rows)
        .and_then(|lanes| lanes.checked_mul(bytes))
        .ok_or(MatrixError::GeometryOverflow {
            context: "interpolation jet output bytes",
        })?;
    scratch.coeff_major.clear();
    if scratch.coeff_major.capacity() < coeff_bytes {
        scratch
            .coeff_major
            .try_reserve_exact(coeff_bytes)
            .map_err(|_| MatrixError::AllocationFailed {
                entries: coeff_bytes,
            })?;
    }
    scratch.coeff_major.resize(coeff_bytes, 0);
    scratch.jet_major.clear();
    if scratch.jet_major.capacity() < out_bytes {
        scratch
            .jet_major
            .try_reserve_exact(out_bytes)
            .map_err(|_| MatrixError::AllocationFailed { entries: out_bytes })?;
    }
    scratch.jet_major.resize(out_bytes, 0);

    for (row, acc) in scratch.acc_rows.iter().enumerate() {
        let packed = acc.as_packed();
        let count = acc.coefficient_count();
        for degree in 0..count {
            let dst = (degree * rows + row) * bytes;
            let src = degree * bytes;
            scratch.coeff_major[dst..dst + bytes].copy_from_slice(&packed[src..src + bytes]);
        }
    }
    let plan = JetPlan::<F>::new(point, order, max_coeffs)?;
    let mut jet_scratch = plan.scratch(rows)?;
    plan.evaluate_batch_into(
        &scratch.coeff_major,
        max_coeffs,
        rows,
        &mut jet_scratch,
        &mut scratch.jet_major,
    );
    for h in 0..order {
        for row in 0..rows {
            let src = (h * rows + row) * bytes;
            let dst = row * row_bytes + h * bytes;
            scratch.jets[dst..dst + bytes].copy_from_slice(&scratch.jet_major[src..src + bytes]);
        }
    }
    Ok(())
}

/// Imposes one Hasse coefficient constraint on the active jet window.
///
/// Row additions are linear over Fq, so target jets update via one
/// `mul_add_matrix_at` call. Multiplying the pivot basis row by `(x - point)`
/// multiplies its jet at `point` by `T = (x - point)` modulo `T^order`, which
/// shifts its active suffix right by one lane and zeroes lane `k`.
fn cancel_jet_constraint<F: FieldBuffer>(
    basis: &mut PolynomialMatrix<F>,
    point: Elem<F>,
    row_bytes: usize,
    k: usize,
    shifts: &[usize],
    scratch: &mut JetWindowScratch<F>,
) -> Result<bool, MatrixError> {
    let rows = basis.shape().0;
    let bytes = F::BYTES;
    let recurrence = &mut scratch.recurrence;
    recurrence.discrepancies.clear();
    let mut any_nonzero = false;
    for row in 0..rows {
        let start = row * row_bytes + k * bytes;
        let delta = F::decode(&scratch.jets[start..start + bytes]);
        if !delta.is_zero() {
            any_nonzero = true;
        }
        recurrence.discrepancies.push(delta);
    }
    if !any_nonzero {
        return Ok(false);
    }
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
    let pivot = pivot.expect("a nonzero discrepancy names a pivot row");
    let pivot_inv = recurrence.discrepancies[pivot].inv();
    let tail_start = (k + 1) * bytes;
    let tail_len = row_bytes - tail_start;
    scratch.ratios.clear();
    scratch.target_offsets.clear();
    if tail_len > 0 {
        scratch.pivot_tail.clear();
        if scratch.pivot_tail.capacity() < tail_len {
            scratch
                .pivot_tail
                .try_reserve_exact(tail_len)
                .map_err(|_| MatrixError::AllocationFailed { entries: tail_len })?;
        }
        scratch.pivot_tail.resize(tail_len, 0);
        let base = pivot * row_bytes;
        scratch
            .pivot_tail
            .copy_from_slice(&scratch.jets[base + tail_start..base + row_bytes]);
    }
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
    if tail_len > 0 && !scratch.ratios.is_empty() {
        mul_add_matrix_at::<F>(
            &mut scratch.jets,
            tail_len,
            &scratch.target_offsets,
            &[(&scratch.ratios, &scratch.pivot_tail)],
        );
    }
    if tail_len > 0 {
        let base = pivot * row_bytes;
        scratch.jets.copy_within(
            base + k * bytes..base + row_bytes - bytes,
            base + tail_start,
        );
        scratch.jets[base + k * bytes..base + tail_start].fill(0);
    }
    let neg_point = point.neg();
    let is_zero_point = point.is_zero();
    let pivot_row = basis.row_mut(pivot).expect("pivot row index is in bounds");
    for entry in pivot_row {
        if entry.is_zero() {
            continue;
        }
        recurrence.shift.assign_from(entry);
        entry.set_zero();
        entry.add_scaled_shifted_assign(Elem::<F>::ONE, &recurrence.shift, 1)?;
        if !is_zero_point {
            entry.add_scaled_assign(neg_point, &recurrence.shift)?;
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;
    use fgf::binary::{Normal, Polynomial as BinaryPoly, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::{Goldilocks, Mersenne31};

    type Gf8B = FiniteField<2, 8, BinaryPoly<{ fgf::binary::AES }>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    /// Independent sequential one-derivative-at-a-time oracle mirroring the
    /// pre-batched recurrence for differential testing.
    fn interpolation_sequential_reference<F: FieldBuffer>(
        input: &PolynomialMatrix<F>,
        constraints: &[InterpolationConstraint<F>],
        shifts: &[usize],
    ) -> Result<InterpolationBasis<F>, MatrixError> {
        let (rows, columns) = input.shape();
        let merged = PolynomialMatrix::<F>::merge_constraints(constraints, columns);
        let mut basis = PolynomialMatrix::identity(rows)?;
        let mut scratch = RecurrenceScratch::with_rows(rows);
        let mut independent = 0usize;
        for (column, point, order) in merged {
            for hasse in 0..order {
                scratch.discrepancies.clear();
                for row in 0..rows {
                    let mut total = Elem::<F>::ZERO;
                    for inner in 0..rows {
                        let (Some(left), Some(right)) =
                            (basis.entry(row, inner), input.entry(inner, column))
                        else {
                            continue;
                        };
                        if left.is_zero() || right.is_zero() {
                            continue;
                        }
                        left.multiply_into(right, &mut scratch.product)?;
                        total = total.add(scratch.product.evaluate_hasse(point, hasse));
                    }
                    scratch.discrepancies.push(total);
                }
                if scratch.discrepancies.iter().all(|delta| delta.is_zero()) {
                    continue;
                }
                independent += 1;
                let mut pivot = 0usize;
                let mut pivot_key = (usize::MAX, usize::MAX);
                for (row, delta) in scratch.discrepancies.iter().enumerate() {
                    if delta.is_zero() {
                        continue;
                    }
                    let key = PolynomialMatrix::shifted_row_key(&basis, row, shifts)?;
                    if key < pivot_key {
                        pivot_key = key;
                        pivot = row;
                    }
                }
                let pivot_inv = scratch.discrepancies[pivot].inv();
                for (row, delta) in scratch.discrepancies.iter().enumerate() {
                    if row == pivot || delta.is_zero() {
                        continue;
                    }
                    let ratio = delta.mul(pivot_inv).neg();
                    let (target_row, pivot_row) = basis.row_pair_mut(row, pivot).unwrap();
                    for (target, pivot_entry) in target_row.iter_mut().zip(pivot_row) {
                        if !pivot_entry.is_zero() {
                            target.add_scaled_assign(ratio, pivot_entry)?;
                        }
                    }
                }
                let pivot_row = basis.row_mut(pivot).unwrap();
                for entry in pivot_row {
                    if entry.is_zero() {
                        continue;
                    }
                    scratch.shift.assign_from(entry);
                    entry.set_zero();
                    entry.add_scaled_shifted_assign(Elem::<F>::ONE, &scratch.shift, 1)?;
                    entry.add_scaled_assign(point.neg(), &scratch.shift)?;
                }
            }
        }
        basis.reduce_popov(shifts)?;
        Ok(InterpolationBasis {
            basis,
            independent_constraints: independent,
        })
    }

    fn next_elem<F: FieldBuffer>(seed: &mut u64) -> Elem<F> {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        F::decode(&seed.to_le_bytes()[..F::BYTES])
    }

    fn random_matrix<F: FieldBuffer>(
        rows: usize,
        cols: usize,
        max_len: usize,
        seed: &mut u64,
    ) -> PolynomialMatrix<F> {
        let mut entries = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            let len = next_elem::<Mersenne31>(seed).to_raw() as usize % (max_len + 1);
            let coeffs: Vec<Elem<F>> = (0..len).map(|_| next_elem::<F>(seed)).collect();
            entries.push(Polynomial::from_coefficients(&coeffs).unwrap());
        }
        PolynomialMatrix::from_entries(rows, cols, entries).unwrap()
    }

    fn check_matches_sequential<F: FieldBuffer + PartialEq>(
        input: &PolynomialMatrix<F>,
        constraints: &[InterpolationConstraint<F>],
        shifts: &[usize],
    ) {
        let expected = interpolation_sequential_reference(input, constraints, shifts).unwrap();
        let actual = input.interpolation_basis(constraints, shifts).unwrap();
        assert_eq!(actual.basis, expected.basis);
        assert_eq!(
            actual.independent_constraints,
            expected.independent_constraints
        );
        assert!(actual.basis.is_popov(shifts));
    }

    #[test]
    fn batched_hasse_jets_match_sequential_oracle_across_fields() {
        let mut seed = 0x5EED_CAFE_BABE_1024u64;
        // Small Horner-jet path (point == 0, point == 1, general points, merged duplicates).
        let m31 = random_matrix::<Mersenne31>(3, 3, 6, &mut seed);
        let c_m31 = [
            InterpolationConstraint::new(Elem::<Mersenne31>::ZERO, 0, 4),
            InterpolationConstraint::new(Elem::<Mersenne31>::ONE, 0, 3),
            InterpolationConstraint::new(Elem::<Mersenne31>::from_raw(5), 1, 4),
            InterpolationConstraint::new(Elem::<Mersenne31>::from_raw(5), 1, 6),
            InterpolationConstraint::new(Elem::<Mersenne31>::from_raw(17), 2, 2),
        ];
        check_matches_sequential(&m31, &c_m31, &[0, 2, 5]);

        let gf8 = random_matrix::<Gf8B>(4, 3, 7, &mut seed);
        let c_gf8 = [
            InterpolationConstraint::new(Elem::<Gf8B>::ZERO, 0, 5),
            InterpolationConstraint::new(Elem::<Gf8B>::ONE, 0, 4),
            InterpolationConstraint::new(Elem::<Gf8B>::from_raw(0x53), 1, 6),
            InterpolationConstraint::new(Elem::<Gf8B>::from_raw(0x1b), 2, 3),
        ];
        check_matches_sequential(&gf8, &c_gf8, &[3, 0, 2, 1]);

        let gf16 = random_matrix::<Gf16>(3, 2, 8, &mut seed);
        let c_gf16 = [
            InterpolationConstraint::new(Elem::<Gf16>::ONE, 0, 5),
            InterpolationConstraint::new(Elem::<Gf16>::from_raw(0x1234), 1, 4),
        ];
        check_matches_sequential(&gf16, &c_gf16, &[0, 4, 1]);

        // High-degree and high-multiplicity path exercises `JetPlan::evaluate_batch_into`.
        let big_m31 = random_matrix::<Mersenne31>(3, 2, 22, &mut seed);
        let big_c_m31 = [
            InterpolationConstraint::new(Elem::<Mersenne31>::from_raw(7), 0, 8),
            InterpolationConstraint::new(Elem::<Mersenne31>::from_raw(11), 1, 6),
        ];
        check_matches_sequential(&big_m31, &big_c_m31, &[1, 0, 3]);

        let big_gf8 = random_matrix::<Gf8B>(3, 2, 24, &mut seed);
        let big_c_gf8 = [
            InterpolationConstraint::new(Elem::<Gf8B>::from_raw(0x07), 0, 7),
            InterpolationConstraint::new(Elem::<Gf8B>::ONE, 1, 6),
        ];
        check_matches_sequential(&big_gf8, &big_c_gf8, &[0, 2, 4]);

        let big_gl = random_matrix::<Goldilocks>(2, 2, 20, &mut seed);
        let big_c_gl = [
            InterpolationConstraint::new(Elem::<Goldilocks>::from_raw(9), 0, 6),
            InterpolationConstraint::new(Elem::<Goldilocks>::ZERO, 1, 5),
        ];
        check_matches_sequential(&big_gl, &big_c_gl, &[2, 0]);
    }

    #[test]
    fn batched_hasse_jets_handle_zero_column_normal_basis_and_empty_rows() {
        type N = FiniteField<2, 2, Normal<7, 2>>;
        let one = Polynomial::<N>::one().unwrap();
        let input = PolynomialMatrix::from_entries(
            2,
            2,
            alloc::vec![one.clone(), Polynomial::zero(), one, Polynomial::zero()],
        )
        .unwrap();
        let constraints = [
            InterpolationConstraint::new(Elem::<N>::ONE, 0, 4),
            InterpolationConstraint::new(Elem::<N>::ONE, 1, 5),
        ];
        check_matches_sequential(&input, &constraints, &[0, 1]);

        let rowless = PolynomialMatrix::<Mersenne31>::zeros(0, 2).unwrap();
        let res = rowless
            .interpolation_basis(
                &[InterpolationConstraint::new(Elem::<Mersenne31>::ONE, 0, 3)],
                &[],
            )
            .unwrap();
        assert_eq!(res.basis.shape(), (0, 0));
        assert_eq!(res.independent_constraints, 0);

        let zero_mat = PolynomialMatrix::<Mersenne31>::zeros(2, 1).unwrap();
        let res = zero_mat
            .interpolation_basis(
                &[InterpolationConstraint::new(
                    Elem::<Mersenne31>::from_raw(3),
                    0,
                    usize::MAX,
                )],
                &[0, 1],
            )
            .unwrap();
        assert_eq!(res.basis, PolynomialMatrix::identity(2).unwrap());
        assert_eq!(res.independent_constraints, 0);
    }

    #[test]
    fn interpolation_basis_reports_allocation_failure_on_huge_order() {
        let input = PolynomialMatrix::from_entries(
            1,
            1,
            alloc::vec![Polynomial::<Mersenne31>::one().unwrap()],
        )
        .unwrap();
        let order = usize::MAX / Mersenne31::BYTES;
        let error = input
            .interpolation_basis(
                &[InterpolationConstraint::new(
                    Elem::<Mersenne31>::ONE,
                    0,
                    order,
                )],
                &[0],
            )
            .unwrap_err();
        assert!(matches!(
            error,
            MatrixError::AllocationFailed { entries } if entries == order * Mersenne31::BYTES
        ));
    }
}
