//! Shifted approximant bases.
//!
//! For an m-by-n input `F` and orders `d[j]`, the approximant module holds
//! polynomial rows `p` of length `m` whose product `(p * F)[j]` vanishes
//! modulo `x^d[j]` for every column `j`. A zero order imposes no constraint; no
//! constraints at all return `I_m`. Shifts act on the `m` coordinates of
//! `p`: the output reduces to the requested shifted form.
//!
//! [`PolynomialMatrix::approximant_basis`] runs a slab-backed
//! divide-and-conquer PM-Basis recurrence (handling arbitrary per-column
//! orders) with a flat M-Basis leaf kernel, keeping reusable slab storage
//! across recursion levels before canonicalizing to shifted row Popov form.
//!
//! [`approximant_basis_scalar_reference`] imposes the same constraints one
//! coefficient at a time while recomputing every discrepancy from the full
//! row product; it is the differential control for the PM-Basis path.
//!
//! Every independent scalar constraint multiplies the module index by
//! the field size and raises the determinant degree by one; redundant
//! constraints do neither. The constructor reports the
//! independent-constraint count for verification.

use alloc::vec::Vec;

use fgf::ops::{mul_add, mul_add_matrix_at};
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::ReduceError;
use crate::matrix::{MatrixError, PolynomialMatrix};

/// Order ceiling for the flat M-Basis leaf kernel before PM-Basis splits.
const PM_BASE_ORDER: usize = 16;

/// Reusable scratch buffers for scalar approximant and interpolation recurrences.
pub(crate) struct RecurrenceScratch<F: FieldBuffer> {
    pub(crate) discrepancies: Vec<Elem<F>>,
    pub(crate) product: Polynomial<F>,
    pub(crate) shift: Polynomial<F>,
}

impl<F: FieldBuffer> RecurrenceScratch<F> {
    pub(crate) fn with_rows(rows: usize) -> Self {
        Self {
            discrepancies: Vec::with_capacity(rows),
            product: Polynomial::zero(),
            shift: Polynomial::zero(),
        }
    }
}

/// Shared flat scratch buffers reused by every M-Basis leaf call.
struct PmLeafScratch<F: FieldBuffer> {
    residuals: Vec<u8>,
    pivot_p: Vec<u8>,
    pivot_r: Vec<u8>,
    discrepancies: Vec<Elem<F>>,
    ratios: Vec<Elem<F>>,
    p_targets: Vec<usize>,
    r_targets: Vec<usize>,
}

impl<F: FieldBuffer> PmLeafScratch<F> {
    fn with_rows(rows: usize) -> Self {
        Self {
            residuals: Vec::new(),
            pivot_p: Vec::new(),
            pivot_r: Vec::new(),
            discrepancies: Vec::with_capacity(rows),
            ratios: Vec::with_capacity(rows),
            p_targets: Vec::with_capacity(rows),
            r_targets: Vec::with_capacity(rows),
        }
    }
}

/// Reusable slab storage owned by one recursion level of PM-Basis.
struct PmLevelScratch {
    p1: Vec<u8>,
    p2: Vec<u8>,
    g: Vec<u8>,
    orders1: Vec<usize>,
    active2: Vec<usize>,
    orders2: Vec<usize>,
    rdeg1: Vec<usize>,
}

impl PmLevelScratch {
    const fn new() -> Self {
        Self {
            p1: Vec::new(),
            p2: Vec::new(),
            g: Vec::new(),
            orders1: Vec::new(),
            active2: Vec::new(),
            orders2: Vec::new(),
            rdeg1: Vec::new(),
        }
    }
}

/// Matrix-shape view of a flat row-major polynomial slab.
struct SlabView<'a> {
    data: &'a [u8],
    cols: usize,
    stride: usize,
}

/// Parameters describing one active subproblem of PM-Basis.
struct ActiveProblem<'a> {
    cols: &'a [usize],
    orders: &'a [usize],
    max_order: usize,
    shifts: &'a [usize],
}

/// A shifted approximant basis with its independent-constraint count.
#[derive(Debug, Clone)]
pub struct ApproximantBasis<F: FieldBuffer> {
    /// Canonical m-by-m module basis.
    pub basis: PolynomialMatrix<F>,
    /// Number of independent scalar constraints imposed.
    pub independent_constraints: usize,
}

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Returns a canonical shifted row Popov approximant basis.
    ///
    /// For `F = self`, each row `p` satisfies `(p * F)[j]` congruent to
    /// zero modulo `x^orders[j]` for every column `j`.
    ///
    /// `orders` holds exactly one entry per column; a zero order imposes
    /// no constraint. `shifts` holds one entry per solution coordinate
    /// (`m` entries).
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] when the order count
    /// disagrees with the shape, [`MatrixError::ShiftCount`] when the
    /// shift count does, [`MatrixError::GeometryOverflow`] when a slab
    /// layout exceeds `usize`, and [`MatrixError::AllocationFailed`] or
    /// the polynomial and reduction errors when a buffer cannot be filled.
    pub fn approximant_basis(
        &self,
        orders: &[usize],
        shifts: &[usize],
    ) -> Result<ApproximantBasis<F>, MatrixError> {
        let (rows, columns) = self.shape();
        if orders.len() != columns {
            return Err(MatrixError::DimensionMismatch {
                context: "approximant order count",
                expected: columns,
                found: orders.len(),
            });
        }
        if shifts.len() != rows {
            return Err(MatrixError::ShiftCount {
                columns: rows,
                shifts: shifts.len(),
            });
        }
        if rows == 0 {
            return Ok(ApproximantBasis {
                basis: PolynomialMatrix::zeros(0, 0)?,
                independent_constraints: 0,
            });
        }
        let Some(PackedInput {
            data: f_buf,
            orders: active_orders,
            max_order,
        }) = pack_active_columns(self, orders)?
        else {
            return Ok(ApproximantBasis {
                basis: PolynomialMatrix::identity(rows)?,
                independent_constraints: 0,
            });
        };
        let active_count = active_orders.len();
        let bytes = F::BYTES;
        let out_stride = max_order
            .checked_add(1)
            .ok_or(MatrixError::GeometryOverflow {
                context: "approximant basis stride",
            })?;
        let p_bytes = checked_slab_bytes(rows, rows, out_stride, bytes, "approximant basis slab")?;
        let mut p_buf = Vec::new();
        reserve_zeroed_bytes(&mut p_buf, p_bytes)?;

        let mut active_indices: Vec<usize> = Vec::new();
        active_indices
            .try_reserve_exact(active_count)
            .map_err(|_| MatrixError::AllocationFailed {
                entries: active_count,
            })?;
        active_indices.extend(0..active_count);

        let depth = pm_depth(max_order);
        let mut pool = Vec::new();
        pool.try_reserve_exact(depth)
            .map_err(|_| MatrixError::AllocationFailed { entries: depth })?;
        pool.resize_with(depth, PmLevelScratch::new);
        let mut rdeg = Vec::new();
        rdeg.try_reserve_exact(rows)
            .map_err(|_| MatrixError::AllocationFailed { entries: rows })?;
        rdeg.resize(rows, 0);
        let mut leaf = PmLeafScratch::with_rows(rows);

        let input_view = SlabView {
            data: &f_buf,
            cols: active_count,
            stride: max_order,
        };
        let problem = ActiveProblem {
            cols: &active_indices,
            orders: &active_orders,
            max_order,
            shifts,
        };
        pm_basis_slab::<F>(
            rows,
            &input_view,
            &problem,
            &mut p_buf,
            &mut rdeg,
            &mut pool,
            &mut leaf,
        )?;

        let mut basis = export_basis_matrix::<F>(rows, &p_buf, out_stride)?;
        basis.reduce_popov(shifts)?;
        // A canonical shifted row Popov basis of this full-rank module places
        // every row's pivot on the diagonal, so the determinant degree equals
        // the sum of the diagonal degrees, which equals the independent
        // scalar-constraint count.
        let independent = (0..rows)
            .map(|row| {
                basis
                    .entry(row, row)
                    .and_then(Polynomial::degree)
                    .unwrap_or(0)
            })
            .sum();
        Ok(ApproximantBasis {
            basis,
            independent_constraints: independent,
        })
    }

    /// Imposes one scalar constraint `(B * F)[i,column] = 0` at `x^order`.
    ///
    /// Returns whether the constraint was independent (a nonzero
    /// discrepancy existed).
    fn impose_scalar_constraint(
        input: &PolynomialMatrix<F>,
        basis: &mut PolynomialMatrix<F>,
        column: usize,
        order: usize,
        shifts: &[usize],
        scratch: &mut RecurrenceScratch<F>,
    ) -> Result<bool, MatrixError> {
        let (rows, _) = basis.shape();
        // Discrepancies from the unchanged current basis.
        scratch.discrepancies.clear();
        for row in 0..rows {
            let delta = Self::residual_coefficient(input, basis, row, column, order);
            scratch.discrepancies.push(delta);
        }
        if scratch.discrepancies.iter().all(|delta| delta.is_zero()) {
            return Ok(false);
        }
        // Pivot: minimum shifted row-leading pair among nonzero-discrepancy
        // rows, then row index.
        let mut pivot: Option<usize> = None;
        let mut pivot_key: Option<(usize, usize)> = None;
        for (row, discrepancy) in scratch.discrepancies.iter().enumerate().take(rows) {
            if discrepancy.is_zero() {
                continue;
            }
            let key = Self::shifted_row_key(basis, row, shifts)?;
            if pivot_key.is_none_or(|current| key < current) {
                pivot_key = Some(key);
                pivot = Some(row);
            }
        }
        // A nonzero discrepancy exists above and the selection loop only
        // skips zero-discrepancy rows, so a pivot is always selected.
        let pivot = pivot.expect("a nonzero discrepancy names a pivot row");
        let pivot_inv = scratch.discrepancies[pivot].inv();
        // Cancel every other nonzero-discrepancy row against the OLD pivot.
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
        // Multiply the pivot by x last.
        let pivot_row = basis.row_mut(pivot).expect("pivot row index is in bounds");
        for entry in pivot_row {
            if entry.is_zero() {
                continue;
            }
            scratch.shift.assign_from(entry);
            entry.set_zero();
            entry.add_scaled_shifted_assign(Elem::<F>::ONE, &scratch.shift, 1)?;
        }
        Ok(true)
    }

    /// Returns the `x^order` coefficient of row `row` of `basis * input`
    /// restricted to one column without allocating a product polynomial.
    fn residual_coefficient(
        input: &PolynomialMatrix<F>,
        basis: &PolynomialMatrix<F>,
        row: usize,
        column: usize,
        order: usize,
    ) -> Elem<F> {
        let (input_rows, _) = input.shape();
        let (_, basis_columns) = basis.shape();
        let mut total = Elem::<F>::ZERO;
        for inner in 0..input_rows.min(basis_columns) {
            let Some(left) = basis.entry(row, inner) else {
                continue;
            };
            let Some(right) = input.entry(inner, column) else {
                continue;
            };
            total = total.add(left.product_coefficient(right, order));
        }
        total
    }

    /// Returns the shifted row-leading pair `(shifted degree, column)` of
    /// a basis row, or `MAX` when the row is zero.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::Reduction`] on shifted-degree overflow.
    pub(crate) fn shifted_row_key(
        basis: &PolynomialMatrix<F>,
        row: usize,
        shifts: &[usize],
    ) -> Result<(usize, usize), MatrixError> {
        let (_, columns) = basis.shape();
        let mut best: Option<(usize, usize)> = None;
        for (column, &shift) in shifts.iter().enumerate().take(columns) {
            let Some(entry) = basis.entry(row, column) else {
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
        Ok(best.unwrap_or((usize::MAX, usize::MAX)))
    }
}

/// Computes a canonical shifted row Popov approximant basis through the
/// per-constraint scalar recurrence.
///
/// Serves as the differential control for
/// [`PolynomialMatrix::approximant_basis`]. Each discrepancy is recomputed
/// from the full row product `B * F` through per-entry polynomial operations.
///
/// # Errors
///
/// Returns [`MatrixError::DimensionMismatch`] when the order count
/// disagrees with the shape, [`MatrixError::ShiftCount`] when the
/// shift count does, plus polynomial and reduction errors.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn approximant_basis_scalar_reference<F: FieldBuffer>(
    input: &PolynomialMatrix<F>,
    orders: &[usize],
    shifts: &[usize],
) -> Result<ApproximantBasis<F>, MatrixError> {
    let (rows, columns) = input.shape();
    if orders.len() != columns {
        return Err(MatrixError::DimensionMismatch {
            context: "approximant order count",
            expected: columns,
            found: orders.len(),
        });
    }
    if shifts.len() != rows {
        return Err(MatrixError::ShiftCount {
            columns: rows,
            shifts: shifts.len(),
        });
    }
    let mut basis = PolynomialMatrix::identity(rows)?;
    let mut scratch = RecurrenceScratch::with_rows(rows);
    let mut independent = 0usize;
    for (column, &order) in orders.iter().enumerate() {
        for coefficient in 0..order {
            if PolynomialMatrix::impose_scalar_constraint(
                input,
                &mut basis,
                column,
                coefficient,
                shifts,
                &mut scratch,
            )? {
                independent += 1;
            }
        }
    }
    basis.reduce_popov(shifts)?;
    Ok(ApproximantBasis {
        basis,
        independent_constraints: independent,
    })
}

struct PackedInput {
    data: Vec<u8>,
    orders: Vec<usize>,
    max_order: usize,
}

/// Packs all active (nonzero, positive-order) columns of `input` into a
/// contiguous row-major byte slab. Returns `None` when no constraint is active.
fn pack_active_columns<F: FieldBuffer>(
    input: &PolynomialMatrix<F>,
    orders: &[usize],
) -> Result<Option<PackedInput>, MatrixError> {
    let rows = input.shape().0;
    let mut orig_cols = Vec::new();
    let mut active_orders = Vec::new();
    let mut max_order = 0usize;
    for (column, &order) in orders.iter().enumerate() {
        if order == 0 {
            continue;
        }
        if (0..rows).all(|inner| input.entry(inner, column).is_none_or(Polynomial::is_zero)) {
            continue;
        }
        orig_cols.push(column);
        active_orders.push(order);
        max_order = max_order.max(order);
    }
    if orig_cols.is_empty() {
        return Ok(None);
    }
    let active_count = orig_cols.len();
    let bytes = F::BYTES;
    let f_bytes = checked_slab_bytes(
        rows,
        active_count,
        max_order,
        bytes,
        "approximant input slab",
    )?;
    let mut f_buf = Vec::new();
    reserve_zeroed_bytes(&mut f_buf, f_bytes)?;
    for (slot, (&orig_col, &order)) in orig_cols.iter().zip(&active_orders).enumerate() {
        let max_bytes = order * bytes;
        for row in 0..rows {
            let Some(entry) = input.entry(row, orig_col) else {
                continue;
            };
            let packed = entry.as_packed();
            let copy_len = packed.len().min(max_bytes);
            let start = (row * active_count + slot) * max_order * bytes;
            f_buf[start..start + copy_len].copy_from_slice(&packed[..copy_len]);
        }
    }
    Ok(Some(PackedInput {
        data: f_buf,
        orders: active_orders,
        max_order,
    }))
}

/// Converts a square row-major polynomial slab into an owned matrix.
fn export_basis_matrix<F: FieldBuffer>(
    rows: usize,
    slab: &[u8],
    stride: usize,
) -> Result<PolynomialMatrix<F>, MatrixError> {
    let bytes = F::BYTES;
    let entry_count = rows
        .checked_mul(rows)
        .ok_or(MatrixError::GeometryOverflow {
            context: "polynomial matrix entries",
        })?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(entry_count)
        .map_err(|_| MatrixError::AllocationFailed {
            entries: entry_count,
        })?;
    for row in 0..rows {
        for col in 0..rows {
            let start = (row * rows + col) * stride * bytes;
            let cell = &slab[start..start + stride * bytes];
            let live_bytes = live_lanes::<F>(cell) * bytes;
            let mut packed = Vec::new();
            if live_bytes > 0 {
                packed.try_reserve_exact(live_bytes).map_err(|_| {
                    MatrixError::AllocationFailed {
                        entries: live_bytes,
                    }
                })?;
                packed.extend_from_slice(&cell[..live_bytes]);
            }
            let Some(polynomial) = Polynomial::from_packed(packed) else {
                unreachable!("live byte slice is a whole number of field elements");
            };
            entries.push(polynomial);
        }
    }
    PolynomialMatrix::from_entries(rows, rows, entries)
}

/// Computes the recursion depth needed for `max_order` with leaf ceiling
/// `PM_BASE_ORDER`.
fn pm_depth(max_order: usize) -> usize {
    let mut depth = 0usize;
    let mut current = max_order;
    while current > PM_BASE_ORDER {
        current = current.div_ceil(2);
        depth += 1;
    }
    depth
}

/// Computes `rows * cols * stride * elem_bytes` with checked arithmetic.
fn checked_slab_bytes(
    rows: usize,
    cols: usize,
    stride: usize,
    elem_bytes: usize,
    context: &'static str,
) -> Result<usize, MatrixError> {
    rows.checked_mul(cols)
        .and_then(|cells| cells.checked_mul(stride))
        .and_then(|lanes| lanes.checked_mul(elem_bytes))
        .ok_or(MatrixError::GeometryOverflow { context })
}

/// Clears `buffer`, reserves `bytes` capacity, and zero-fills it.
fn reserve_zeroed_bytes(buffer: &mut Vec<u8>, bytes: usize) -> Result<(), MatrixError> {
    buffer.clear();
    if buffer.capacity() < bytes {
        buffer
            .try_reserve_exact(bytes)
            .map_err(|_| MatrixError::AllocationFailed { entries: bytes })?;
    }
    buffer.resize(bytes, 0);
    Ok(())
}

/// Clears `buffer` and ensures capacity for at least `count` entries.
fn reserve_reuse<T>(buffer: &mut Vec<T>, count: usize) -> Result<(), MatrixError> {
    buffer.clear();
    if buffer.capacity() < count {
        buffer
            .try_reserve_exact(count)
            .map_err(|_| MatrixError::AllocationFailed { entries: count })?;
    }
    Ok(())
}

/// Returns the number of live element lanes in a packed cell slice.
fn live_lanes<F: FieldBuffer>(slice: &[u8]) -> usize {
    slice
        .iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |pos| pos / F::BYTES + 1)
}

/// Computes a shifted weak Popov approximant basis `p_out` (with invariant
/// leading column `lcol[i] == i`, monic pivots, and exact shifted row degrees
/// `rdeg_out[i]`) for `problem` over `input`.
///
/// Reuses `pool[0]` for this level and passes `pool[1..]` to recursive calls,
/// keeping zero per-level heap allocations once warmed.
fn pm_basis_slab<F: FieldBuffer>(
    rows: usize,
    input: &SlabView<'_>,
    problem: &ActiveProblem<'_>,
    p_out: &mut [u8],
    rdeg_out: &mut [usize],
    pool: &mut [PmLevelScratch],
    leaf: &mut PmLeafScratch<F>,
) -> Result<(), MatrixError> {
    let max_order = problem.max_order;
    if max_order <= PM_BASE_ORDER {
        return m_basis_slab::<F>(rows, input, problem, p_out, rdeg_out, leaf);
    }
    let bytes = F::BYTES;
    let d1 = max_order / 2;
    let d2 = max_order - d1;
    let lower_stride = d1 + 1;
    let upper_stride = d2 + 1;
    let out_stride = max_order + 1;
    let (level, rest) = pool.split_at_mut(1);
    let level = &mut level[0];

    let active_count = problem.cols.len();
    reserve_reuse(&mut level.orders1, active_count)?;
    reserve_reuse(&mut level.active2, active_count)?;
    reserve_reuse(&mut level.orders2, active_count)?;
    for (&col, &order) in problem.cols.iter().zip(problem.orders) {
        level.orders1.push(order.min(d1));
        if order > d1 {
            level.active2.push(col);
            level.orders2.push(order - d1);
        }
    }
    let p1_bytes = checked_slab_bytes(rows, rows, lower_stride, bytes, "pm-basis p1 slab")?;
    let p2_bytes = checked_slab_bytes(rows, rows, upper_stride, bytes, "pm-basis p2 slab")?;
    let k2 = level.active2.len();
    let g_bytes = checked_slab_bytes(rows, k2, d2, bytes, "pm-basis residual slab")?;
    reserve_zeroed_bytes(&mut level.p1, p1_bytes)?;
    reserve_zeroed_bytes(&mut level.p2, p2_bytes)?;
    reserve_zeroed_bytes(&mut level.g, g_bytes)?;
    reserve_reuse(&mut level.rdeg1, rows)?;
    level.rdeg1.resize(rows, 0);

    // Step 1: lower-half approximant basis P1 for orders clamped to d1.
    let sub1 = ActiveProblem {
        cols: problem.cols,
        orders: &level.orders1,
        max_order: d1,
        shifts: problem.shifts,
    };
    pm_basis_slab::<F>(
        rows,
        input,
        &sub1,
        &mut level.p1,
        &mut level.rdeg1,
        rest,
        leaf,
    )?;

    // Step 2: middle residual G = ((P1 * F) / x^d1) mod x^d2 on active2 only.
    compute_middle_residual::<F>(
        rows,
        &level.p1,
        lower_stride,
        input,
        &level.active2,
        &level.orders2,
        d1,
        d2,
        &mut level.g,
    );

    // Step 3: upper-half approximant basis P2 for residual G under shifts rdeg1.
    // Reuse `orders1` for the dense index slice `0..k2`.
    level.orders1.clear();
    level.orders1.extend(0..k2);
    let g_view = SlabView {
        data: &level.g,
        cols: k2,
        stride: d2,
    };
    let sub2 = ActiveProblem {
        cols: &level.orders1,
        orders: &level.orders2,
        max_order: d2,
        shifts: &level.rdeg1,
    };
    pm_basis_slab::<F>(rows, &g_view, &sub2, &mut level.p2, rdeg_out, rest, leaf)?;

    // Step 4: compose P = P2 * P1 into `p_out`.
    multiply_p_slabs::<F>(
        rows,
        &level.p2,
        upper_stride,
        &level.p1,
        lower_stride,
        p_out,
        out_stride,
    );
    Ok(())
}

/// Flat M-Basis leaf kernel for `1 <= problem.max_order <= PM_BASE_ORDER`.
///
/// Maintains the invariant that every row `i` has shifted leading column `i`,
/// monic pivot, and exact shifted row degree `rdeg_out[i]`. Because each row
/// can pivot at most once per order `k`, every entry in `p_out` stays within
/// degree `<= max_order` (`p_stride = max_order + 1`).
fn m_basis_slab<F: FieldBuffer>(
    rows: usize,
    input: &SlabView<'_>,
    problem: &ActiveProblem<'_>,
    p_out: &mut [u8],
    rdeg_out: &mut [usize],
    scratch: &mut PmLeafScratch<F>,
) -> Result<(), MatrixError> {
    let bytes = F::BYTES;
    let max_order = problem.max_order;
    let active_count = problem.cols.len();
    let p_stride = max_order + 1;
    let p_row_bytes = rows * p_stride * bytes;
    let r_row_bytes = active_count * max_order * bytes;

    p_out[..rows * p_row_bytes].fill(0);
    for row in 0..rows {
        let start = (row * rows + row) * p_stride * bytes;
        F::encode(&mut p_out[start..start + bytes], Elem::<F>::ONE);
    }
    rdeg_out.copy_from_slice(problem.shifts);

    let r_bytes = checked_slab_bytes(
        rows,
        active_count,
        max_order,
        bytes,
        "m-basis residual slab",
    )?;
    reserve_zeroed_bytes(&mut scratch.residuals, r_bytes)?;
    for row in 0..rows {
        for (slot, (&col, &order)) in problem.cols.iter().zip(problem.orders).enumerate() {
            let src_start = (row * input.cols + col) * input.stride * bytes;
            let dst_start = (row * active_count + slot) * max_order * bytes;
            let copy_len = order * bytes;
            scratch.residuals[dst_start..dst_start + copy_len]
                .copy_from_slice(&input.data[src_start..src_start + copy_len]);
        }
    }
    reserve_reuse(&mut scratch.discrepancies, rows)?;
    reserve_reuse(&mut scratch.ratios, rows)?;
    reserve_reuse(&mut scratch.p_targets, rows)?;
    reserve_reuse(&mut scratch.r_targets, rows)?;

    for k in 0..max_order {
        for (slot, &order) in problem.orders.iter().enumerate() {
            if k >= order {
                continue;
            }
            scratch.discrepancies.clear();
            let mut any_nonzero = false;
            for row in 0..rows {
                let offset = row * r_row_bytes + (slot * max_order + k) * bytes;
                let delta = F::decode(&scratch.residuals[offset..offset + bytes]);
                if !delta.is_zero() {
                    any_nonzero = true;
                }
                scratch.discrepancies.push(delta);
            }
            if !any_nonzero {
                continue;
            }
            let shift_residual = slot + 1 < active_count || k + 1 < max_order;
            apply_m_basis_pivot::<F>(
                rows,
                active_count,
                max_order,
                problem.shifts,
                p_out,
                rdeg_out,
                scratch,
                shift_residual,
            )?;
        }
    }
    Ok(())
}

/// Selects the minimum shifted-degree pivot for the current `scratch.discrepancies`,
/// cancels every other nonzero-discrepancy row via `mul_add_matrix_at`, and
/// multiplies the pivot row of `p_out` (and optionally `scratch.residuals`) by `x`.
#[allow(clippy::too_many_arguments)]
fn apply_m_basis_pivot<F: FieldBuffer>(
    rows: usize,
    active_count: usize,
    max_order: usize,
    shifts: &[usize],
    p_out: &mut [u8],
    rdeg_out: &mut [usize],
    scratch: &mut PmLeafScratch<F>,
    shift_residual: bool,
) -> Result<(), MatrixError> {
    let bytes = F::BYTES;
    let p_stride = max_order + 1;
    let p_row_bytes = rows * p_stride * bytes;
    let r_row_bytes = active_count * max_order * bytes;
    // Pivot minimizes `(rdeg_out[row], row)` among nonzero-discrepancy rows;
    // since `lcol[row] == row` is invariant and distinct, this preserves
    // `lcol[row] == row` and `rdeg_out[row]` for every non-pivot row.
    let mut pivot = 0usize;
    let mut pivot_key = (usize::MAX, usize::MAX);
    for (row, discrepancy) in scratch.discrepancies.iter().enumerate() {
        if discrepancy.is_zero() {
            continue;
        }
        let candidate = (rdeg_out[row], row);
        if candidate < pivot_key {
            pivot_key = candidate;
            pivot = row;
        }
    }
    let next_rdeg = rdeg_out[pivot]
        .checked_add(1)
        .ok_or(MatrixError::Reduction(ReduceError::DegreeOverflow {
            degree: (rdeg_out[pivot] - shifts[pivot]).saturating_add(1),
            shift: shifts[pivot],
        }))?;
    let pivot_inv = scratch.discrepancies[pivot].inv();
    scratch.ratios.clear();
    scratch.p_targets.clear();
    scratch.r_targets.clear();
    for (row, discrepancy) in scratch.discrepancies.iter().enumerate() {
        if row == pivot || discrepancy.is_zero() {
            continue;
        }
        scratch.ratios.push(discrepancy.mul(pivot_inv).neg());
        scratch.p_targets.push(row * p_row_bytes);
        scratch.r_targets.push(row * r_row_bytes);
    }
    if !scratch.ratios.is_empty() {
        reserve_zeroed_bytes(&mut scratch.pivot_p, p_row_bytes)?;
        reserve_zeroed_bytes(&mut scratch.pivot_r, r_row_bytes)?;
        let p_start = pivot * p_row_bytes;
        let r_start = pivot * r_row_bytes;
        scratch
            .pivot_p
            .copy_from_slice(&p_out[p_start..p_start + p_row_bytes]);
        scratch
            .pivot_r
            .copy_from_slice(&scratch.residuals[r_start..r_start + r_row_bytes]);
        mul_add_matrix_at::<F>(
            p_out,
            p_row_bytes,
            &scratch.p_targets,
            &[(&scratch.ratios, &scratch.pivot_p)],
        );
        mul_add_matrix_at::<F>(
            &mut scratch.residuals,
            r_row_bytes,
            &scratch.r_targets,
            &[(&scratch.ratios, &scratch.pivot_r)],
        );
    }
    // Multiply pivot row of P by x: lane `max_order` of every cell is
    // guaranteed zero before the shift, so a single row shift keeps every cell
    // isolated after zeroing lane 0 of each column.
    let p_start = pivot * p_row_bytes;
    let p_slice = &mut p_out[p_start..p_start + p_row_bytes];
    for col in 0..rows {
        let top = (col * p_stride + max_order) * bytes;
        debug_assert!(p_slice[top..top + bytes].iter().all(|&byte| byte == 0));
    }
    p_slice.copy_within(0..p_row_bytes - bytes, bytes);
    for col in 0..rows {
        let lane0 = col * p_stride * bytes;
        p_slice[lane0..lane0 + bytes].fill(0);
    }
    if shift_residual {
        let r_start = pivot * r_row_bytes;
        let r_slice = &mut scratch.residuals[r_start..r_start + r_row_bytes];
        r_slice.copy_within(0..r_row_bytes - bytes, bytes);
        for col in 0..active_count {
            let lane0 = col * max_order * bytes;
            r_slice[lane0..lane0 + bytes].fill(0);
        }
    }
    rdeg_out[pivot] = next_rdeg;
    Ok(())
}

/// Computes `g_out = ((p1 * f) / x^d1) mod x^d2` directly over the middle
/// coefficient window `[d1, d1 + ord2)` for every active column in `active2`.
#[allow(clippy::too_many_arguments)]
fn compute_middle_residual<F: FieldBuffer>(
    rows: usize,
    p1: &[u8],
    p1_stride: usize,
    input: &SlabView<'_>,
    active2: &[usize],
    orders2: &[usize],
    d1: usize,
    d2: usize,
    g_out: &mut [u8],
) {
    let bytes = F::BYTES;
    let k2 = active2.len();
    for i in 0..rows {
        for (c2, (&col, &ord2)) in active2.iter().zip(orders2).enumerate() {
            let out_start = (i * k2 + c2) * d2 * bytes;
            let out_cell = &mut g_out[out_start..out_start + ord2 * bytes];
            let b_limit = d1 + ord2;
            for inner in 0..rows {
                let a_start = (i * rows + inner) * p1_stride * bytes;
                let a_cell = &p1[a_start..a_start + p1_stride * bytes];
                let a_len = live_lanes::<F>(a_cell);
                if a_len == 0 {
                    continue;
                }
                let b_start_cell = (inner * input.cols + col) * input.stride * bytes;
                let b_cell = &input.data[b_start_cell..b_start_cell + b_limit * bytes];
                let b_len = live_lanes::<F>(b_cell);
                if b_len == 0 {
                    continue;
                }
                for u in 0..a_len {
                    if b_len + u <= d1 {
                        continue;
                    }
                    let t_start = u.saturating_sub(d1);
                    if t_start >= ord2 {
                        break;
                    }
                    let coeff = F::decode(&a_cell[u * bytes..(u + 1) * bytes]);
                    if coeff.is_zero() {
                        continue;
                    }
                    let t_end = ord2.min(b_len + u - d1);
                    let b_start = d1 + t_start - u;
                    let span = t_end - t_start;
                    mul_add(
                        &mut out_cell[t_start * bytes..t_end * bytes],
                        coeff,
                        &b_cell[b_start * bytes..(b_start + span) * bytes],
                    );
                }
            }
        }
    }
}

/// Computes `p_out = p2 * p1` inside flat row-major polynomial slabs.
fn multiply_p_slabs<F: FieldBuffer>(
    rows: usize,
    upper: &[u8],
    upper_stride: usize,
    lower: &[u8],
    lower_stride: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    let bytes = F::BYTES;
    out[..rows * rows * out_stride * bytes].fill(0);
    for i in 0..rows {
        for inner in 0..rows {
            let a_start = (i * rows + inner) * upper_stride * bytes;
            let a_cell = &upper[a_start..a_start + upper_stride * bytes];
            let a_len = live_lanes::<F>(a_cell);
            if a_len == 0 {
                continue;
            }
            for k in 0..rows {
                let b_start = (inner * rows + k) * lower_stride * bytes;
                let b_cell = &lower[b_start..b_start + lower_stride * bytes];
                let b_len = live_lanes::<F>(b_cell);
                if b_len == 0 {
                    continue;
                }
                let out_start = (i * rows + k) * out_stride * bytes;
                let out_cell = &mut out[out_start..out_start + out_stride * bytes];
                for u in 0..a_len {
                    let coeff = F::decode(&a_cell[u * bytes..(u + 1) * bytes]);
                    if coeff.is_zero() {
                        continue;
                    }
                    mul_add(
                        &mut out_cell[u * bytes..(u + b_len) * bytes],
                        coeff,
                        &b_cell[..b_len * bytes],
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;
    use fgf::binary::{Polynomial as BinaryPoly, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::{Goldilocks, Mersenne31};

    type Gf8B = FiniteField<2, 8, BinaryPoly<{ fgf::binary::AES }>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    fn next_elem<F: FieldBuffer>(seed: &mut u64) -> Elem<F> {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        F::decode(&seed.to_le_bytes()[..F::BYTES])
    }

    fn pseudo_polynomial<F: FieldBuffer>(seed: u64, count: usize) -> Polynomial<F> {
        let mut state = seed | 1;
        let mut coefficients = Vec::with_capacity(count);
        for _ in 0..count {
            coefficients.push(next_elem::<F>(&mut state));
        }
        Polynomial::from_coefficients(&coefficients).expect("fixture polynomial reserves")
    }

    fn pseudo_matrix<F: FieldBuffer>(
        rows: usize,
        columns: usize,
        degrees: &[usize],
    ) -> PolynomialMatrix<F> {
        let mut seed = 1u64;
        let mut entries = Vec::with_capacity(rows * columns);
        for _ in 0..rows * columns {
            let degree = degrees[entries.len() % degrees.len()];
            seed = seed.wrapping_mul(0x9E_37_79_B9_7F_4A_7C_15).wrapping_add(1);
            entries.push(pseudo_polynomial(seed, degree));
        }
        PolynomialMatrix::from_entries(rows, columns, entries).expect("fixture matrix reserves")
    }

    fn check_matches_scalar<F: FieldBuffer + PartialEq>(
        input: &PolynomialMatrix<F>,
        orders: &[usize],
        shifts: &[usize],
    ) {
        let reference =
            approximant_basis_scalar_reference(input, orders, shifts).expect("reference succeeds");
        let candidate = input
            .approximant_basis(orders, shifts)
            .expect("approximant basis succeeds");
        assert_eq!(candidate.basis, reference.basis);
        assert_eq!(
            candidate.independent_constraints,
            reference.independent_constraints
        );
        assert!(candidate.basis.is_popov(shifts));
    }

    #[test]
    fn approximant_basis_matches_scalar_reference() {
        let cases: [(usize, usize, &[usize], &[usize]); 6] = [
            (2, 2, &[3, 2], &[0, 1]),
            (3, 2, &[4, 1], &[0, 0, 2]),
            (2, 3, &[5, 0, 2], &[1, 3]),
            (1, 1, &[6], &[0]),
            (4, 2, &[3, 3], &[5, 4, 3, 2]),
            (2, 1, &[7], &[0, 0]),
        ];
        for (rows, columns, orders, shifts) in cases {
            let input = pseudo_matrix::<Mersenne31>(rows, columns, &[1, 2, 3]);
            check_matches_scalar(&input, orders, shifts);
        }
    }

    #[test]
    fn pm_basis_matches_scalar_reference_across_orders_and_fields() {
        // Exercises leaf (<= 16), single split (17..=32), multi-level splits
        // (33..=65), non-uniform mixed orders (short columns dropped at lower
        // recursion levels), unbalanced shifts, and rank-deficient inputs.
        let cases: [(usize, usize, &[usize], &[usize]); 9] = [
            (1, 1, &[33], &[0]),
            (2, 2, &[17, 17], &[0, 3]),
            (3, 2, &[25, 19], &[4, 0, 7]),
            (3, 3, &[33, 5, 18], &[0, 2, 1]),
            (4, 3, &[35, 35, 35], &[0, 0, 0, 0]),
            (4, 2, &[40, 12], &[9, 1, 5, 0]),
            (2, 3, &[17, 0, 38], &[2, 0]),
            (3, 2, &[65, 2], &[0, 1, 2]),
            (2, 2, &[16, 16], &[0, 0]),
        ];
        for (rows, columns, orders, shifts) in cases {
            let m31 = pseudo_matrix::<Mersenne31>(rows, columns, &[0, 1, 3, 7, 11]);
            check_matches_scalar(&m31, orders, shifts);
            let gf8 = pseudo_matrix::<Gf8B>(rows, columns, &[0, 2, 5, 9]);
            check_matches_scalar(&gf8, orders, shifts);
            let gf16 = pseudo_matrix::<Gf16>(rows, columns, &[1, 4, 8]);
            check_matches_scalar(&gf16, orders, shifts);
        }
        let gl = pseudo_matrix::<Goldilocks>(3, 2, &[0, 3, 7]);
        check_matches_scalar(&gl, &[37, 18], &[3, 0, 1]);
    }

    #[test]
    fn pm_basis_matches_scalar_reference_on_sparse_and_dependent_columns() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for trial in 0..8usize {
            let rows = 2 + (trial % 3);
            let cols = 1 + ((trial / 3) % 3);
            let mut entries = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                for c in 0..cols {
                    let pick = next_elem::<Mersenne31>(&mut seed).to_raw();
                    if pick.is_multiple_of(3) {
                        entries.push(Polynomial::zero());
                    } else if pick.is_multiple_of(5) && c > 0 {
                        // Exact column dependence creates redundant constraints.
                        let copy: Polynomial<Mersenne31> = entries[r * cols].clone();
                        entries.push(copy);
                    } else {
                        let len = 1 + (pick as usize % 20);
                        entries.push(pseudo_polynomial(seed ^ (r * 31 + c) as u64, len));
                    }
                }
            }
            let input = PolynomialMatrix::from_entries(rows, cols, entries).unwrap();
            let orders: Vec<usize> = (0..cols)
                .map(|c| {
                    let v = next_elem::<Mersenne31>(&mut seed).to_raw() as usize;
                    if (trial + c).is_multiple_of(4) {
                        1 + (v % 4)
                    } else {
                        17 + (v % 22)
                    }
                })
                .collect();
            let shifts: Vec<usize> = (0..rows)
                .map(|_| next_elem::<Mersenne31>(&mut seed).to_raw() as usize % 8)
                .collect();
            check_matches_scalar(&input, &orders, &shifts);
        }
    }

    #[test]
    fn approximant_basis_matches_scalar_reference_on_empty_shapes() {
        let zero_order_input = pseudo_matrix::<Mersenne31>(2, 2, &[1, 2]);
        check_matches_scalar(&zero_order_input, &[0, 0], &[0, 1]);
        assert_eq!(
            zero_order_input
                .approximant_basis(&[0, 0], &[0, 1])
                .unwrap()
                .independent_constraints,
            0
        );

        let rowless = pseudo_matrix::<Mersenne31>(0, 2, &[1, 2]);
        check_matches_scalar(&rowless, &[3, 2], &[]);
        assert_eq!(
            rowless
                .approximant_basis(&[3, 2], &[])
                .unwrap()
                .independent_constraints,
            0
        );
    }

    #[test]
    fn approximant_basis_validation_matches_scalar_reference() {
        let input = pseudo_matrix::<Mersenne31>(2, 2, &[1, 2]);
        for error in [
            input.approximant_basis(&[1], &[0, 0]).unwrap_err(),
            approximant_basis_scalar_reference(&input, &[1], &[0, 0]).unwrap_err(),
        ] {
            assert_eq!(
                error,
                MatrixError::DimensionMismatch {
                    context: "approximant order count",
                    expected: 2,
                    found: 1,
                }
            );
        }
        for error in [
            input.approximant_basis(&[1, 1], &[0]).unwrap_err(),
            approximant_basis_scalar_reference(&input, &[1, 1], &[0]).unwrap_err(),
        ] {
            assert_eq!(
                error,
                MatrixError::ShiftCount {
                    columns: 2,
                    shifts: 1,
                }
            );
        }
    }

    #[test]
    fn approximant_basis_skips_zero_columns() {
        let unit = pseudo_polynomial::<Mersenne31>(7, 3);
        let zero = Polynomial::zero();
        let entries = alloc::vec![unit.clone(), zero.clone(), unit, zero];
        let input = PolynomialMatrix::from_entries(2, 2, entries).expect("fixture matrix reserves");
        check_matches_scalar(&input, &[3, 4], &[0, 1]);
        let zero_matrix = PolynomialMatrix::<Mersenne31>::zeros(1, 1).expect("1x1 zero matrix");
        let result = zero_matrix
            .approximant_basis(&[usize::MAX], &[0])
            .expect("zero column with usize::MAX order succeeds without overflow");
        assert_eq!(result.basis, PolynomialMatrix::identity(1).unwrap());
        assert_eq!(result.independent_constraints, 0);
    }

    #[test]
    fn approximant_basis_reports_allocation_failure_on_huge_order() {
        let input = pseudo_matrix::<Mersenne31>(1, 1, &[1]);
        let order = usize::MAX / Mersenne31::BYTES;
        let error = input.approximant_basis(&[order], &[0]).unwrap_err();
        assert!(matches!(
            error,
            MatrixError::AllocationFailed { entries } if entries == order * Mersenne31::BYTES
        ));
    }

    #[test]
    fn approximant_basis_reports_degree_overflow_on_max_shift() {
        let input = pseudo_matrix::<Mersenne31>(1, 1, &[1]);
        let error = input.approximant_basis(&[1], &[usize::MAX]).unwrap_err();
        assert_eq!(
            error,
            MatrixError::Reduction(ReduceError::DegreeOverflow {
                degree: 1,
                shift: usize::MAX,
            })
        );
    }
}
