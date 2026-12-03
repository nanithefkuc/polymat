//! Owned rectangular matrices over Fq\[x\].
//!
//! The matrix owns an m-by-n row-major vector of normalized [`Polynomial`]
//! entries, including shapes without rows or columns. Checked
//! construction, entry access, and staged output arithmetic compose the
//! public scalar operations of `poly-ring`; no polynomial arithmetic is
//! re-implemented here.

use alloc::vec::Vec;
use core::fmt;

use crate::ReduceError;
use crate::reduction::{WeakPopovBasis, reduce_owned_basis_scratch};
use fgf::{Elem, FieldBuffer};
use poly_ring::poly::Polynomial;
use poly_ring::{AllocationError, DivisionError, RemainderError};

/// A pair of disjoint mutable row slices borrowed from a [`PolynomialMatrix`].
pub(crate) type RowPairMut<'a, F> = (&'a mut [Polynomial<F>], &'a mut [Polynomial<F>]);

/// A geometry, allocation, shift, polynomial, or reduction error.
///
/// A well-shaped problem without a polynomial solution is an answer, not
/// an error: the affected constructors report it as `Ok(None)`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MatrixError {
    /// A row, column, or degree calculation overflows `usize`.
    GeometryOverflow {
        /// Static description of the failing check.
        context: &'static str,
    },
    /// A length, count, dimension, or size disagrees with the required value.
    /// For two-dimensional shape checks the first differing dimension is
    /// reported.
    DimensionMismatch {
        /// Static description of the failing check.
        context: &'static str,
        /// Required length, count, or dimension.
        expected: usize,
        /// Supplied length, count, or dimension.
        found: usize,
    },
    /// Coordinates lie outside the matrix shape.
    IndexOutOfBounds {
        /// Requested row coordinate.
        row: usize,
        /// Requested column coordinate.
        column: usize,
        /// Matrix rows.
        rows: usize,
        /// Matrix columns.
        columns: usize,
    },
    /// A congruence modulus is the zero polynomial.
    ZeroModulus {
        /// Column carrying the zero modulus.
        column: usize,
    },
    /// An input that must carry at least one series is empty.
    EmptyInput {
        /// Static description of the failing check.
        context: &'static str,
    },
    /// The input is not in shifted weak Popov form under the given shifts.
    NotWeakPopov,
    /// Storage for entries or scratch could not be reserved.
    AllocationFailed {
        /// Number of entries requested.
        entries: usize,
    },
    /// A shift vector did not hold exactly one entry per matrix column.
    ShiftCount {
        /// Matrix columns.
        columns: usize,
        /// Entries in the shift vector.
        shifts: usize,
    },
    /// Normalizing signed shifts overflowed the representable span.
    ShiftSpan {
        /// Minimum signed shift observed.
        minimum: i64,
        /// Maximum signed shift observed.
        maximum: i64,
    },
    /// A supporting polynomial buffer could not be reserved.
    Polynomial(AllocationError),
    /// An owned-basis reduction failed validation or termination.
    Reduction(ReduceError),
}

impl fmt::Display for MatrixError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, formatter)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for MatrixError {}

impl From<AllocationError> for MatrixError {
    fn from(error: AllocationError) -> Self {
        Self::Polynomial(error)
    }
}

impl MatrixError {
    pub(crate) fn from_nonzero_divisor(error: RemainderError) -> Self {
        match error {
            RemainderError::Allocation(error) => Self::Polynomial(error),
            _ => unreachable!("division uses a nonzero polynomial pivot or gcd"),
        }
    }

    pub(crate) fn from_exact_division(error: DivisionError) -> Self {
        match error {
            DivisionError::Allocation(error) => Self::Polynomial(error),
            _ => unreachable!("Bareiss elimination divides exactly by its prior nonzero pivot"),
        }
    }
}

impl From<ReduceError> for MatrixError {
    fn from(error: ReduceError) -> Self {
        Self::Reduction(error)
    }
}

/// A shift vector normalized to nonnegative entries.
///
/// Signed preparation subtracts the common minimum with checked arithmetic;
/// `offset` records the subtracted minimum so a caller can report original
/// shifted degrees. Normalization preserves pivot choice but not the
/// reducer's termination ceiling or its reported shifted degrees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShiftPreparation {
    /// Nonnegative shifts driving the reducer.
    pub shifts: Vec<usize>,
    /// Subtracted common minimum; equals the minimum input shift.
    pub offset: i64,
}

impl ShiftPreparation {
    /// Normalizes signed `shifts` by subtracting their minimum.
    ///
    /// An empty slice yields empty shifts with offset `0`: the only valid
    /// shift vector for a matrix with no columns.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftSpan`] when the span of the input
    /// overflows `usize`.
    pub fn from_signed(shifts: &[i64]) -> Result<Self, MatrixError> {
        if shifts.is_empty() {
            return Ok(Self {
                shifts: Vec::new(),
                offset: 0,
            });
        }
        let (&minimum, &maximum) = match (shifts.iter().min(), shifts.iter().max()) {
            (Some(minimum), Some(maximum)) => (minimum, maximum),
            (None, None) => unreachable!("nonempty slice has extrema"),
            (None, Some(_)) | (Some(_), None) => unreachable!("min and max agree on emptiness"),
        };
        let span = usize::try_from(i128::from(maximum) - i128::from(minimum))
            .map_err(|_| MatrixError::ShiftSpan { minimum, maximum })?;
        let _ = span;
        let mut normalized = Vec::with_capacity(shifts.len());
        for &shift in shifts {
            let entry = usize::try_from(i128::from(shift) - i128::from(minimum))
                .map_err(|_| MatrixError::ShiftSpan { minimum, maximum })?;
            normalized.push(entry);
        }
        Ok(Self {
            shifts: normalized,
            offset: minimum,
        })
    }
}

/// An owned m-by-n matrix over Fq\[x\] in row-major order.
///
/// Entries are normalized [`Polynomial`] values; the zero polynomial is the
/// empty buffer and [`Polynomial::degree`] of it is `None`. The shape is
/// explicit: a 0-by-n matrix holds no rows, an m-by-0 matrix holds rows with
/// no entries, and logical trailing zero columns are part of the shape, never
/// dropped by entry normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolynomialMatrix<F: FieldBuffer> {
    rows: usize,
    columns: usize,
    entries: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> PolynomialMatrix<F> {
    /// Builds an m-by-n matrix from row-major `entries`, normalizing each
    /// entry to the canonical representation.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::GeometryOverflow`] when `rows * columns`
    /// overflows, and [`MatrixError::DimensionMismatch`] when the product
    /// disagrees with the entry count.
    pub fn from_entries(
        rows: usize,
        columns: usize,
        mut entries: Vec<Polynomial<F>>,
    ) -> Result<Self, MatrixError> {
        let count = rows
            .checked_mul(columns)
            .ok_or(MatrixError::GeometryOverflow {
                context: "polynomial matrix entries",
            })?;
        if count != entries.len() {
            return Err(MatrixError::DimensionMismatch {
                context: "polynomial matrix entries",
                expected: count,
                found: entries.len(),
            });
        }
        for entry in &mut entries {
            entry.normalize();
        }
        Ok(Self {
            rows,
            columns,
            entries,
        })
    }

    /// Builds an m-by-n zero matrix.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::AllocationFailed`] when the entry vector cannot
    /// be reserved.
    pub fn zeros(rows: usize, columns: usize) -> Result<Self, MatrixError> {
        let count = rows
            .checked_mul(columns)
            .ok_or(MatrixError::GeometryOverflow {
                context: "polynomial matrix entries",
            })?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|_| MatrixError::AllocationFailed { entries: count })?;
        entries.resize_with(count, Polynomial::zero);
        Ok(Self {
            rows,
            columns,
            entries,
        })
    }

    /// Builds the n-by-n identity matrix.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`PolynomialMatrix::zeros`], plus the
    /// polynomial error when the unit constant cannot be built.
    pub fn identity(size: usize) -> Result<Self, MatrixError> {
        let mut matrix = Self::zeros(size, size)?;
        let one = Polynomial::one()?;
        for index in 0..size {
            matrix.entries[index * size + index].clone_from(&one);
        }
        Ok(matrix)
    }

    /// Returns the explicit `(rows, columns)` shape.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }

    /// Returns the entry at `(row, column)`, or `None` when out of bounds.
    #[must_use]
    pub fn entry(&self, row: usize, column: usize) -> Option<&Polynomial<F>> {
        if row >= self.rows || column >= self.columns {
            return None;
        }
        self.entries.get(row * self.columns + column)
    }

    /// Replaces the entry at `(row, column)` with a normalized polynomial.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::IndexOutOfBounds`] when the coordinates are
    /// out of bounds.
    pub fn set_entry(
        &mut self,
        row: usize,
        column: usize,
        mut value: Polynomial<F>,
    ) -> Result<(), MatrixError> {
        let index = self.checked_index(row, column)?;
        value.normalize();
        self.entries[index] = value;
        Ok(())
    }

    /// Consumes the matrix into its shape and row-major entries.
    ///
    /// The pair round-trips [`PolynomialMatrix::from_entries`]: the entry
    /// count always equals `rows * columns`, including the empty shapes.
    #[must_use]
    pub fn into_entries(self) -> ((usize, usize), Vec<Polynomial<F>>) {
        ((self.rows, self.columns), self.entries)
    }

    /// Returns the borrowed entries of `row`, or `None` when out of bounds.
    ///
    /// The slice borrows the matrix, so no mutable aliasing escapes; use
    /// [`PolynomialMatrix::set_entry`] to modify entries.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[Polynomial<F>]> {
        if row >= self.rows {
            return None;
        }
        let start = row.checked_mul(self.columns)?;
        self.entries.get(start..start.checked_add(self.columns)?)
    }

    /// Returns a mutable slice of the entries in `row`, or `None` when out of bounds.
    pub(crate) fn row_mut(&mut self, row: usize) -> Option<&mut [Polynomial<F>]> {
        if row >= self.rows {
            return None;
        }
        let start = row.checked_mul(self.columns)?;
        let end = start.checked_add(self.columns)?;
        self.entries.get_mut(start..end)
    }

    /// Borrows two distinct rows mutably without cloning.
    ///
    /// Returns `None` if `first == second` or either index is out of bounds.
    pub(crate) fn row_pair_mut(
        &mut self,
        first: usize,
        second: usize,
    ) -> Option<RowPairMut<'_, F>> {
        if first == second || first >= self.rows || second >= self.rows {
            return None;
        }
        let columns = self.columns;
        if first < second {
            let split = second.checked_mul(columns)?;
            let (left, right) = self.entries.split_at_mut(split);
            let first_start = first.checked_mul(columns)?;
            let first_end = first_start.checked_add(columns)?;
            Some((
                left.get_mut(first_start..first_end)?,
                right.get_mut(..columns)?,
            ))
        } else {
            let split = first.checked_mul(columns)?;
            let (left, right) = self.entries.split_at_mut(split);
            let second_start = second.checked_mul(columns)?;
            let second_end = second_start.checked_add(columns)?;
            Some((
                right.get_mut(..columns)?,
                left.get_mut(second_start..second_end)?,
            ))
        }
    }

    /// Returns the transpose, exchanging rows and columns.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::AllocationFailed`] when the transposed entry
    /// vector cannot be reserved.
    pub fn transposed(&self) -> Result<Self, MatrixError> {
        // The entry count is the shape product by construction.
        let count = self.entries.len();
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|_| MatrixError::AllocationFailed { entries: count })?;
        for column in 0..self.columns {
            for row in 0..self.rows {
                entries.push(self.entries[row * self.columns + column].clone());
            }
        }
        Ok(Self {
            rows: self.columns,
            columns: self.rows,
            entries,
        })
    }

    /// Writes `self + other` into `out`, leaving both inputs unchanged.
    ///
    /// The sum is staged in a fresh matrix and moved into `out` only after
    /// every entry succeeds, so any failure leaves `out` unchanged.
    /// Aliasing `out` with an input is rejected by the borrow checker: `out`
    /// is borrowed mutably while the inputs are borrowed immutably.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] when the shapes differ,
    /// [`MatrixError::AllocationFailed`] when the staged matrix cannot be
    /// reserved, or the polynomial error.
    pub fn add_into(&self, other: &Self, out: &mut Self) -> Result<(), MatrixError> {
        self.checked_same_shape(other)?;
        let mut staged = Self::zeros(self.rows, self.columns)?;
        for ((left, right), target) in self
            .entries
            .iter()
            .zip(&other.entries)
            .zip(&mut staged.entries)
        {
            *target = left.add(right)?;
        }
        *out = staged;
        Ok(())
    }

    /// Writes `self - other` into `out`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`PolynomialMatrix::add_into`].
    pub fn sub_into(&self, other: &Self, out: &mut Self) -> Result<(), MatrixError> {
        self.checked_same_shape(other)?;
        let mut staged = Self::zeros(self.rows, self.columns)?;
        for ((left, right), target) in self
            .entries
            .iter()
            .zip(&other.entries)
            .zip(&mut staged.entries)
        {
            *target = left.sub(right)?;
        }
        *out = staged;
        Ok(())
    }

    /// Writes the full product `self * other` into `out`, where
    /// `C[i,j] = sum_k A[i,k] B[k,j]` over Fq\[x\].
    ///
    /// The product is staged in a fresh matrix and moved into `out` only
    /// after every entry succeeds, so any failure leaves `out` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] for an inner-dimension
    /// mismatch, plus reservation and polynomial errors.
    pub fn mul_into(&self, other: &Self, out: &mut Self) -> Result<(), MatrixError> {
        self.mul_truncated_into(other, usize::MAX, out)
    }

    /// Writes the product truncated modulo `x^bound` into `out`.
    ///
    /// `usize::MAX` is the full product; `0` is the zero matrix of the
    /// product shape.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`PolynomialMatrix::mul_into`].
    pub fn mul_truncated_into(
        &self,
        other: &Self,
        bound: usize,
        out: &mut Self,
    ) -> Result<(), MatrixError> {
        if self.columns != other.rows {
            return Err(MatrixError::DimensionMismatch {
                context: "polynomial matrix inner dimension",
                expected: self.columns,
                found: other.rows,
            });
        }
        let mut staged = Self::zeros(self.rows, other.columns)?;
        for row in 0..self.rows {
            for inner in 0..self.columns {
                let left = &self.entries[row * self.columns + inner];
                if left.is_zero() {
                    continue;
                }
                for column in 0..other.columns {
                    let right = &other.entries[inner * other.columns + column];
                    if right.is_zero() {
                        continue;
                    }
                    let target = &mut staged.entries[row * other.columns + column];
                    if bound == usize::MAX {
                        let product = left.multiply(right)?;
                        target.add_assign(&product)?;
                    } else {
                        let product = left.multiply_truncated(right, bound)?;
                        target.add_assign(&product)?;
                        target.truncate(bound);
                    }
                }
            }
        }
        *out = staged;
        Ok(())
    }

    /// Evaluates every entry at `point`, returning row-major field elements.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::AllocationFailed`] when the output buffer
    /// cannot be reserved.
    pub fn evaluate_to_vec(&self, point: Elem<F>) -> Result<Vec<Elem<F>>, MatrixError> {
        // The entry count is the shape product by construction.
        let count = self.entries.len();
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| MatrixError::AllocationFailed { entries: count })?;
        for entry in &self.entries {
            values.push(entry.evaluate(point));
        }
        Ok(values)
    }

    /// Reduces the rows to shifted weak Popov form with exactly `n` shifts.
    ///
    /// Zero rows are allowed; every nonzero result row has a distinct
    /// leading column. The reduction runs on a packed copy of the rows, so a
    /// reduction failure leaves the matrix unchanged; an allocation failure
    /// while writing the result back may leave it partially written.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold
    /// exactly one entry per column, [`MatrixError::Reduction`] when the
    /// reduction fails validation or termination, [`MatrixError::GeometryOverflow`]
    /// when the packed layout exceeds `usize`, and
    /// [`MatrixError::AllocationFailed`] or [`MatrixError::Polynomial`] when
    /// a buffer cannot be reserved.
    pub fn reduce_weak_popov(&mut self, shifts: &[usize]) -> Result<(), MatrixError> {
        if self.is_already_weak_popov(shifts)? {
            return Ok(());
        }
        crate::slab::reduce_weak_popov_slab(self, shifts)
    }

    /// Reduces the rows with an explicit unimodular transformation witness.
    ///
    /// Returns `U` with `U * self = R`, where `R` is `self` reduced to
    /// shifted weak Popov form. Only row additions are tracked; no swaps or
    /// scalings are performed. The reduction runs on packed copies of the
    /// rows, and `U` is assembled before the reduced rows are written back,
    /// so a reduction failure leaves the matrix unchanged; an allocation
    /// failure while writing back may leave it partially written.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`PolynomialMatrix::reduce_weak_popov`].
    pub fn reduce_weak_popov_tracked(
        &mut self,
        shifts: &[usize],
    ) -> Result<PolynomialMatrix<F>, MatrixError> {
        if self.is_already_weak_popov(shifts)? {
            return PolynomialMatrix::identity(self.rows);
        }
        crate::slab::reduce_weak_popov_tracked_slab(self, shifts)
    }

    /// Checks whether `self` is already in shifted weak Popov form without
    /// allocating a packed slab.
    fn is_already_weak_popov(&self, shifts: &[usize]) -> Result<bool, MatrixError> {
        if shifts.len() != self.columns {
            return Err(MatrixError::ShiftCount {
                columns: self.columns,
                shifts: shifts.len(),
            });
        }
        if self.rows == 0 || self.columns == 0 {
            return Ok(true);
        }
        let mut seen = alloc::vec![false; self.columns];
        for row in 0..self.rows {
            let mut best: Option<(usize, usize)> = None;
            let row_entries = &self.entries[row * self.columns..(row + 1) * self.columns];
            for (column, (entry, &shift)) in row_entries.iter().zip(shifts.iter()).enumerate() {
                let Some(degree) = entry.degree() else {
                    continue;
                };
                let shifted = degree.checked_add(shift).ok_or(MatrixError::Reduction(
                    ReduceError::DegreeOverflow { degree, shift },
                ))?;
                if best.is_none_or(|(best_shifted, best_col)| {
                    (shifted, column) > (best_shifted, best_col)
                }) {
                    best = Some((shifted, column));
                }
            }
            if let Some((_, lead_col)) = best {
                if seen[lead_col] {
                    return Ok(false);
                }
                seen[lead_col] = true;
            }
        }
        Ok(true)
    }

    /// Reduces with signed shifts normalized by common-offset subtraction.
    ///
    /// Empty input yields empty shifts with a zero offset, the only valid
    /// shift vector for a matrix without columns. Returns the
    /// [`ShiftPreparation`] carrying the normalized shifts and
    /// the subtracted offset.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`PolynomialMatrix::reduce_weak_popov`],
    /// plus [`MatrixError::ShiftSpan`] for an unrepresentable shift span.
    pub fn reduce_weak_popov_signed(
        &mut self,
        shifts: &[i64],
    ) -> Result<ShiftPreparation, MatrixError> {
        let preparation = ShiftPreparation::from_signed(shifts)?;
        self.reduce_weak_popov(&preparation.shifts)?;
        Ok(preparation)
    }

    fn checked_index(&self, row: usize, column: usize) -> Result<usize, MatrixError> {
        if row >= self.rows || column >= self.columns {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                column,
                rows: self.rows,
                columns: self.columns,
            });
        }
        // In-bounds coordinates index strictly below `rows * columns`, and
        // the entry vector holds exactly that many elements, so the
        // row-major product cannot overflow.
        let index = row
            .checked_mul(self.columns)
            .and_then(|base| base.checked_add(column))
            .expect("in-bounds coordinates fit the row-major entry count");
        Ok(index)
    }

    fn checked_same_shape(&self, other: &Self) -> Result<(), MatrixError> {
        if self.rows != other.rows {
            return Err(MatrixError::DimensionMismatch {
                context: "polynomial matrix shape",
                expected: self.rows,
                found: other.rows,
            });
        }
        if self.columns != other.columns {
            return Err(MatrixError::DimensionMismatch {
                context: "polynomial matrix shape",
                expected: self.columns,
                found: other.columns,
            });
        }
        Ok(())
    }
}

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
