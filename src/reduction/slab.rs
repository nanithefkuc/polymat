//! Contiguous byte row slab for shifted weak-Popov reduction.
//!
//! [`SlabData`] stores a polynomial matrix in one byte vector. Every cell
//! owns a fixed-width window of element lanes inside its row, zero-filled
//! beyond the cell's live degree, and a side table records that degree. A
//! row update `target += scale * X^shift * pivot` then runs as one
//! [`fgf::ops::mul_add`] call over the byte span from the first to the last
//! live column of the pivot row instead of per-entry polynomial operations.
//!
//! The reducer is the crate's own [`WeakPopovBasis`] schedule; the slab only
//! supplies row access and the row update. Field arithmetic and polynomial
//! normalization stay with `fgf` and `poly-ring`.
//!
//! [`crate::PolynomialMatrix::reduce_weak_popov`] and
//! [`crate::PolynomialMatrix::reduce_weak_popov_tracked`] reduce through a fresh
//! slab. [`SlabWorkspace`] keeps the slab buffers across calls for repeated
//! reductions of equally shaped matrices.

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::mem;

use fgf::ops::mul_add;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::ReduceError;
use crate::matrix::{MatrixError, PolynomialMatrix};
use crate::reduction::{
    PopovLeadingTerm, WeakPopovBasis, WeakPopovScratch, reduce_owned_basis_scratch,
};

/// A polynomial matrix packed into one contiguous byte buffer.
///
/// # Layout
///
/// Row `r` occupies `row_stride * F::BYTES` bytes. Inside the row, column
/// `c` owns the `col_widths[c]` lanes starting at lane `col_offsets[c]`; the
/// lanes beyond the cell's recorded degree are zero. A failed load or
/// update leaves the slab without a usable layout until the next successful
/// load.
pub struct SlabData<F: FieldBuffer> {
    data: Vec<u8>,
    rows: usize,
    columns: usize,
    col_offsets: Vec<usize>,
    col_widths: Vec<usize>,
    row_stride: usize,
    degrees: Vec<Option<usize>>,
    offset_spare: Vec<usize>,
    field: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for SlabData<F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlabData")
            .field("rows", &self.rows)
            .field("columns", &self.columns)
            .field("row_stride", &self.row_stride)
            .field("col_offsets", &self.col_offsets)
            .field("bytes", &self.data.len())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> SlabData<F> {
    /// Constructs an empty slab.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            data: Vec::new(),
            rows: 0,
            columns: 0,
            col_offsets: Vec::new(),
            col_widths: Vec::new(),
            row_stride: 0,
            degrees: Vec::new(),
            offset_spare: Vec::new(),
            field: PhantomData,
        }
    }

    /// Copies `matrix` into the slab with one window per column.
    ///
    /// Column `c` receives the greater of `initial_min_width` and one lane
    /// more than its highest entry degree, so an `initial_min_width` of zero
    /// packs every column tightly. Retained buffer capacity is reused.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::GeometryOverflow`] when the layout exceeds
    /// `usize`, and [`MatrixError::AllocationFailed`] when a buffer cannot
    /// be reserved.
    pub fn load_from_matrix(
        &mut self,
        matrix: &PolynomialMatrix<F>,
        initial_min_width: usize,
    ) -> Result<(), MatrixError> {
        let (rows, columns) = matrix.shape();
        let mut widths = mem::take(&mut self.col_widths);
        if let Err(error) = reserve_exact(&mut widths, columns, initial_min_width.max(1)) {
            self.col_widths = widths;
            self.rows = 0;
            self.columns = 0;
            self.row_stride = 0;
            return Err(error);
        }
        for entries in (0..rows).filter_map(|row| matrix.row(row)) {
            for (column, entry) in entries.iter().enumerate() {
                let live = entry.degree().map_or(0, |degree| degree + 1);
                widths[column] = widths[column].max(live);
            }
        }
        self.layout(rows, &mut widths)?;
        for (row, entries) in (0..rows).filter_map(|row| Some((row, matrix.row(row)?))) {
            for (column, entry) in entries.iter().enumerate() {
                let degree = entry.degree();
                let live_bytes = degree.map_or(0, |deg| (deg + 1) * F::BYTES);
                let packed = entry.as_packed();
                debug_assert_eq!(
                    packed.len(),
                    live_bytes,
                    "matrix entry must be canonically normalized"
                );
                debug_assert!(
                    live_bytes <= self.col_widths[column] * F::BYTES,
                    "matrix entry exceeds slab column width"
                );
                let start = self.cell_start(row, column);
                self.data[start..start + live_bytes].copy_from_slice(&packed[..live_bytes]);
                self.degrees[row * self.columns + column] = degree;
            }
        }
        Ok(())
    }

    /// Builds the `size`-by-`size` identity as a tracked-reduction witness.
    ///
    /// Every column receives the greater of `initial_width` and one lane.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`SlabData::load_from_matrix`].
    pub fn load_identity(&mut self, size: usize, initial_width: usize) -> Result<(), MatrixError> {
        let mut widths = mem::take(&mut self.col_widths);
        if let Err(error) = reserve_exact(&mut widths, size, initial_width.max(1)) {
            self.col_widths = widths;
            self.rows = 0;
            self.columns = 0;
            self.row_stride = 0;
            return Err(error);
        }
        self.layout(size, &mut widths)?;
        let bytes = F::BYTES;
        for index in 0..size {
            let start = self.cell_start(index, index);
            F::encode(&mut self.data[start..start + bytes], Elem::<F>::ONE);
            self.degrees[index * self.columns + index] = Some(0);
        }
        Ok(())
    }

    /// Exports every cell into the normalized entries of `matrix`.
    ///
    /// Each entry is overwritten through [`poly_ring::poly::Polynomial::assign_packed`], which
    /// reuses the entry's retained capacity.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::DimensionMismatch`] when `matrix` does not
    /// have the slab's shape, and [`MatrixError::Polynomial`] when an entry
    /// buffer cannot be reserved. A failure may leave `matrix` partially
    /// exported.
    pub fn write_to_matrix(&self, matrix: &mut PolynomialMatrix<F>) -> Result<(), MatrixError> {
        let (rows, columns) = matrix.shape();
        if rows != self.rows {
            return Err(MatrixError::DimensionMismatch {
                context: "slab export shape",
                expected: self.rows,
                found: rows,
            });
        }
        if columns != self.columns {
            return Err(MatrixError::DimensionMismatch {
                context: "slab export shape",
                expected: self.columns,
                found: columns,
            });
        }
        let bytes = F::BYTES;
        for row in 0..self.rows {
            let entries = matrix.row_mut(row).unwrap_or(&mut []);
            for (column, entry) in entries.iter_mut().enumerate() {
                let packed = match self.degrees[row * self.columns + column] {
                    None => &self.data[0..0],
                    Some(degree) => {
                        let start = self.cell_start(row, column);
                        &self.data[start..start + (degree + 1) * bytes]
                    }
                };
                entry.assign_packed(packed)?;
            }
        }
        Ok(())
    }

    /// Returns one past the rightmost nonzero column in `row`, or `0` for an
    /// all-zero row.
    fn row_nonzero_len(&self, row: usize) -> usize {
        let start = row * self.columns;
        let row_degrees = &self.degrees[start..start + self.columns];
        row_degrees
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |index| index + 1)
    }

    /// Exports columns `0..out.len()` of `row` into `out`, reusing retained
    /// entry capacities.
    ///
    /// Zero cells call [`Polynomial::set_zero`] to avoid unnecessary packed
    /// assignment overhead while preserving buffer capacity.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::Polynomial`] when widening an entry buffer fails.
    fn export_row_range_into(
        &self,
        row: usize,
        out: &mut [Polynomial<F>],
    ) -> Result<(), MatrixError> {
        debug_assert!(row < self.rows);
        debug_assert!(out.len() <= self.columns);
        let bytes = F::BYTES;
        let row_degree_base = row * self.columns;
        for (column, entry) in out.iter_mut().enumerate() {
            match self.degrees[row_degree_base + column] {
                None => entry.set_zero(),
                Some(degree) => {
                    let start = self.cell_start(row, column);
                    entry.assign_packed(&self.data[start..start + (degree + 1) * bytes])?;
                }
            }
        }
        Ok(())
    }

    fn degree(&self, row: usize, column: usize) -> Option<usize> {
        self.degrees[row * self.columns + column]
    }

    /// Returns the coefficient of `X^degree` in one cell; lanes beyond the
    /// column window are zero.
    fn coefficient(&self, row: usize, column: usize, degree: usize) -> Elem<F> {
        if degree >= self.col_widths[column] {
            return Elem::<F>::ZERO;
        }
        let start = self.cell_start(row, column) + degree * F::BYTES;
        F::decode(&self.data[start..start + F::BYTES])
    }

    /// Byte offset of the first lane of cell `(row, column)`.
    fn cell_start(&self, row: usize, column: usize) -> usize {
        (row * self.row_stride + self.col_offsets[column]) * F::BYTES
    }

    /// Resets the layout to `rows` rows of the per-column lane `widths` and
    /// zero-fills every buffer.
    fn layout(&mut self, rows: usize, widths: &mut Vec<usize>) -> Result<(), MatrixError> {
        let columns = widths.len();
        let mut offsets = mem::take(&mut self.col_offsets);
        let (stride, total) = match geometry::<F>(rows, widths, &mut offsets) {
            Ok(layout) => layout,
            Err(error) => {
                self.col_offsets = offsets;
                self.col_widths = mem::take(widths);
                self.rows = 0;
                self.columns = 0;
                self.row_stride = 0;
                return Err(error);
            }
        };
        let mut degrees = mem::take(&mut self.degrees);
        let prepared = reserve_exact(&mut degrees, rows * columns, None);
        self.degrees = degrees;
        if let Err(error) = prepared {
            self.col_offsets = offsets;
            self.col_widths = mem::take(widths);
            self.rows = 0;
            self.columns = 0;
            self.row_stride = 0;
            return Err(error);
        }

        if let Err(error) = reserve_zeroed(&mut self.data, total) {
            self.col_offsets = offsets;
            self.col_widths = mem::take(widths);
            self.rows = 0;
            self.columns = 0;
            self.row_stride = 0;
            return Err(error);
        }
        self.col_offsets = offsets;
        self.col_widths = mem::take(widths);
        self.row_stride = stride;
        self.rows = rows;
        self.columns = columns;
        Ok(())
    }

    /// Widens the columns whose shifted pivot row no longer fits.
    ///
    /// Row `pivot` of this slab is the pivot row and `shift` the pending
    /// update. Every overflow check runs before the layout changes. A column
    /// whose window is reached by the pivot lane `degree + shift` is widened
    /// to twice that lane count.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixError::Reduction`] carrying
    /// [`ReduceError::DegreeOverflow`] for an unrepresentable shifted
    /// degree, [`MatrixError::GeometryOverflow`] when a widened layout
    /// exceeds `usize`, and [`MatrixError::AllocationFailed`] when a buffer
    /// cannot be reserved. A failure leaves the layout unchanged.
    fn widen_pivot_row(&mut self, pivot: usize, shift: usize) -> Result<(), MatrixError> {
        let pivot_degrees = &self.degrees[pivot * self.columns..][..self.columns];
        let mut widths = mem::take(&mut self.col_widths);
        let grown = widen(&mut widths, pivot_degrees, shift);
        self.settle_widths(widths, grown)
    }

    /// Keeps the widened `widths` when `grown` reports a change, else restores
    /// them unchanged.
    fn settle_widths(
        &mut self,
        widths: Vec<usize>,
        grown: Result<bool, MatrixError>,
    ) -> Result<(), MatrixError> {
        match grown {
            Ok(true) => self.repitch(widths),
            Ok(false) => {
                self.col_widths = widths;
                Ok(())
            }
            Err(error) => {
                self.col_widths = widths;
                Err(error)
            }
        }
    }

    /// Moves every live cell into a layout with `widths` lanes per column.
    ///
    /// The cells move inside `data`: every window only widens, so a cell's new
    /// start is never below its old start. Cells move from the last to the
    /// first, each into a window whose tail has just been zeroed, which leaves
    /// every not-yet-moved cell untouched below it. The buffer grows in place
    /// and retains its capacity, so a warmed reduction repitches without
    /// allocating.
    fn repitch(&mut self, widths: Vec<usize>) -> Result<(), MatrixError> {
        let columns = widths.len();
        let mut offsets = mem::take(&mut self.offset_spare);
        let (stride, total) = match geometry::<F>(self.rows, &widths, &mut offsets) {
            Ok(layout) => layout,
            Err(error) => {
                self.offset_spare = offsets;
                self.col_widths = widths;
                return Err(error);
            }
        };
        if let Err(error) = grow_zeroed(&mut self.data, total) {
            self.offset_spare = offsets;
            self.col_widths = widths;
            return Err(error);
        }

        let bytes = F::BYTES;
        let old_stride = self.row_stride;
        for row in (0..self.rows).rev() {
            for column in (0..columns).rev() {
                let old_start = (row * old_stride + self.col_offsets[column]) * bytes;
                let new_start = (row * stride + offsets[column]) * bytes;
                let live =
                    self.degrees[row * columns + column].map_or(0, |degree| (degree + 1) * bytes);
                let new_width_bytes = widths[column] * bytes;
                let old_col_end = self
                    .col_offsets
                    .get(column + 1)
                    .copied()
                    .unwrap_or(old_stride);
                debug_assert!(live <= (old_col_end - self.col_offsets[column]) * bytes);
                debug_assert!(live <= new_width_bytes);
                debug_assert!(new_start >= old_start);
                debug_assert!(new_start + new_width_bytes <= total);
                if live > 0 && new_start != old_start {
                    self.data
                        .copy_within(old_start..old_start + live, new_start);
                }
                self.data[new_start + live..new_start + new_width_bytes].fill(0);
            }
        }
        self.offset_spare = mem::replace(&mut self.col_offsets, offsets);
        self.col_widths = widths;
        self.row_stride = stride;
        Ok(())
    }

    /// Applies `target += scale * X^shift * pivot` and refreshes the target
    /// degrees.
    ///
    /// The caller has already widened the layout for the shifted pivot row.
    fn update(&mut self, target: usize, pivot: usize, scale: Elem<F>, shift: usize) {
        if scale.is_zero() {
            return;
        }
        let bytes = F::BYTES;
        let row_bytes = self.row_stride * bytes;
        let (target_row, pivot_row) = if target < pivot {
            let (below, above) = self.data.split_at_mut(pivot * row_bytes);
            (
                &mut below[target * row_bytes..][..row_bytes],
                &above[..row_bytes],
            )
        } else {
            let (below, above) = self.data.split_at_mut(target * row_bytes);
            (
                &mut above[..row_bytes],
                &below[pivot * row_bytes..][..row_bytes],
            )
        };
        let shift_bytes = shift * bytes;
        let columns = self.columns;
        let pivot_degrees = &self.degrees[pivot * columns..pivot * columns + columns];

        let (Some(first), Some(last)) = (
            pivot_degrees.iter().position(Option::is_some),
            pivot_degrees.iter().rposition(Option::is_some),
        ) else {
            return;
        };
        let last_degree = pivot_degrees[last].expect("a live column has a degree");
        for (column, &maybe_degree) in pivot_degrees.iter().enumerate() {
            if let Some(pivot_degree) = maybe_degree {
                debug_assert!(
                    pivot_degree + shift < self.col_widths[column],
                    "pivot cell must be widened before shifted update"
                );
            }
        }
        // Every pivot lane beyond a live degree is strictly zero, and widening
        // keeps `degree + shift < col_widths[col]` for every live pivot column,
        // so one contiguous `mul_add` span crosses column boundaries without
        // corrupting neighboring columns and stops right at `last_degree` to
        // avoid scanning the trailing zero tail.
        let span_start = self.col_offsets[first] * bytes;
        let span_end = (self.col_offsets[last] + last_degree + 1) * bytes;
        mul_add(
            &mut target_row[span_start + shift_bytes..span_end + shift_bytes],
            scale,
            &pivot_row[span_start..span_end],
        );
        // Target lanes above both the old degree and the shifted pivot degree
        // stay zero, so the rescan starts at the greater of the two.
        for column in 0..columns {
            let Some(pivot_degree) = self.degrees[pivot * columns + column] else {
                continue;
            };
            let index = target * columns + column;
            let floor = pivot_degree + shift;
            let mut degree = self.degrees[index].map_or(floor, |old| old.max(floor));
            let cell = target * row_bytes + self.col_offsets[column] * bytes;
            loop {
                let start = cell + degree * bytes;
                if self.data[start..start + bytes]
                    .iter()
                    .any(|&byte| byte != 0)
                {
                    self.degrees[index] = Some(degree);
                    break;
                }
                if degree == 0 {
                    self.degrees[index] = None;
                    break;
                }
                degree -= 1;
            }
        }
    }
}

impl<F: FieldBuffer> Default for SlabData<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the layout of `rows` rows with per-column lane `widths`.
///
/// stride in lanes and the buffer byte length. Returns
/// [`MatrixError::AllocationFailed`] when `offsets` cannot be reserved for
/// one offset per column.
fn geometry<F: FieldBuffer>(
    rows: usize,
    widths: &[usize],
    offsets: &mut Vec<usize>,
) -> Result<(usize, usize), MatrixError> {
    offsets.clear();
    offsets
        .try_reserve_exact(widths.len())
        .map_err(|_| MatrixError::AllocationFailed {
            entries: widths.len(),
        })?;
    let mut stride = 0usize;
    for &width in widths {
        offsets.push(stride);
        stride = stride
            .checked_add(width)
            .ok_or(MatrixError::GeometryOverflow {
                context: "slab row stride",
            })?;
    }
    let row_bytes = stride
        .checked_mul(F::BYTES)
        .ok_or(MatrixError::GeometryOverflow {
            context: "slab row bytes",
        })?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or(MatrixError::GeometryOverflow {
            context: "slab byte length",
        })?;
    Ok((stride, total))
}

/// Clears `buffer`, then reserves and fills it with `count` copies of `value`.
fn reserve_exact<T: Clone>(buffer: &mut Vec<T>, count: usize, value: T) -> Result<(), MatrixError> {
    buffer.clear();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| MatrixError::AllocationFailed { entries: count })?;
    buffer.resize(count, value);
    Ok(())
}

/// Clears `buffer`, then reserves and zero-fills it with `count` bytes.
fn reserve_zeroed(buffer: &mut Vec<u8>, count: usize) -> Result<(), MatrixError> {
    reserve_exact(buffer, count, 0)
}

/// Grows `data` in place to `total` bytes with a zero tail, keeping its bytes.
fn grow_zeroed(data: &mut Vec<u8>, total: usize) -> Result<(), MatrixError> {
    if total > data.len() {
        data.try_reserve(total - data.len())
            .map_err(|_| MatrixError::AllocationFailed { entries: total })?;
        data.resize(total, 0);
    }
    Ok(())
}

/// Adds `shift` to a pivot degree, reporting an unrepresentable sum.
fn shifted_degree(degree: usize, shift: usize) -> Result<usize, MatrixError> {
    degree
        .checked_add(shift)
        .ok_or(MatrixError::from(ReduceError::DegreeOverflow {
            degree,
            shift,
        }))
}

/// Returns the width a column window takes when the shifted pivot lane
/// `degree + shift` reaches it; `None` when the window already fits.
///
/// # Errors
///
/// Returns [`MatrixError::Reduction`] carrying
/// [`ReduceError::DegreeOverflow`] for an unrepresentable shifted degree and
/// [`MatrixError::GeometryOverflow`] when the doubled width exceeds `usize`.
fn widened_width(width: usize, degree: usize, shift: usize) -> Result<Option<usize>, MatrixError> {
    let needed = shifted_degree(degree, shift)?;
    if needed < width {
        return Ok(None);
    }
    needed
        .checked_add(1)
        .and_then(|live| live.checked_mul(2))
        .map(Some)
        .ok_or(MatrixError::GeometryOverflow {
            context: "slab column width",
        })
}

/// Widens every column reached by the shifted pivot lanes.
///
/// Every column is checked before any width changes, so an error leaves
/// `widths` as passed in. Returns whether any width changed.
///
/// # Errors
///
/// Returns the errors of [`widened_width`].
fn widen(
    widths: &mut [usize],
    pivot_degrees: &[Option<usize>],
    shift: usize,
) -> Result<bool, MatrixError> {
    let mut grown = false;
    for (width, &degree) in widths.iter().zip(pivot_degrees) {
        if let Some(degree) = degree {
            grown |= widened_width(*width, degree, shift)?.is_some();
        }
    }
    if !grown {
        return Ok(false);
    }
    for (width, &degree) in widths.iter_mut().zip(pivot_degrees) {
        if let Some(degree) = degree
            && let Some(widened) = widened_width(*width, degree, shift)?
        {
            *width = widened;
        }
    }
    Ok(true)
}

/// Retained storage for repeated slab-backed reductions.
#[derive(Debug)]
pub struct SlabWorkspace<F: FieldBuffer> {
    scratch: WeakPopovScratch,
    basis: SlabData<F>,
    witness: SlabData<F>,
    row_leading: Vec<Option<PopovLeadingTerm>>,
    reduced_valid: bool,
    initial_min_width: usize,
}

impl<F: FieldBuffer> SlabWorkspace<F> {
    /// Constructs a workspace with tightly packed column windows.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[must_use]
    pub fn new() -> Self {
        Self::with_initial_width(0)
    }

    /// Constructs a workspace whose column windows hold at least
    /// `initial_min_width` lanes at load.
    ///
    /// A wider start delays the first repitch of a reduction.
    #[must_use]
    pub fn with_initial_width(initial_min_width: usize) -> Self {
        Self {
            scratch: WeakPopovScratch::new(),
            basis: SlabData::new(),
            witness: SlabData::new(),
            row_leading: Vec::new(),
            reduced_valid: false,
            initial_min_width,
        }
    }

    /// Returns the minimum lane width of a column window at load.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[must_use]
    pub fn initial_min_width(&self) -> usize {
        self.initial_min_width
    }

    /// Sets the minimum lane width of a column window at load.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    pub fn set_initial_min_width(&mut self, initial_min_width: usize) {
        self.initial_min_width = initial_min_width;
    }

    /// Returns the heap bytes retained across calls.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        fn slab<F: FieldBuffer>(slab: &SlabData<F>) -> usize {
            slab.data.capacity()
                + slab.degrees.capacity() * size_of::<Option<usize>>()
                + (slab.col_offsets.capacity()
                    + slab.col_widths.capacity()
                    + slab.offset_spare.capacity())
                    * size_of::<usize>()
        }
        self.scratch.retained_bytes()
            + self.row_leading.capacity() * size_of::<Option<PopovLeadingTerm>>()
            + slab(&self.basis)
            + slab(&self.witness)
    }

    /// Clears cached reduction validity and per-row leading terms while
    /// retaining allocated capacities.
    fn invalidate(&mut self) {
        self.reduced_valid = false;
        self.row_leading.clear();
    }

    /// Loads `matrix` and reduces it inside this workspace without modifying
    /// `matrix` or exporting rows.
    pub(crate) fn reduce_matrix(
        &mut self,
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) -> Result<(), MatrixError> {
        self.invalidate();
        check_shift_count(matrix, shifts)?;
        let (rows, _) = matrix.shape();
        if self.row_leading.capacity() < rows {
            self.row_leading
                .try_reserve_exact(rows)
                .map_err(|_| MatrixError::AllocationFailed { entries: rows })?;
        }
        let initial_min_width = self.initial_min_width;
        let Self {
            scratch,
            basis,
            row_leading,
            reduced_valid,
            ..
        } = self;
        basis.load_from_matrix(matrix, initial_min_width)?;
        reduce_owned_basis_scratch::<F, _>(&mut SlabBasis { slab: basis }, shifts, scratch)?;
        row_leading.resize(rows, None);
        for (column, &slot) in scratch.leading_rows.iter().enumerate() {
            let Some(row) = slot else {
                continue;
            };
            let degree = basis
                .degree(row, column)
                .expect("leading row entry must be nonzero");
            let shifted_degree = degree
                .checked_add(shifts[column])
                .expect("reduced leading term shifted degree must not overflow");
            row_leading[row] = Some(PopovLeadingTerm {
                degree,
                column,
                shifted_degree,
            });
        }
        *reduced_valid = true;
        Ok(())
    }

    pub(crate) fn reduced_shape(&self) -> (usize, usize) {
        if self.reduced_valid {
            (self.basis.rows, self.basis.columns)
        } else {
            (0, 0)
        }
    }

    pub(crate) fn row_leading_term(&self, row: usize) -> Option<PopovLeadingTerm> {
        if !self.reduced_valid {
            return None;
        }
        self.row_leading.get(row).copied().flatten()
    }

    pub(crate) fn leading_row_for_column(
        &self,
        column: usize,
    ) -> Option<(usize, PopovLeadingTerm)> {
        if !self.reduced_valid || column >= self.basis.columns {
            return None;
        }
        let row = (*self.scratch.leading_rows.get(column)?)?;
        let term = self.row_leading.get(row).copied().flatten()?;
        Some((row, term))
    }

    pub(crate) fn min_shifted_row(&self) -> Option<(usize, PopovLeadingTerm)> {
        if !self.reduced_valid {
            return None;
        }
        let mut best: Option<(usize, PopovLeadingTerm)> = None;
        for &slot in &self.scratch.leading_rows[..self.basis.columns] {
            let Some(row) = slot else {
                continue;
            };
            let Some(term) = self.row_leading[row] else {
                continue;
            };
            if best.is_none_or(|(_, current)| term.shifted_degree < current.shifted_degree) {
                best = Some((row, term));
            }
        }
        best
    }

    pub(crate) fn row_nonzero_len(&self, row: usize) -> Option<usize> {
        if !self.reduced_valid || row >= self.basis.rows {
            return None;
        }
        Some(self.basis.row_nonzero_len(row))
    }

    pub(crate) fn nonzero_row_count(&self) -> usize {
        if !self.reduced_valid {
            return 0;
        }
        self.scratch.leading_rows[..self.basis.columns]
            .iter()
            .filter(|slot| slot.is_some())
            .count()
    }

    pub(crate) fn export_row_into(
        &self,
        row: usize,
        out: &mut [Polynomial<F>],
    ) -> Result<(), MatrixError> {
        let (rows, columns) = self.reduced_shape();
        if !self.reduced_valid || row >= rows {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                column: 0,
                rows,
                columns,
            });
        }
        if out.len() != columns {
            return Err(MatrixError::DimensionMismatch {
                context: "slab row export length",
                expected: columns,
                found: out.len(),
            });
        }
        self.basis.export_row_range_into(row, out)
    }

    pub(crate) fn export_row_prefix_into(
        &self,
        row: usize,
        out: &mut [Polynomial<F>],
    ) -> Result<(), MatrixError> {
        let (rows, columns) = self.reduced_shape();
        if !self.reduced_valid || row >= rows {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                column: 0,
                rows,
                columns,
            });
        }
        if out.len() > columns {
            return Err(MatrixError::DimensionMismatch {
                context: "slab row prefix export length",
                expected: columns,
                found: out.len(),
            });
        }
        let required = self.basis.row_nonzero_len(row);
        if out.len() < required {
            return Err(MatrixError::DimensionMismatch {
                context: "slab row prefix export length",
                expected: required,
                found: out.len(),
            });
        }
        self.basis.export_row_range_into(row, out)
    }
}

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
impl<F: FieldBuffer> Default for SlabWorkspace<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Row access over one slab.
struct SlabBasis<'a, F: FieldBuffer> {
    slab: &'a mut SlabData<F>,
}

impl<F: FieldBuffer> WeakPopovBasis<F> for SlabBasis<'_, F> {
    type Error = MatrixError;

    fn row_count(&self) -> usize {
        self.slab.rows
    }

    fn column_count(&self, _row: usize) -> usize {
        self.slab.columns
    }

    fn degree(&self, row: usize, column: usize) -> Option<usize> {
        self.slab.degree(row, column)
    }

    fn coefficient(&self, row: usize, column: usize, degree: usize) -> Elem<F> {
        self.slab.coefficient(row, column, degree)
    }

    fn add_scaled_shifted_assign(
        &mut self,
        target: usize,
        pivot: usize,
        scale: Elem<F>,
        shift: usize,
        _shifts: &[usize],
    ) -> Result<(), Self::Error> {
        self.slab.widen_pivot_row(pivot, shift)?;
        self.slab.update(target, pivot, scale, shift);
        Ok(())
    }
}

/// Row access over a basis slab and its unimodular witness slab.
struct TrackedSlabBasis<'a, F: FieldBuffer> {
    basis: &'a mut SlabData<F>,
    witness: &'a mut SlabData<F>,
}

impl<F: FieldBuffer> WeakPopovBasis<F> for TrackedSlabBasis<'_, F> {
    type Error = MatrixError;

    fn row_count(&self) -> usize {
        self.basis.rows
    }

    fn column_count(&self, _row: usize) -> usize {
        self.basis.columns
    }

    fn degree(&self, row: usize, column: usize) -> Option<usize> {
        self.basis.degree(row, column)
    }

    fn coefficient(&self, row: usize, column: usize, degree: usize) -> Elem<F> {
        self.basis.coefficient(row, column, degree)
    }

    fn add_scaled_shifted_assign(
        &mut self,
        target: usize,
        pivot: usize,
        scale: Elem<F>,
        shift: usize,
        _shifts: &[usize],
    ) -> Result<(), Self::Error> {
        // The witness degrees are not bounded by the basis degrees, so the
        // witness widens for its own pivot row independently.
        self.basis.widen_pivot_row(pivot, shift)?;
        self.witness.widen_pivot_row(pivot, shift)?;
        self.witness.update(target, pivot, scale, shift);
        self.basis.update(target, pivot, scale, shift);
        Ok(())
    }
}

/// Checks that `shifts` holds exactly one entry per matrix column.
fn check_shift_count<F: FieldBuffer>(
    matrix: &PolynomialMatrix<F>,
    shifts: &[usize],
) -> Result<(), MatrixError> {
    let (_, columns) = matrix.shape();
    if shifts.len() != columns {
        return Err(MatrixError::ShiftCount {
            columns,
            shifts: shifts.len(),
        });
    }
    Ok(())
}

/// Reduces the rows to shifted weak Popov form through a fresh, tightly
/// packed slab.
///
/// A reduction failure leaves `matrix` unchanged; an allocation failure
/// while writing back into `matrix` may leave it partially exported.
///
/// # Errors
///
/// Returns [`MatrixError::ShiftCount`] when `shifts` does not hold exactly
/// one entry per column, [`MatrixError::Reduction`] when the reduction fails
/// validation or termination, [`MatrixError::GeometryOverflow`] when a slab
/// layout exceeds `usize`, and [`MatrixError::AllocationFailed`] or
/// [`MatrixError::Polynomial`] when a buffer cannot be reserved.
pub fn reduce_weak_popov_slab<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
) -> Result<(), MatrixError> {
    reduce_weak_popov_slab_with_initial_width(matrix, shifts, 0)
}

/// Reduces the rows to shifted weak Popov form through a workspace slab.
///
/// A workspace already sized for the matrix keeps its byte buffers across
/// calls; only a wider column window moves the cells inside the retained
/// buffer.
///
/// Clears any staged inspection state on `workspace` without populating
/// per-row leading terms; use [`crate::ReductionWorkspace::reduce_weak_popov`]
/// when inspecting leading terms or exporting individual rows.
///
/// A reduction failure leaves `matrix` unchanged; an allocation failure
/// while writing back into `matrix` may leave it partially exported.
///
/// # Errors
///
/// Returns the errors of [`PolynomialMatrix::reduce_weak_popov`].
pub fn reduce_weak_popov_slab_scratch<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
    workspace: &mut SlabWorkspace<F>,
) -> Result<(), MatrixError> {
    workspace.invalidate();
    check_shift_count(matrix, shifts)?;
    let initial_min_width = workspace.initial_min_width;
    let SlabWorkspace { scratch, basis, .. } = workspace;
    basis.load_from_matrix(matrix, initial_min_width)?;
    reduce_owned_basis_scratch::<F, _>(&mut SlabBasis { slab: basis }, shifts, scratch)?;
    basis.write_to_matrix(matrix)
}

/// Reduces through a fresh slab whose column windows hold at least
/// `initial_min_width` lanes.
///
/// A width of zero packs every column tightly, so the first degree growth of
/// a column repitches the slab; a wider start reserves headroom up front.
///
/// # Errors
///
/// Returns the errors of [`PolynomialMatrix::reduce_weak_popov`].
pub fn reduce_weak_popov_slab_with_initial_width<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
    initial_min_width: usize,
) -> Result<(), MatrixError> {
    reduce_weak_popov_slab_scratch(
        matrix,
        shifts,
        &mut SlabWorkspace::with_initial_width(initial_min_width),
    )
}

/// Reduces with a unimodular witness through a fresh, tightly packed slab
/// pair.
///
/// The returned matrix `U` satisfies `U * input = output`, where `output` is
/// the reduced matrix; only row additions are tracked. A reduction failure
/// leaves `matrix` unchanged; an allocation failure while writing back into
/// `matrix` may leave it partially exported.
///
/// # Errors
///
/// Returns the errors of [`PolynomialMatrix::reduce_weak_popov`].
pub fn reduce_weak_popov_tracked_slab<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
) -> Result<PolynomialMatrix<F>, MatrixError> {
    reduce_weak_popov_tracked_slab_with_initial_width(matrix, shifts, 0)
}

/// Reduces with a unimodular witness through workspace slabs.
///
/// The witness exports into a fresh matrix before `matrix` is written back.
/// A reduction failure leaves `matrix` unchanged; an allocation failure while
/// writing back into `matrix` may leave it partially exported.
///
/// # Errors
///
/// Returns the errors of [`PolynomialMatrix::reduce_weak_popov`].
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn reduce_weak_popov_tracked_slab_scratch<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
    workspace: &mut SlabWorkspace<F>,
) -> Result<PolynomialMatrix<F>, MatrixError> {
    reduce_weak_popov_tracked_slab_in(matrix, shifts, workspace)
}

/// Reduces with a unimodular witness through a fresh slab pair whose column
/// windows hold at least `initial_min_width` lanes.
///
/// The witness exports into a fresh matrix before `matrix` is written back.
/// A reduction failure leaves `matrix` unchanged; an allocation failure while
/// writing back into `matrix` may leave it partially exported.
///
/// # Errors
///
/// Returns the errors of [`PolynomialMatrix::reduce_weak_popov`].
pub fn reduce_weak_popov_tracked_slab_with_initial_width<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
    initial_min_width: usize,
) -> Result<PolynomialMatrix<F>, MatrixError> {
    reduce_weak_popov_tracked_slab_in(
        matrix,
        shifts,
        &mut SlabWorkspace::with_initial_width(initial_min_width),
    )
}

fn reduce_weak_popov_tracked_slab_in<F: FieldBuffer>(
    matrix: &mut PolynomialMatrix<F>,
    shifts: &[usize],
    workspace: &mut SlabWorkspace<F>,
) -> Result<PolynomialMatrix<F>, MatrixError> {
    workspace.invalidate();
    check_shift_count(matrix, shifts)?;
    let (rows, _) = matrix.shape();
    let mut transform = PolynomialMatrix::zeros(rows, rows)?;
    let initial_min_width = workspace.initial_min_width;
    let SlabWorkspace {
        scratch,
        basis,
        witness,
        ..
    } = workspace;
    basis.load_from_matrix(matrix, initial_min_width)?;
    witness.load_identity(rows, initial_min_width)?;
    reduce_owned_basis_scratch::<F, _>(&mut TrackedSlabBasis { basis, witness }, shifts, scratch)?;
    // The witness exports into the fresh transform before the basis writes
    // back, so a witness export failure leaves `matrix` untouched.
    witness.write_to_matrix(&mut transform)?;
    basis.write_to_matrix(matrix)?;
    Ok(transform)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::reference::reduce_weak_popov_owned_reference;
    use fgf::FiniteField;
    use fgf::binary::{Polynomial as BinaryPoly, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::{Goldilocks, Mersenne31};
    use poly_ring::poly::Polynomial;

    type Gf8B = FiniteField<2, 8, BinaryPoly<{ fgf::binary::AES }>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    fn assert_slab_padding_zeroed<F: FieldBuffer>(slab: &SlabData<F>) {
        let bytes = F::BYTES;
        assert_eq!(slab.data.len(), slab.rows * slab.row_stride * bytes);
        assert_eq!(slab.degrees.len(), slab.rows * slab.columns);
        for row in 0..slab.rows {
            for col in 0..slab.columns {
                let start = (row * slab.row_stride + slab.col_offsets[col]) * bytes;
                let width_bytes = slab.col_widths[col] * bytes;
                let live_bytes = match slab.degrees[row * slab.columns + col] {
                    None => 0,
                    Some(deg) => {
                        assert!(deg < slab.col_widths[col]);
                        let lead = start + deg * bytes;
                        assert!(
                            slab.data[lead..lead + bytes].iter().any(|&b| b != 0),
                            "recorded leading lane is zero at ({row}, {col}) deg {deg}"
                        );
                        (deg + 1) * bytes
                    }
                };
                assert!(
                    slab.data[start + live_bytes..start + width_bytes]
                        .iter()
                        .all(|&b| b == 0),
                    "nonzero padding byte beyond live degree at ({row}, {col})"
                );
            }
        }
    }

    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn sparse_random_matrix<F: FieldBuffer>(
        rows: usize,
        cols: usize,
        seed: &mut u64,
    ) -> PolynomialMatrix<F> {
        let mut entries = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                let r = next_u64(seed);
                // Force wide middle columns, empty holes, and short tails to
                // stress cross-column `mul_add` gap splitting and repitching.
                let len = if col == 1 && row == 0 {
                    40 + usize::try_from(r % 60).expect("mod 60 fits usize")
                } else if r.is_multiple_of(3) {
                    0
                } else if r.is_multiple_of(5) {
                    1 + usize::try_from(r % 4).expect("mod 4 fits usize")
                } else {
                    1 + usize::try_from(r % 24).expect("mod 24 fits usize")
                };
                let coeffs: Vec<Elem<F>> = (0..len)
                    .map(|_| {
                        let v = next_u64(seed);
                        F::decode(&v.to_le_bytes()[..F::BYTES])
                    })
                    .collect();
                entries.push(Polynomial::from_coefficients(&coeffs).unwrap());
            }
        }
        PolynomialMatrix::from_entries(rows, cols, entries).unwrap()
    }

    fn check_sparse_slab<F: FieldBuffer + PartialEq>(seed: &mut u64) {
        for initial_width in [0usize, 1, 8, 64] {
            for trial in 0..6usize {
                let rows = 3 + (trial % 3);
                let cols = 3 + ((trial / 2) % 4);
                let matrix = sparse_random_matrix::<F>(rows, cols, seed);
                let shifts: Vec<usize> = (0..cols)
                    .map(|_| usize::try_from(next_u64(seed) % 15).expect("mod 15 fits usize"))
                    .collect();

                let mut slab = SlabData::<F>::new();
                slab.load_from_matrix(&matrix, initial_width).unwrap();
                assert_slab_padding_zeroed(&slab);

                // Exercise widening + repitch + shifted cross-column updates
                // directly, verifying zero padding after every operation.
                slab.widen_pivot_row(0, 11).unwrap();
                assert_slab_padding_zeroed(&slab);
                slab.update(1, 0, Elem::<F>::ZERO, 11);
                assert_slab_padding_zeroed(&slab);
                let scale = {
                    let v = next_u64(seed);
                    F::decode(&v.to_le_bytes()[..F::BYTES])
                };
                slab.update(1, 0, scale, 11);
                assert_slab_padding_zeroed(&slab);
                slab.widen_pivot_row(2, 3).unwrap();
                assert_slab_padding_zeroed(&slab);
                slab.update(0, 2, scale, 3);
                assert_slab_padding_zeroed(&slab);

                // Verify full reduction matches owned reference and keeps exact
                // zero padding after every step.
                let mut reference = matrix.clone();
                reduce_weak_popov_owned_reference(&mut reference, &shifts).unwrap();
                let mut ws = SlabWorkspace::<F>::with_initial_width(initial_width);
                let mut candidate = matrix;
                reduce_weak_popov_slab_scratch(&mut candidate, &shifts, &mut ws).unwrap();
                assert_slab_padding_zeroed(&ws.basis);
                assert_eq!(candidate, reference);
            }
        }
    }

    #[test]
    fn slab_sparse_padding_invariants_hold_across_fields() {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        check_sparse_slab::<Gf8B>(&mut seed);
        check_sparse_slab::<Gf16>(&mut seed);
        check_sparse_slab::<Mersenne31>(&mut seed);
        check_sparse_slab::<Goldilocks>(&mut seed);
    }

    #[test]
    fn slab_layout_failure_resets_dimensions_cleanly() {
        let matrix = PolynomialMatrix::<Mersenne31>::identity(2).unwrap();
        let mut slab = SlabData::<Mersenne31>::new();
        slab.load_from_matrix(&matrix, 2).unwrap();
        let mut widths = alloc::vec![usize::MAX / Mersenne31::BYTES; 1];
        let err = slab.layout(1, &mut widths).unwrap_err();
        assert!(matches!(err, MatrixError::AllocationFailed { .. }));
        assert_eq!(slab.rows, 0);
        assert_eq!(slab.columns, 0);
        assert_eq!(slab.row_stride, 0);
        // Geometry error path resets dimensions too.
        slab.load_from_matrix(&matrix, 2).unwrap();
        let mut overflowing = alloc::vec![usize::MAX; 2];
        let geo_err = slab.layout(1, &mut overflowing).unwrap_err();
        assert!(matches!(geo_err, MatrixError::GeometryOverflow { .. }));
        assert_eq!(slab.rows, 0);
        assert_eq!(slab.columns, 0);
        assert_eq!(slab.row_stride, 0);
        // Subsequent valid load recovers cleanly.
        slab.load_from_matrix(&matrix, 0).unwrap();
        assert_slab_padding_zeroed(&slab);
    }

    #[test]
    fn tracked_reduction_invalidates_inspection_state() {
        let mut matrix = PolynomialMatrix::<Mersenne31>::identity(2).unwrap();
        let mut ws = SlabWorkspace::<Mersenne31>::new();
        ws.reduce_matrix(&matrix, &[0, 0]).unwrap();
        assert_eq!(ws.reduced_shape(), (2, 2));
        assert!(ws.min_shifted_row().is_some());
        assert_eq!(ws.nonzero_row_count(), 2);

        reduce_weak_popov_tracked_slab_in(&mut matrix, &[0, 0], &mut ws).unwrap();
        assert_eq!(ws.reduced_shape(), (0, 0));
        assert_eq!(ws.min_shifted_row(), None);
        assert_eq!(ws.row_leading_term(0), None);
        assert_eq!(ws.leading_row_for_column(0), None);
        assert_eq!(ws.row_nonzero_len(0), None);
        assert_eq!(ws.nonzero_row_count(), 0);
    }

    #[test]
    fn scratch_reduction_invalidates_inspection_state() {
        let mut matrix = PolynomialMatrix::<Mersenne31>::identity(2).unwrap();
        let mut ws = SlabWorkspace::<Mersenne31>::new();
        ws.reduce_matrix(&matrix, &[0, 0]).unwrap();
        assert_eq!(ws.reduced_shape(), (2, 2));
        assert!(ws.min_shifted_row().is_some());
        assert_eq!(ws.nonzero_row_count(), 2);

        reduce_weak_popov_slab_scratch(&mut matrix, &[0, 0], &mut ws).unwrap();
        assert_eq!(ws.reduced_shape(), (0, 0));
        assert_eq!(ws.min_shifted_row(), None);
        assert_eq!(ws.row_leading_term(0), None);
        assert_eq!(ws.leading_row_for_column(0), None);
        assert_eq!(ws.row_nonzero_len(0), None);
        assert_eq!(ws.nonzero_row_count(), 0);
    }
}
