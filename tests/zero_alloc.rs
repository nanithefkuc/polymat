mod fields;

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use fgf::Elem;
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::{
    PolynomialMatrix, ReduceError, ReductionWorkspace, WeakPopovRow, WeakPopovScratch,
    weak_popov_scratch,
};

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

type E = Elem<Gf8B>;

struct FixedRow {
    columns: Vec<Vec<E>>,
    capacity: usize,
}

impl FixedRow {
    fn new(columns: &[&[u8]], capacity: usize) -> Self {
        let columns = columns
            .iter()
            .map(|column| {
                let mut buffer = Vec::with_capacity(capacity);
                buffer.extend(column.iter().map(|&value| Elem::<Gf8B>::from_raw(value)));
                buffer
            })
            .collect();
        Self { columns, capacity }
    }
}

impl WeakPopovRow<Gf8B> for FixedRow {
    type Error = ReduceError;

    fn column_count(&self) -> usize {
        self.columns.len()
    }

    fn degree(&self, column: usize) -> Option<usize> {
        self.columns.get(column).and_then(|polynomial| {
            polynomial
                .iter()
                .rposition(|coefficient| !coefficient.is_zero())
        })
    }

    fn coefficient(&self, column: usize, degree: usize) -> E {
        self.columns
            .get(column)
            .and_then(|polynomial| polynomial.get(degree))
            .copied()
            .unwrap_or(E::ZERO)
    }

    fn add_scaled_shifted_assign(
        &mut self,
        scale: E,
        pivot: &Self,
        shift: usize,
    ) -> Result<(), Self::Error> {
        for (target, source) in self.columns.iter_mut().zip(&pivot.columns) {
            let required = source.len() + shift;
            assert!(required <= self.capacity);
            if required > target.len() {
                target.resize(required, E::ZERO);
            }
            for (degree, &coefficient) in source.iter().enumerate() {
                let position = degree + shift;
                target[position] = target[position].add(scale.mul(coefficient));
            }
            while target
                .last()
                .is_some_and(|coefficient| coefficient.is_zero())
            {
                target.pop();
            }
        }
        Ok(())
    }
}

fn basis(first: &[&[u8]], second: &[&[u8]], capacity: usize) -> [FixedRow; 2] {
    [
        FixedRow::new(first, capacity),
        FixedRow::new(second, capacity),
    ]
}

#[test]
fn warmed_schedule_reduces_without_allocating() {
    let capacity = 4;
    let shifts = [0usize, 0usize];
    let mut scratch = WeakPopovScratch::new();

    let mut warm = basis(&[&[0, 1], &[1]], &[&[1], &[]], capacity);
    weak_popov_scratch::<Gf8B, _>(&mut warm, &shifts, &mut scratch).unwrap();
    let retained_capacity = scratch.capacity();
    let retained_bytes = scratch.retained_bytes();
    assert!(retained_capacity >= shifts.len());
    assert!(retained_bytes >= retained_capacity);

    let mut first = basis(&[&[0, 1], &[1]], &[&[1], &[]], capacity);
    let mut second = basis(&[&[1, 1], &[1]], &[&[0, 1], &[1]], capacity);

    let before = ALLOCATIONS.load(Ordering::SeqCst);
    weak_popov_scratch::<Gf8B, _>(black_box(&mut first), &shifts, &mut scratch).unwrap();
    weak_popov_scratch::<Gf8B, _>(black_box(&mut second), &shifts, &mut scratch).unwrap();
    let allocations = ALLOCATIONS.load(Ordering::SeqCst) - before;
    assert_eq!(scratch.capacity(), retained_capacity);
    assert_eq!(scratch.retained_bytes(), retained_bytes);

    assert_eq!(allocations, 0);

    // Steady-state zero-alloc check for ReductionWorkspace, reduce_weak_popov_scratch
    // (both unreduced and already-weak-Popov inputs), assign_entry, and clear_entries.
    let poly_from = |bytes: &[u8]| -> Polynomial<Gf8B> {
        let elems: Vec<_> = bytes.iter().map(|&v| Elem::<Gf8B>::from_raw(v)).collect();
        Polynomial::from_coefficients(&elems).unwrap()
    };
    let mut mat = PolynomialMatrix::<Gf8B>::zeros(3, 3).unwrap();
    for r in 0..3 {
        for c in 0..3 {
            mat.assign_entry(r, c, &poly_from(&[1, 1, 1, 1, 1, 1, 1, 1]))
                .unwrap();
        }
    }
    let mut mat_ws = ReductionWorkspace::<Gf8B>::with_initial_width(8);
    mat.reduce_weak_popov_scratch(&[1, 0, 0], &mut mat_ws)
        .unwrap();
    mat.clear_entries();
    let sample = [
        poly_from(&[1, 2, 1, 3]),
        poly_from(&[0, 1]),
        poly_from(&[4]),
        poly_from(&[2, 1, 1, 3]),
        poly_from(&[1, 1]),
        poly_from(&[2]),
        poly_from(&[5, 0, 2]),
        poly_from(&[0, 2]),
        poly_from(&[1, 1]),
    ];
    let mut expected = PolynomialMatrix::<Gf8B>::zeros(3, 3).unwrap();
    for (idx, p) in sample.iter().enumerate() {
        expected.assign_entry(idx / 3, idx % 3, p).unwrap();
    }
    expected.reduce_weak_popov(&[1, 0, 0]).unwrap();

    let mat_before = ALLOCATIONS.load(Ordering::SeqCst);
    mat.clear_entries();
    for (idx, p) in sample.iter().enumerate() {
        mat.assign_entry(idx / 3, idx % 3, p).unwrap();
    }
    mat.reduce_weak_popov_scratch(black_box(&[1, 0, 0]), black_box(&mut mat_ws))
        .unwrap();
    // Second call tests the already-weak-Popov fast input without allocating.
    mat.reduce_weak_popov_scratch(black_box(&[1, 0, 0]), black_box(&mut mat_ws))
        .unwrap();
    let mat_allocs = ALLOCATIONS.load(Ordering::SeqCst) - mat_before;
    assert_eq!(mat, expected);
    assert_eq!(mat_allocs, 0);

    // Steady-state zero-alloc check for staged workspace inspection, selective
    // row/prefix export, and `reduce_weak_popov_min_row_into`.
    let mut staged_input = PolynomialMatrix::<Gf8B>::zeros(3, 3).unwrap();
    for (idx, p) in sample.iter().enumerate() {
        staged_input.assign_entry(idx / 3, idx % 3, p).unwrap();
    }
    let mut trailing_zero_input = PolynomialMatrix::<Gf8B>::zeros(3, 3).unwrap();
    trailing_zero_input
        .assign_entry(0, 0, &poly_from(&[1, 2, 1]))
        .unwrap();
    trailing_zero_input
        .assign_entry(0, 1, &poly_from(&[3, 1]))
        .unwrap();
    trailing_zero_input
        .assign_entry(1, 0, &poly_from(&[2, 1]))
        .unwrap();
    let max_bytes = expected
        .row(0)
        .unwrap()
        .iter()
        .chain(expected.row(1).unwrap())
        .chain(expected.row(2).unwrap())
        .map(|p| p.as_packed().len())
        .max()
        .unwrap_or(0)
        .max(8);
    let mut row_out: Vec<Polynomial<Gf8B>> = (0..3)
        .map(|_| Polynomial::from_packed(vec![1; max_bytes]).unwrap())
        .collect();
    let mut prefix_out: Vec<Polynomial<Gf8B>> = (0..2)
        .map(|_| Polynomial::from_packed(vec![1; max_bytes]).unwrap())
        .collect();

    // Warm workspace and output buffers.
    mat_ws
        .reduce_weak_popov(&staged_input, &[1, 0, 0])
        .unwrap();
    let (min_row, min_term) = mat_ws.min_shifted_row().unwrap();
    mat_ws.export_row_into(min_row, &mut row_out).unwrap();
    let expected_row = expected.row(min_row).unwrap().to_vec();
    assert_eq!(row_out, expected_row);

    mat_ws
        .reduce_weak_popov(&trailing_zero_input, &[0, 0, 0])
        .unwrap();
    let (prefix_row, _) = mat_ws.min_shifted_row().unwrap();
    let prefix_len = mat_ws.row_nonzero_len(prefix_row).unwrap();
    assert!(prefix_len <= prefix_out.len());
    mat_ws
        .export_row_prefix_into(prefix_row, &mut prefix_out)
        .unwrap();

    let staged_before = ALLOCATIONS.load(Ordering::SeqCst);
    mat_ws
        .reduce_weak_popov(black_box(&staged_input), black_box(&[1, 0, 0]))
        .unwrap();
    let (measured_row, measured_term) = mat_ws.min_shifted_row().unwrap();
    mat_ws
        .export_row_into(measured_row, black_box(&mut row_out))
        .unwrap();
    let wrapper_term = staged_input
        .reduce_weak_popov_min_row_into(
            black_box(&[1, 0, 0]),
            black_box(&mut mat_ws),
            black_box(&mut row_out),
        )
        .unwrap();
    mat_ws
        .reduce_weak_popov(black_box(&trailing_zero_input), black_box(&[0, 0, 0]))
        .unwrap();
    let measured_prefix_row = mat_ws.min_shifted_row().unwrap().0;
    mat_ws
        .export_row_prefix_into(measured_prefix_row, black_box(&mut prefix_out))
        .unwrap();
    let staged_allocs = ALLOCATIONS.load(Ordering::SeqCst) - staged_before;

    assert_eq!((measured_row, measured_term), (min_row, min_term));
    assert_eq!(wrapper_term, Some(min_term));
    assert_eq!(row_out, expected_row);
    assert_eq!(staged_allocs, 0);
}
