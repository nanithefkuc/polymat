use crate::fields;

use fgf::prime::Mersenne31;
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::{MatrixError, PolynomialMatrix, ReductionWorkspace, ShiftPreparation};

fn p(value: u32) -> fgf::Elem<Mersenne31> {
    fgf::Elem::<Mersenne31>::from_raw(value)
}

/// Builds one polynomial from raw field words, low-to-high degree; an
/// empty list is the zero polynomial.
macro_rules! poly {
    ($field:ty [$($coefficients:expr)*]) => {{
        let coefficients: Vec<fgf::Elem<$field>> =
            vec![$(fgf::Elem::<$field>::from_raw($coefficients)),*];
        if coefficients.is_empty() {
            poly_ring::poly::Polynomial::zero()
        } else {
            poly_ring::poly::Polynomial::from_coefficients(&coefficients).unwrap()
        }
    }};
}

/// Builds a polynomial matrix from row-major raw field words.
macro_rules! mat {
    ($field:ty, $rows:expr, $columns:expr, $([$($coefficients:expr)*]),* $(,)?) => {
        polymat::PolynomialMatrix::from_entries(
            $rows,
            $columns,
            vec![$(poly!($field [$($coefficients)*])),*],
        )
        .unwrap()
    };
}

#[test]
fn construction_preserves_empty_shapes() {
    let empty_rows = PolynomialMatrix::<Gf8B>::zeros(0, 3).unwrap();
    assert_eq!(empty_rows.shape(), (0, 3));
    let empty_columns = PolynomialMatrix::<Gf8B>::zeros(2, 0).unwrap();
    assert_eq!(empty_columns.shape(), (2, 0));
    let mut reduced = empty_rows;
    reduced.reduce_weak_popov(&[0, 0, 0]).unwrap();
    assert_eq!(reduced.shape(), (0, 3));
}

#[test]
fn construction_rejects_entry_count_mismatch() {
    let entries = vec![Polynomial::<Gf8B>::zero()];
    let error = PolynomialMatrix::from_entries(2, 2, entries).unwrap_err();
    assert_eq!(
        error,
        MatrixError::DimensionMismatch {
            context: "polynomial matrix entries",
            expected: 4,
            found: 1,
        }
    );
    let error = PolynomialMatrix::<Gf8B>::from_entries(usize::MAX, 2, vec![]).unwrap_err();
    assert_eq!(
        error,
        MatrixError::GeometryOverflow {
            context: "polynomial matrix entries",
        }
    );
}

#[test]
fn transpose_exchanges_rows_and_columns() {
    let left = mat!(Gf8B, 2, 3, [1], [2 3], [4], [5 0 6], [], [7]);
    let transposed = left.transposed().unwrap();
    assert_eq!(transposed.shape(), (3, 2));
    assert_eq!(transposed.entry(0, 0).unwrap(), left.entry(0, 0).unwrap());
    assert_eq!(transposed.entry(2, 0).unwrap(), left.entry(0, 2).unwrap());
    assert_eq!(transposed.entry(0, 1).unwrap(), left.entry(1, 0).unwrap());
    assert_eq!(transposed.entry(2, 1).unwrap(), left.entry(1, 2).unwrap());
}

#[test]
fn add_and_subtract_are_inverse() {
    let left = mat!(Gf8B, 2, 2, [1 2], [3], [], [4 5 6]);
    let right = mat!(Gf8B, 2, 2, [7], [1 1], [2 2], [3]);
    let mut sum = PolynomialMatrix::zeros(9, 9).unwrap();
    left.add_into(&right, &mut sum).unwrap();
    assert_eq!(sum.shape(), (2, 2));
    let mut back = PolynomialMatrix::zeros(1, 1).unwrap();
    sum.sub_into(&right, &mut back).unwrap();
    assert_eq!(back, left);
}

#[test]
fn add_rejects_mismatched_shapes_without_mutation() {
    use MatrixError::{DimensionMismatch, GeometryOverflow};
    let left = PolynomialMatrix::<Gf8B>::zeros(2, 2).unwrap();
    let right = PolynomialMatrix::<Gf8B>::zeros(2, 3).unwrap();
    let mut out = mat!(Gf8B, 1, 1, [9 9]);
    let before = out.clone();
    // The first differing dimension is the column count.
    let error = left.add_into(&right, &mut out).unwrap_err();
    assert_eq!(
        error,
        DimensionMismatch {
            context: "polynomial matrix shape",
            expected: 2,
            found: 3,
        }
    );
    assert_eq!(out, before);
    assert!(left.mul_into(&right, &mut out).is_ok());
    // Inner-dimension mismatch reports the required inner size.
    let tall = PolynomialMatrix::<Gf8B>::zeros(3, 2).unwrap();
    let error = left.mul_into(&tall, &mut out).unwrap_err();
    assert_eq!(
        error,
        DimensionMismatch {
            context: "polynomial matrix inner dimension",
            expected: 2,
            found: 3,
        }
    );
    // An overflowing shape product stays a geometry error.
    let error = PolynomialMatrix::<Gf8B>::zeros(usize::MAX, 2).unwrap_err();
    assert_eq!(
        error,
        GeometryOverflow {
            context: "polynomial matrix entries",
        }
    );
}

#[test]
fn non_square_product_matches_independent_oracle() {
    // A = [[1+x, x^2],[2, 1]], B = [[1, x, 0],[3x, 1+x^2, 5]] over GF(8)[x].
    let left = mat!(Gf8B, 2, 2, [1 1], [0 0 1], [2], [1]);
    let right = mat!(Gf8B, 2, 3, [1], [0 1], [], [0 3], [1 0 1], [5]);
    let mut product = PolynomialMatrix::zeros(0, 0).unwrap();
    left.mul_into(&right, &mut product).unwrap();
    assert_eq!(product.shape(), (2, 3));
    // Independent oracle: expand each output as a coefficient sum.
    for row in 0..2 {
        for column in 0..3 {
            let mut expected = Polynomial::<Gf8B>::zero();
            for inner in 0..2 {
                let term = left
                    .entry(row, inner)
                    .unwrap()
                    .multiply(right.entry(inner, column).unwrap())
                    .unwrap();
                expected.add_assign(&term).unwrap();
            }
            assert_eq!(product.entry(row, column).unwrap(), &expected);
        }
    }
}

#[test]
fn truncated_product_and_order_zero_agree() {
    let left = mat!(Gf8B, 1, 2, [1 2 3], [4 5]);
    let right = mat!(Gf8B, 2, 1, [6 7], [1]);
    let mut full = PolynomialMatrix::zeros(0, 0).unwrap();
    left.mul_truncated_into(&right, usize::MAX, &mut full)
        .unwrap();
    let mut truncated = PolynomialMatrix::zeros(0, 0).unwrap();
    left.mul_truncated_into(&right, 2, &mut truncated).unwrap();
    let mut expected = full.entry(0, 0).unwrap().clone();
    expected.truncate(2);
    assert_eq!(truncated.entry(0, 0).unwrap(), &expected);
    let mut order_zero = PolynomialMatrix::zeros(0, 0).unwrap();
    left.mul_truncated_into(&right, 0, &mut order_zero).unwrap();
    assert!(order_zero.entry(0, 0).unwrap().is_zero());
}

#[test]
fn inner_dimension_zero_yields_zero_product() {
    let left = PolynomialMatrix::<Gf8B>::zeros(2, 0).unwrap();
    let right = PolynomialMatrix::<Gf8B>::zeros(0, 3).unwrap();
    let mut product = PolynomialMatrix::zeros(5, 5).unwrap();
    left.mul_into(&right, &mut product).unwrap();
    assert_eq!(product.shape(), (2, 3));
    for row in 0..2 {
        for column in 0..3 {
            assert!(product.entry(row, column).unwrap().is_zero());
        }
    }
}

#[test]
fn degree_zero_matrices_agree_with_field_arithmetic() {
    // Constants over Mersenne31: [[2,3],[5,7]] * [[11],[13]] = [[2*11+3*13],[5*11+7*13]].
    let left = mat!(Mersenne31, 2, 2, [2], [3], [5], [7]);
    let right = mat!(Mersenne31, 2, 1, [11], [13]);
    let mut product = PolynomialMatrix::zeros(0, 0).unwrap();
    left.mul_into(&right, &mut product).unwrap();
    let top = p(2).mul(p(11)).add(p(3).mul(p(13)));
    let bottom = p(5).mul(p(11)).add(p(7).mul(p(13)));
    assert_eq!(product.entry(0, 0).unwrap().coefficient(0), top);
    assert_eq!(product.entry(1, 0).unwrap().coefficient(0), bottom);
}

#[test]
fn evaluation_returns_row_major_field_elements() {
    let left = mat!(Mersenne31, 2, 2, [1 2], [3], [], [4 0 5]);
    let values = left.evaluate_to_vec(p(6)).unwrap();
    assert_eq!(values.len(), 4);
    assert_eq!(values[0], left.entry(0, 0).unwrap().evaluate(p(6)));
    assert_eq!(values[3], left.entry(1, 1).unwrap().evaluate(p(6)));
}

#[test]
fn owned_reduction_gives_distinct_leading_columns() {
    let basis = mat!(Gf8B, 2, 2, [1 1], [1], [1 0 1], [1 1]);
    let mut reduced = basis;
    reduced.reduce_weak_popov(&[0, 0]).unwrap();
    let mut columns = [false; 2];
    for row in 0..2 {
        let mut best: Option<(usize, usize)> = None;
        for column in 0..2 {
            if let Some(degree) = reduced.entry(row, column).unwrap().degree()
                && best.is_none_or(|(_, d)| degree > d)
            {
                best = Some((column, degree));
            }
        }
        if let Some((column, _)) = best {
            assert!(!columns[column]);
            columns[column] = true;
        }
    }
}

#[test]
fn signed_shifts_match_equivalent_nonnegative_shifts() {
    let entries = || {
        vec![
            poly!(Gf8B [1 1]),
            poly!(Gf8B[1]),
            poly!(Gf8B [1 0 1]),
            poly!(Gf8B [1 1]),
        ]
    };
    let mut signed = PolynomialMatrix::from_entries(2, 2, entries()).unwrap();
    let preparation = signed.reduce_weak_popov_signed(&[-1, 1]).unwrap();
    assert_eq!(preparation.shifts, vec![0, 2]);
    assert_eq!(preparation.offset, -1);
    let mut plain = PolynomialMatrix::from_entries(2, 2, entries()).unwrap();
    plain.reduce_weak_popov(&[0, 2]).unwrap();
    assert_eq!(signed, plain);
}

#[test]
fn extreme_signed_spans_are_checked() {
    let extreme = ShiftPreparation::from_signed(&[i64::MIN, 0]).unwrap();
    assert_eq!(extreme.offset, i64::MIN);
    assert_eq!(
        extreme.shifts,
        vec![0, usize::try_from(i64::MAX).unwrap() + 1]
    );
    let full = ShiftPreparation::from_signed(&[i64::MIN, i64::MAX]).unwrap();
    assert_eq!(full.offset, i64::MIN);
    assert_eq!(full.shifts, vec![0, usize::MAX]);
    let preparation = ShiftPreparation::from_signed(&[3, 5]).unwrap();
    assert_eq!(preparation.shifts, vec![0, 2]);
    assert_eq!(preparation.offset, 3);
}

#[test]
fn construction_normalizes_denormalized_entries() {
    let mut denormalized = poly!(Gf8B [1 2]);
    denormalized.resize_coefficients(4).unwrap();
    assert_eq!(denormalized.degree(), Some(3));
    let owned = PolynomialMatrix::from_entries(1, 1, vec![denormalized]).unwrap();
    assert_eq!(owned.entry(0, 0).unwrap().degree(), Some(1));
}

#[test]
fn owned_reduction_rejects_wide_shifts() {
    let mut basis = PolynomialMatrix::<Gf8B>::zeros(1, 2).unwrap();
    let error = basis.reduce_weak_popov(&[0]).unwrap_err();
    assert_eq!(
        error,
        MatrixError::ShiftCount {
            columns: 2,
            shifts: 1
        }
    );
    let preparation = ShiftPreparation::from_signed(&[]).unwrap();
    assert_eq!(preparation.shifts, vec![]);
    assert_eq!(preparation.offset, 0);
}

#[test]
fn identity_entry_accessors_and_error_display_hold() {
    let mut identity = PolynomialMatrix::<Gf8B>::identity(2).unwrap();
    assert_eq!(identity.shape(), (2, 2));
    assert!(identity.entry(0, 0).unwrap().is_one());
    assert!(identity.entry(0, 1).unwrap().is_zero());
    assert!(identity.entry(2, 0).is_none());
    identity.set_entry(0, 1, poly!(Gf8B [3 4])).unwrap();
    assert_eq!(identity.entry(0, 1).unwrap().degree(), Some(1));
    let error = identity.set_entry(2, 0, poly!(Gf8B[1])).unwrap_err();
    assert_eq!(
        error,
        MatrixError::IndexOutOfBounds {
            row: 2,
            column: 0,
            rows: 2,
            columns: 2,
        }
    );
    let display = format!("{identity:?}");
    assert!(display.contains("PolynomialMatrix"));
    let errors = [
        MatrixError::GeometryOverflow { context: "entries" },
        MatrixError::DimensionMismatch {
            context: "entries",
            expected: 4,
            found: 3,
        },
        MatrixError::IndexOutOfBounds {
            row: 2,
            column: 0,
            rows: 2,
            columns: 2,
        },
        MatrixError::ZeroModulus { column: 1 },
        MatrixError::EmptyInput { context: "series" },
        MatrixError::NotWeakPopov,
        MatrixError::AllocationFailed { entries: 3 },
        MatrixError::ShiftCount {
            columns: 2,
            shifts: 1,
        },
        MatrixError::ShiftSpan {
            minimum: -1,
            maximum: 2,
        },
    ];
    for error in errors {
        let text = format!("{error}");
        assert!(!text.is_empty());
        let debug = format!("{error:?}");
        assert!(!debug.is_empty());
    }
    let from_reduce: MatrixError = polymat::ReduceError::AllocationFailed { entries: 4 }.into();
    assert_eq!(
        from_reduce,
        MatrixError::Reduction(polymat::ReduceError::AllocationFailed { entries: 4 })
    );
    let from_degree: MatrixError = polymat::ReduceError::DegreeOverflow {
        degree: 1,
        shift: usize::MAX,
    }
    .into();
    assert_eq!(
        from_degree,
        MatrixError::Reduction(polymat::ReduceError::DegreeOverflow {
            degree: 1,
            shift: usize::MAX,
        })
    );
}

#[test]
fn into_entries_round_trips_shape_and_rows() {
    let entries = vec![
        poly!(Gf8B [1 1]),
        Polynomial::zero(),
        Polynomial::zero(),
        poly!(Gf8B[2]),
    ];
    let owned = PolynomialMatrix::from_entries(2, 2, entries.clone()).unwrap();
    let (shape, flat) = owned.into_entries();
    assert_eq!(shape, (2, 2));
    assert_eq!(flat, entries);
    let rebuilt = PolynomialMatrix::from_entries(shape.0, shape.1, flat).unwrap();
    assert_eq!(rebuilt.shape(), (2, 2));
    // Empty shapes preserve their row/column distinction.
    let (shape, flat) = PolynomialMatrix::<Gf8B>::zeros(2, 0)
        .unwrap()
        .into_entries();
    assert_eq!(shape, (2, 0));
    assert!(flat.is_empty());
    let (shape, flat) = PolynomialMatrix::<Gf8B>::zeros(0, 2)
        .unwrap()
        .into_entries();
    assert_eq!(shape, (0, 2));
    assert!(flat.is_empty());
}

#[test]
fn borrowed_row_slices_cover_bounds() {
    let owned = mat!(Gf8B, 2, 2, [1 1], [2], [3], [4 5]);
    let first = owned.row(0).unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].degree(), Some(1));
    assert_eq!(owned.row(1).unwrap()[1].degree(), Some(1));
    assert!(owned.row(2).is_none());
    assert!(
        PolynomialMatrix::<Gf8B>::zeros(1, 0)
            .unwrap()
            .row(0)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn signed_empty_slice_reduces_zero_column_shapes() {
    let mut empty = PolynomialMatrix::<Gf8B>::zeros(2, 0).unwrap();
    let preparation = empty.reduce_weak_popov_signed(&[]).unwrap();
    assert_eq!(preparation.shifts, vec![]);
    assert_eq!(preparation.offset, 0);
    assert_eq!(empty.shape(), (2, 0));
    let direct = ShiftPreparation::from_signed(&[]).unwrap();
    assert_eq!(direct.shifts, vec![]);
    assert_eq!(direct.offset, 0);
}

#[test]
fn single_row_reduction_checks_shifts_and_reports_overflow() {
    // One row has no pair of leading positions to collide, so reduction
    // only checks the shifted degrees; a zero entry carries no degree.
    let mut single = mat!(Gf8B, 1, 2, [1 1], []);
    single.reduce_weak_popov(&[0, usize::MAX]).unwrap();
    assert_eq!(
        single.row(0).unwrap(),
        alloc::vec![poly!(Gf8B [1 1]), Polynomial::zero()].as_slice()
    );
    let transform = single.reduce_weak_popov_tracked(&[0, usize::MAX]).unwrap();
    assert_eq!(transform.shape(), (1, 1));
    assert!(transform.entry(0, 0).unwrap().is_one());

    let error = single.reduce_weak_popov(&[usize::MAX, 0]).unwrap_err();
    assert_eq!(
        error,
        MatrixError::Reduction(polymat::ReduceError::DegreeOverflow {
            degree: 1,
            shift: usize::MAX,
        })
    );
    let error = single
        .reduce_weak_popov_tracked(&[usize::MAX, 0])
        .unwrap_err();
    assert_eq!(
        error,
        MatrixError::Reduction(polymat::ReduceError::DegreeOverflow {
            degree: 1,
            shift: usize::MAX,
        })
    );
    assert_eq!(
        single.row(0).unwrap(),
        alloc::vec![poly!(Gf8B [1 1]), Polynomial::zero()].as_slice()
    );
}

#[test]
fn reduction_workspace_and_in_place_entry_mutations_match_reference() {
    let mut workspace = ReductionWorkspace::<Gf8B>::default();
    assert_eq!(workspace.retained_bytes(), 0);
    let sized = ReductionWorkspace::<Gf8B>::with_initial_width(8);
    assert_eq!(sized.retained_bytes(), 0);

    let mut matrix = mat!(
        Gf8B,
        3,
        2,
        [1 0 1 1], [1],
        [1 1],    [2 1],
        [0 1],    [3]
    );
    let mut reference = matrix.clone();
    matrix
        .reduce_weak_popov_scratch(&[2, 0], &mut workspace)
        .unwrap();
    reference.reduce_weak_popov(&[2, 0]).unwrap();
    assert_eq!(matrix, reference);
    assert!(workspace.retained_bytes() > 0);

    // Reusing the workspace on an already-weak-Popov input preserves it.
    let before_bytes = workspace.retained_bytes();
    matrix
        .reduce_weak_popov_scratch(&[2, 0], &mut workspace)
        .unwrap();
    assert_eq!(matrix, reference);
    assert_eq!(workspace.retained_bytes(), before_bytes);

    // `assign_entry` and `clear_entries` preserve buffer capacity and bounds checks.
    let target = poly!(Gf8B [7 5 3]);
    let old_cap = matrix
        .entry(1, 1)
        .unwrap()
        .retained_capacity_bytes()
        .max(target.as_packed().len());
    matrix.assign_entry(1, 1, &target).unwrap();
    assert_eq!(matrix.entry(1, 1).unwrap(), &target);
    assert_eq!(
        matrix.assign_entry(3, 0, &target).unwrap_err(),
        MatrixError::IndexOutOfBounds {
            row: 3,
            column: 0,
            rows: 3,
            columns: 2,
        }
    );
    matrix.clear_entries();
    assert!(matrix.entry(1, 1).unwrap().is_zero());
    assert!(matrix.entry(1, 1).unwrap().retained_capacity_bytes() >= old_cap);

    // Odd-characteristic matrix reduction through workspace.
    let mut odd_ws = ReductionWorkspace::<Mersenne31>::new();
    let mut odd_mat = PolynomialMatrix::from_entries(
        2,
        2,
        vec![
            Polynomial::from_coefficients(&[p(3), p(2)]).unwrap(),
            Polynomial::from_coefficients(&[p(1)]).unwrap(),
            Polynomial::from_coefficients(&[p(5), p(1)]).unwrap(),
            Polynomial::from_coefficients(&[p(2)]).unwrap(),
        ],
    )
    .unwrap();
    let mut odd_ref = odd_mat.clone();
    odd_mat
        .reduce_weak_popov_scratch(&[0, 1], &mut odd_ws)
        .unwrap();
    odd_ref.reduce_weak_popov(&[0, 1]).unwrap();
    assert_eq!(odd_mat, odd_ref);

    assert_eq!(
        odd_mat
            .reduce_weak_popov_scratch(&[0], &mut odd_ws)
            .unwrap_err(),
        MatrixError::ShiftCount {
            columns: 2,
            shifts: 1,
        }
    );
}
extern crate alloc;
