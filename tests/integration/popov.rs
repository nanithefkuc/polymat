use crate::fields;

use fgf::FieldBuffer;
use fgf::prime::Mersenne31;
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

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

/// Builds a polynomial vector from raw field words.
macro_rules! polys {
    ($field:ty, $([$($coefficients:expr)*]),* $(,)?) => {
        [$(poly!($field [$($coefficients)*])),*]
    };
}

/// Builds a polynomial matrix from row-major raw field words.
macro_rules! mat {
    ($field:ty, $rows:expr, $columns:expr, $([$($coefficients:expr)*]),* $(,)?) => {
        polymat::PolynomialMatrix::from_entries(
            $rows,
            $columns,
            Vec::from(polys!($field, $([$($coefficients)*]),*)),
        )
        .unwrap()
    };
}

fn mul<F: FieldBuffer>(
    left: &PolynomialMatrix<F>,
    right: &PolynomialMatrix<F>,
) -> PolynomialMatrix<F> {
    let (rows, _) = left.shape();
    let (_, columns) = right.shape();
    let mut out = PolynomialMatrix::zeros(rows, columns).unwrap();
    left.mul_into(right, &mut out).unwrap();
    out
}

#[test]
fn validators_distinguish_three_forms() {
    // Weak but unordered: leading columns [1, 0].
    let mut unordered = mat!(Gf8B, 2, 2, [], [1], [1], []);
    assert!(unordered.is_weak_popov(&[0, 0]));
    assert!(!unordered.is_ordered_weak_popov(&[0, 0]));
    assert!(!unordered.is_popov(&[0, 0]));
    let permutation = unordered.order_weak_popov(&[0, 0]).unwrap();
    assert_eq!(permutation, vec![1, 0]);
    assert!(unordered.is_ordered_weak_popov(&[0, 0]));
    // Ordered but not canonical: pivot column 0 has an entry of equal degree.
    let mut unreduced = mat!(Gf8B, 2, 2, [1 1], [1], [2 2], [0 1]);
    unreduced.reduce_weak_popov(&[0, 0]).unwrap();
    unreduced.order_weak_popov(&[0, 0]).unwrap();
    assert!(unreduced.is_ordered_weak_popov(&[0, 0]));
    assert!(!unreduced.is_popov(&[0, 0]));
    // Duplicate leading columns are not weak.
    let duplicate = mat!(Gf8B, 2, 2, [1], [], [2], []);
    assert!(!duplicate.is_weak_popov(&[0, 0]));
    assert!(!duplicate.is_popov(&[1]));
}

#[test]
fn canonical_form_is_monic_and_column_reduced() {
    let mut basis = mat!(Gf8B, 2, 2, [2 2], [1], [3 0 3], [1 1]);
    basis.reduce_popov(&[0, 0]).unwrap();
    assert!(basis.is_popov(&[0, 0]));
    // Every pivot is monic.
    for row in 0..2 {
        let (column, _) = basis.pivot_profile(&[0, 0]).unwrap()[row].unwrap();
        assert_eq!(
            basis.entry(row, column).unwrap().leading_coefficient(),
            Some(fgf::Elem::<Gf8B>::from_raw(1))
        );
    }
}

#[test]
fn canonical_form_is_invariant_under_unimodular_change() {
    // Two generating sets for the same module: the second adds (1+x) times
    // row 0 to row 1 and swaps the rows.
    let first = mat!(Gf8B, 2, 2, [1 1], [1], [1 0 1], [1 1]);
    let scale = poly!(Gf8B [1 1]);
    let mut second_entries = vec![];
    for row in 0..2 {
        for column in 0..2 {
            second_entries.push(first.entry(row, column).unwrap().clone());
        }
    }
    // row1 += (1+x) * row0, then swap.
    for column in 0..2 {
        let mut updated = second_entries[2 + column].clone();
        let multiple = second_entries[column].multiply(&scale).unwrap();
        updated.add_assign(&multiple).unwrap();
        second_entries[2 + column] = updated;
    }
    second_entries.swap(0, 2);
    second_entries.swap(1, 3);
    let second = PolynomialMatrix::from_entries(2, 2, second_entries).unwrap();
    let mut canonical_first = first.clone();
    canonical_first.reduce_popov(&[0, 0]).unwrap();
    let mut canonical_second = second.clone();
    canonical_second.reduce_popov(&[0, 0]).unwrap();
    assert!(canonical_first.is_popov(&[0, 0]));
    assert!(canonical_second.is_popov(&[0, 0]));
    // Same nonzero rows after normalization.
    let first_rows: Vec<Vec<Polynomial<Gf8B>>> = (0..2)
        .map(|row| {
            (0..2)
                .map(|column| canonical_first.entry(row, column).unwrap().clone())
                .collect()
        })
        .collect();
    let second_rows: Vec<Vec<Polynomial<Gf8B>>> = (0..2)
        .map(|row| {
            (0..2)
                .map(|column| canonical_second.entry(row, column).unwrap().clone())
                .collect()
        })
        .collect();
    assert_eq!(first_rows, second_rows);
}

#[test]
fn canonical_form_is_invariant_full_rank_with_shifts() {
    // Full-rank 3x3 module where column reduction between two pivots runs:
    // row 2 carries an above-degree entry in pivot column 0 that the
    // shifted order (column 0 first) keeps reducible.
    let first = mat!(Gf8B, 3, 3, [1 1], [1], [], [0 1 1], [1 0 1], [1], [1 0 0 1], [2], [1 1]);
    let shifts = vec![2, 0, 1];
    let mut second = first.clone();
    // Unimodular change: row2 += x * row0; row1 += row0; then swap rows 0,1.
    let x = poly!(Gf8B [0 1]);
    for column in 0..3 {
        let mut updated = second.entry(2, column).unwrap().clone();
        let multiple = second.entry(0, column).unwrap().multiply(&x).unwrap();
        updated.add_assign(&multiple).unwrap();
        second.set_entry(2, column, updated).unwrap();
        let mut updated = second.entry(1, column).unwrap().clone();
        updated
            .add_assign(second.entry(0, column).unwrap())
            .unwrap();
        second.set_entry(1, column, updated).unwrap();
    }
    let row0: Vec<_> = (0..3)
        .map(|c| second.entry(0, c).unwrap().clone())
        .collect();
    let row1: Vec<_> = (0..3)
        .map(|c| second.entry(1, c).unwrap().clone())
        .collect();
    for (c, e) in row0.iter().enumerate() {
        second.set_entry(1, c, e.clone()).unwrap();
    }
    for (c, e) in row1.iter().enumerate() {
        second.set_entry(0, c, e.clone()).unwrap();
    }
    let mut canonical_first = first.clone();
    canonical_first.reduce_popov(&shifts).unwrap();
    let mut canonical_second = second.clone();
    canonical_second.reduce_popov(&shifts).unwrap();
    assert!(canonical_first.is_popov(&shifts));
    assert!(canonical_second.is_popov(&shifts));
    assert_eq!(canonical_first, canonical_second);
}

#[test]
fn tracked_canonical_preserves_transformation_identity() {
    let original = mat!(Gf8B, 2, 2, [1 1], [1], [1 0 1], [1 1]);
    let mut reduced = original.clone();
    let transform = reduced.reduce_popov_tracked(&[0, 0]).unwrap();
    assert!(reduced.is_popov(&[0, 0]));
    let product = mul(&transform, &original);
    assert_eq!(product, reduced);
    // Rank-deficient input keeps its shape with zero-row padding.
    let mut dependent = original.clone();
    dependent.reduce_popov(&[0, 0]).unwrap();
    assert_eq!(dependent.shape(), (2, 2));
    assert!(dependent.entry(1, 0).unwrap().is_zero());
    assert!(dependent.entry(1, 1).unwrap().is_zero());
}

#[test]
fn predictable_degree_bounds_combinations() {
    let mut basis = mat!(Gf8B, 2, 2, [1], [], [], [1 1]);
    basis.reduce_popov(&[0, 1]).unwrap();
    // Row degrees: row0 shifted 0, row1 shifted 1+1=2. Combination [x^2, x]
    // predicts max(0+2, 2+1) = 3.
    let combination = polys!(Gf8B, [0 0 1], [0 1]);
    assert_eq!(basis.predictable_degree(&[0, 1], &combination), Some(3));
    let zero_combination = polys!(Gf8B, [], []);
    assert_eq!(basis.predictable_degree(&[0, 1], &zero_combination), None);
}

#[test]
fn odd_characteristic_canonical_is_monic() {
    let mut basis = mat!(Mersenne31, 2, 2, [2 2], [1], [3 0 3], [1 1]);
    basis.reduce_popov(&[0, 0]).unwrap();
    assert!(basis.is_popov(&[0, 0]));
    for row in 0..2 {
        let (column, _) = basis.pivot_profile(&[0, 0]).unwrap()[row].unwrap();
        assert_eq!(
            basis.entry(row, column).unwrap().leading_coefficient(),
            Some(fgf::Elem::<Mersenne31>::from_raw(1))
        );
    }
}

#[test]
fn ordering_rejects_bad_shifts_and_zero_rows_sort_last() {
    let mut basis = mat!(Gf8B, 3, 2, [], [], [1], [], [], [1 1]);
    assert!(basis.order_weak_popov(&[0]).is_err());
    let permutation = basis.order_weak_popov(&[0, 0]).unwrap();
    assert_eq!(permutation, vec![1, 2, 0]);
    assert!(basis.is_ordered_weak_popov(&[0, 0]));
    // Nonzero row after a zero row is not ordered.
    let mut swapped = basis.clone();
    let first: Vec<_> = (0..2)
        .map(|c| swapped.entry(0, c).unwrap().clone())
        .collect();
    let last: Vec<_> = (0..2)
        .map(|c| swapped.entry(2, c).unwrap().clone())
        .collect();
    for (c, e) in first.iter().enumerate() {
        swapped.set_entry(2, c, e.clone()).unwrap();
    }
    for (c, e) in last.iter().enumerate() {
        swapped.set_entry(0, c, e.clone()).unwrap();
    }
    assert!(!swapped.is_ordered_weak_popov(&[0, 0]));
    assert!(!swapped.is_popov(&[0, 0]));
}

#[test]
fn validators_reject_nonmonic_and_unreduced_pivots() {
    // Non-monic pivot: ordered but not canonical.
    let mut basis = mat!(Gf8B, 2, 2, [2 2], [], [], [1]);
    basis.reduce_weak_popov(&[0, 0]).unwrap();
    basis.order_weak_popov(&[0, 0]).unwrap();
    assert!(basis.is_ordered_weak_popov(&[0, 0]));
    assert!(!basis.is_popov(&[0, 0]));
    // Pivot column with an entry above pivot degree is not canonical, yet
    // still ordered weak: under shifts [0, 10] row 1 leads in column 1
    // (shifted 0+10) while its column-0 entry (degree 5) exceeds the
    // column-0 pivot degree 1.
    let raw = mat!(Gf8B, 2, 2, [1 1], [], [0 0 0 0 0 1], [1]);
    assert!(raw.is_weak_popov(&[0, 10]));
    assert!(raw.is_ordered_weak_popov(&[0, 10]));
    assert!(!raw.is_popov(&[0, 10]));
}

#[test]
fn tracked_odd_characteristic_canonical_holds_identity() {
    // Exercises the tracked monic-scaling path (pivots 2, 3 need inverses)
    // and the tracked column-reduction witness update.
    let original = mat!(Mersenne31, 2, 2, [2 2], [1 0 1], [3 0 3], [1 1]);
    let mut reduced = original.clone();
    let transform = reduced.reduce_popov_tracked(&[0, 0]).unwrap();
    assert!(reduced.is_popov(&[0, 0]));
    let mut product = PolynomialMatrix::zeros(2, 2).unwrap();
    transform.mul_into(&original, &mut product).unwrap();
    assert_eq!(product, reduced);
}

#[test]
fn empty_and_zero_matrices_have_stable_forms() {
    let mut empty = PolynomialMatrix::<Gf8B>::zeros(0, 2).unwrap();
    empty.reduce_popov(&[0, 0]).unwrap();
    assert!(empty.is_popov(&[0, 0]));
    let mut zero = PolynomialMatrix::<Gf8B>::zeros(2, 2).unwrap();
    zero.reduce_popov(&[0, 0]).unwrap();
    assert!(zero.is_popov(&[0, 0]));
    assert_eq!(zero.pivot_profile(&[0, 0]).unwrap(), vec![None, None]);
}
