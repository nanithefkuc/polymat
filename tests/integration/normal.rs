use crate::fields;

use fgf::FieldBuffer;
use fgf::prime::Mersenne31;
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;
#[cfg(feature = "internals")]
use polymat::internals::minor_gcd;

fn b(value: u8) -> fgf::Elem<Gf8B> {
    fgf::Elem::<Gf8B>::from_raw(value)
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
fn hermite_form_holds_witness_and_shape() {
    let input = mat!(Gf8B, 2, 3, [1 1], [1], [0 1], [1 0 1], [2], [1 1]);
    let hermite = input.hermite_form().unwrap();
    let product = mul(&hermite.witness, &input);
    assert_eq!(product, hermite.form);
    // Leftmost pivots increase; entries above pivots are degree-reduced.
    let (rows, columns) = hermite.form.shape();
    assert_eq!((rows, columns), (2, 3));
    let mut previous: Option<usize> = None;
    for row in 0..rows {
        let pivot =
            (0..columns).find(|&column| !hermite.form.entry(row, column).unwrap().is_zero());
        if let Some(pivot) = pivot {
            assert!(
                hermite
                    .form
                    .entry(row, pivot)
                    .unwrap()
                    .leading_coefficient()
                    == Some(b(1))
            );
            if let Some(last) = previous {
                assert!(pivot > last);
            }
            previous = Some(pivot);
            for upper in 0..row {
                let entry = hermite.form.entry(upper, pivot).unwrap();
                let pivot_entry = hermite.form.entry(row, pivot).unwrap();
                let below = entry.degree().unwrap_or(0) < pivot_entry.degree().unwrap_or(0)
                    || entry.is_zero();
                assert!(below);
            }
        }
    }
    // Rank-deficient input pads zero rows last.
    let dependent = mat!(Gf8B, 2, 2, [1 1], [1], [1 1], [1]);
    let hermite = dependent.hermite_form().unwrap();
    assert_eq!(mul(&hermite.witness, &dependent), hermite.form);
    assert!(
        hermite.form.entry(1, 0).unwrap().is_zero() && hermite.form.entry(1, 1).unwrap().is_zero()
    );
}

#[test]
fn smith_form_holds_divisibility_and_witnesses() {
    let input = mat!(Gf8B, 2, 2, [1 1], [0 1], [1], [1 0 1]);
    let smith = input.smith_form().unwrap();
    let product = mul(&mul(&smith.left, &input), &smith.right);
    assert_eq!(product, smith.form);
    // Diagonal, monic, divisibility d0 | d1.
    let off =
        smith.form.entry(0, 1).unwrap().is_zero() && smith.form.entry(1, 0).unwrap().is_zero();
    assert!(off);
    let first = smith.form.entry(0, 0).unwrap().clone();
    let second = smith.form.entry(1, 1).unwrap().clone();
    assert_eq!(first.leading_coefficient(), Some(b(1)));
    if !second.is_zero() {
        let (_, remainder) = second.div_rem(&first).unwrap();
        assert!(remainder.is_zero());
    }
    // Rectangular input keeps its shape.
    let wide = mat!(Gf8B, 2, 3, [1 1], [1], [0 1], [1], [2], [3 1]);
    let smith = wide.smith_form().unwrap();
    assert_eq!(smith.form.shape(), (2, 3));
    assert_eq!(mul(&mul(&smith.left, &wide), &smith.right), smith.form);
}

#[cfg(feature = "internals")]
#[test]
fn smith_minors_match_determinantal_divisors() {
    // Diagonal diag(x, x(1+x)): invariant factors x | x(1+x); 1-minors gcd
    // is x, 2-minors gcd is x^2(1+x).
    let input = mat!(Gf8B, 2, 2, [0 1], [], [], [0 1 1]);
    let smith = input.smith_form().unwrap();
    let first = smith.form.entry(0, 0).unwrap().clone();
    let second = smith.form.entry(1, 1).unwrap().clone();
    assert_eq!(minor_gcd(&input, 1).unwrap(), first.monic());
    let product = first.multiply(&second).unwrap().monic();
    assert_eq!(minor_gcd(&input, 2).unwrap(), product);
}

#[cfg(feature = "internals")]
#[test]
fn minor_gcd_oracle_lives_behind_internals() {
    // The determinantal-divisor check is an internal oracle: reachable via
    // the internals facade with the same values as the Smith factors.
    let input = mat!(Gf8B, 2, 2, [0 1], [], [], [0 1 1]);
    let smith = input.smith_form().unwrap();
    let first = smith.form.entry(0, 0).unwrap().clone();
    assert_eq!(minor_gcd(&input, 1).unwrap(), first.monic());
    assert!(minor_gcd(&input, 0).is_err());
    assert!(minor_gcd(&input, 3).is_err());
}

#[test]
fn hermite_euclidean_remainder_path_holds() {
    // Column entries sharing a non-trivial gcd force the Euclidean
    // remainder loop (not just exact elimination): gcd(x^2, 1+x) = 1.
    let input = mat!(Gf8B, 2, 2, [0 0 1], [1], [1 1], [0 1]);
    let hermite = input.hermite_form().unwrap();
    assert_eq!(mul(&hermite.witness, &input), hermite.form);
    assert!(hermite.form.entry(1, 0).unwrap().is_zero());
    // Odd-characteristic Hermite with a remainder step.
    let odd = mat!(Mersenne31, 2, 2, [0 0 1], [1], [1 1], [0 1]);
    let hermite = odd.hermite_form().unwrap();
    assert_eq!(mul(&hermite.witness, &odd), hermite.form);
    // Empty-column selection skips fully-zero columns.
    let sparse = mat!(Gf8B, 2, 3, [], [1 1], [1], [], [1], [0 1]);
    let hermite = sparse.hermite_form().unwrap();
    assert_eq!(mul(&hermite.witness, &sparse), hermite.form);
}

#[test]
fn error_arms_reject_bad_geometry() {
    use polymat::MatrixError;
    // Non-square and out-of-range queries report dimension errors.
    let error = PolynomialMatrix::<Gf8B>::zeros(2, 3)
        .unwrap()
        .determinant()
        .unwrap_err();
    assert_eq!(
        error,
        MatrixError::DimensionMismatch {
            context: "polynomial determinant shape",
            expected: 2,
            found: 3,
        }
    );
    let error = PolynomialMatrix::<Gf8B>::zeros(2, 3)
        .unwrap()
        .polynomial_inverse()
        .unwrap_err();
    assert_eq!(
        error,
        MatrixError::DimensionMismatch {
            context: "polynomial inverse shape",
            expected: 2,
            found: 3,
        }
    );
    #[cfg(feature = "internals")]
    {
        let tiny = mat!(Gf8B, 2, 2, [1], [], [], [1]);
        assert_eq!(
            minor_gcd(&tiny, 0).unwrap_err(),
            MatrixError::DimensionMismatch {
                context: "minor gcd size",
                expected: 1,
                found: 0,
            }
        );
        assert_eq!(
            minor_gcd(&tiny, 3).unwrap_err(),
            MatrixError::DimensionMismatch {
                context: "minor gcd size",
                expected: 2,
                found: 3,
            }
        );
    }
    // Smith on a zero matrix keeps zero witnesses consistent.
    let zero = PolynomialMatrix::<Gf8B>::zeros(2, 2).unwrap();
    let smith = zero.smith_form().unwrap();
    assert_eq!(smith.form, zero);
    // Smith repair path: pivot needs submatrix divisibility work.
    let repair = mat!(Gf8B, 2, 2, [0 1], [1], [1], [0 1]);
    let smith = repair.smith_form().unwrap();
    let product = mul(&mul(&smith.left, &repair), &smith.right);
    assert_eq!(product, smith.form);
    let first = smith.form.entry(0, 0).unwrap().clone();
    let second = smith.form.entry(1, 1).unwrap().clone();
    if !first.is_zero() && !second.is_zero() {
        let (_, remainder) = second.div_rem(&first).unwrap();
        assert!(remainder.is_zero());
    }
}

#[test]
fn smith_bezout_paths_reduce_pivot_degree() {
    // Pivot-row remainder: (0,1) = x+1 leaves remainder 1 under x^2,
    // forcing a column Bezout step that drops the pivot to degree 0.
    let row_case = mat!(Gf8B, 2, 2, [0 0 1], [1 1], [0 1], []);
    let smith = row_case.smith_form().unwrap();
    assert_eq!(mul(&mul(&smith.left, &row_case), &smith.right), smith.form);
    // Pivot-column remainder below: (1,0) = x^2+1 leaves remainder 1
    // under x, forcing a row Bezout step.
    let column_case = mat!(Gf8B, 2, 2, [0 1], [], [1 0 1], [0 1]);
    let smith = column_case.smith_form().unwrap();
    assert_eq!(
        mul(&mul(&smith.left, &column_case), &smith.right),
        smith.form
    );
    // Submatrix witness: pivot row and column clear, but (1,2) is not
    // divisible by the pivot, forcing the fold-in repair path.
    let witness_case = mat!(Gf8B, 3, 3, [0 1], [], [], [], [0 0 1], [1 0 1], [], [], [0 1]);
    let smith = witness_case.smith_form().unwrap();
    assert_eq!(
        mul(&mul(&smith.left, &witness_case), &smith.right),
        smith.form
    );
    let first = smith.form.entry(0, 0).unwrap().clone();
    let second = smith.form.entry(1, 1).unwrap().clone();
    if !first.is_zero() && !second.is_zero() {
        let (_, remainder) = second.div_rem(&first).unwrap();
        assert!(remainder.is_zero());
    }
}

#[test]
fn smith_bezout_witnesses_stay_unimodular() {
    // Regression: the Bezout second row once used -(p/g) and (e/g),
    // giving determinant (s*e + t*p)/g instead of one. On [[x, x+1],
    // [0, x]] the transformation changed the determinant; the diagonal
    // below is the true Smith form with unit witnesses.
    let input = mat!(Gf8B, 2, 2, [0 1], [1 1], [], [0 1]);
    let smith = input.smith_form().unwrap();
    assert_eq!(mul(&mul(&smith.left, &input), &smith.right), smith.form);
    let left_det = smith.left.determinant().unwrap();
    assert!(left_det.degree().is_none_or(|degree| degree == 0) && !left_det.is_zero());
    let right_det = smith.right.determinant().unwrap();
    assert!(right_det.degree().is_none_or(|degree| degree == 0) && !right_det.is_zero());
    // Determinant preserved up to units: det(input) = det(form)/det(U V).
    let input_det = input.determinant().unwrap();
    let form_det = smith.form.determinant().unwrap();
    let witness_det = left_det.multiply(&right_det).unwrap();
    let scaled = form_det.div_rem(&witness_det).unwrap();
    assert!(scaled.1.is_zero());
    assert_eq!(scaled.0.monic(), input_det.monic());
}

#[test]
fn smith_bezout_nonzero_a_cofactor_preserves_rank_and_unimodularity() {
    // Regression: when Bezout cofactor `a` is nonzero (e.g. `a = 1` in char 2),
    // adding into `other` instead of overwriting it gives determinant `1 + a`
    // and produces a singular witness / rank drop.
    let p_poly = poly!(Gf8B [1 0 1]); // x^2 + 1
    let p_plus_x = poly!(Gf8B [1 1 1]); // x^2 + x + 1
    let p_squared = p_poly.multiply(&p_poly).unwrap();
    let square = PolynomialMatrix::from_entries(
        2,
        2,
        vec![
            p_poly.clone(),
            p_plus_x.clone(),
            Polynomial::zero(),
            p_poly.clone(),
        ],
    )
    .unwrap();
    for matrix in [&square, &square.transposed().unwrap()] {
        let smith = matrix.smith_form().unwrap();
        assert_eq!(mul(&mul(&smith.left, matrix), &smith.right), smith.form);
        assert_eq!(smith.form.entry(0, 0).unwrap(), &poly!(Gf8B[1]));
        assert_eq!(smith.form.entry(1, 1).unwrap(), &p_squared);
        let left_det = smith.left.determinant().unwrap();
        let right_det = smith.right.determinant().unwrap();
        assert_eq!(left_det.degree(), Some(0));
        assert_eq!(right_det.degree(), Some(0));
    }

    // 1x2 and 2x1 binary counterexample: [[x^2, x^3 + x + 1]] has a = 1.
    let row_vec = mat!(Gf8B, 1, 2, [0 0 1], [1 1 0 1]);
    for matrix in [&row_vec, &row_vec.transposed().unwrap()] {
        let smith = matrix.smith_form().unwrap();
        assert_eq!(mul(&mul(&smith.left, matrix), &smith.right), smith.form);
        assert_eq!(smith.form.entry(0, 0).unwrap(), &poly!(Gf8B[1]));
        assert_eq!(smith.left.determinant().unwrap().degree(), Some(0));
        assert_eq!(smith.right.determinant().unwrap().degree(), Some(0));
    }

    // Odd-characteristic (Mersenne31) case with non-constant cofactor `a`:
    // [[x^3, x^5 + x^2 + x + 1]] leaves remainder x^2 + x + 1.
    let odd = mat!(Mersenne31, 1, 2, [0 0 0 1], [1 1 1 0 0 1]);
    for matrix in [&odd, &odd.transposed().unwrap()] {
        let smith = matrix.smith_form().unwrap();
        assert_eq!(mul(&mul(&smith.left, matrix), &smith.right), smith.form);
        assert_eq!(smith.form.entry(0, 0).unwrap(), &poly!(Mersenne31[1]));
        assert_eq!(smith.left.determinant().unwrap().degree(), Some(0));
        assert_eq!(smith.right.determinant().unwrap().degree(), Some(0));
    }
}

#[test]
fn polynomial_inverse_holds_both_orders() {
    // Unimodular [[1+x, x],[x, 1+x+x^2]]... use elementary [[1, x],[0, 1]] with inverse [[1, x],[0, 1]] in char 2.
    let unitriangular = mat!(Gf8B, 2, 2, [1], [0 1], [], [1]);
    let inverse = unitriangular
        .polynomial_inverse()
        .unwrap()
        .expect("unimodular");
    assert_eq!(
        mul(&unitriangular, &inverse),
        PolynomialMatrix::identity(2).unwrap()
    );
    assert_eq!(
        mul(&inverse, &unitriangular),
        PolynomialMatrix::identity(2).unwrap()
    );
    // Nonconstant determinant is not invertible.
    let nonunit = mat!(Gf8B, 2, 2, [0 1], [], [], [1]);
    assert_eq!(nonunit.polynomial_inverse().unwrap(), None);
    // Non-square rejected.
    assert!(
        PolynomialMatrix::<Gf8B>::zeros(2, 3)
            .unwrap()
            .polynomial_inverse()
            .is_err()
    );
}
