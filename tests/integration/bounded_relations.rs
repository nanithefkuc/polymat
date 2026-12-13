use std::collections::BTreeSet;

use fgf::prime::Residue;
use fgf::{Elem, FiniteField};
use poly_ring::poly::{Polynomial, truncated_eea};
use polymat::{InterpolationConstraint, MatrixError, PolynomialMatrix};

type F = FiniteField<3, 1, Residue>;
type Poly = Polynomial<F>;
type Matrix = PolynomialMatrix<F>;

const PRIME: u64 = 3;

fn poly(coefficients: &[u64]) -> Poly {
    let coefficients: Vec<_> = coefficients
        .iter()
        .copied()
        .map(Elem::<F>::from_raw)
        .collect();
    Poly::from_coefficients(&coefficients).unwrap()
}

fn digits<const N: usize>(mut key: u64) -> [u64; N] {
    core::array::from_fn(|_| {
        let digit = key % PRIME;
        key /= PRIME;
        digit
    })
}

fn coefficient(left: &[u64], right: &[u64], degree: usize) -> u64 {
    (0..=degree)
        .map(|i| left.get(i).unwrap_or(&0) * right.get(degree - i).unwrap_or(&0))
        .sum::<u64>()
        % PRIME
}

#[test]
fn simultaneous_pade_rejects_a_denominator_above_the_bound() {
    // At coefficient x² the two series force both coefficients of a + bx to zero.
    let series = [poly(&[0, 1]), poly(&[0, 0, 1])];
    assert!(Matrix::simultaneous_pade(&series, 3, 1).unwrap().is_none());
}

#[test]
fn simultaneous_pade_matches_exhaustive_denominator_search() {
    for order in 0_usize..=3 {
        let series_count = PRIME.pow(u32::try_from(order).unwrap());
        for first in 0..series_count {
            for second in 0..series_count {
                let inputs = [digits::<3>(first), digits::<3>(second)];
                let series = inputs.map(|input| poly(&input));
                for degree in 0..=order + 1 {
                    let bound = order.saturating_sub(degree);
                    let denominator_count = PRIME.pow(u32::try_from(degree + 1).unwrap());
                    // A denominator is feasible exactly when each high residual coefficient vanishes.
                    let feasible = (1..denominator_count).any(|key| {
                        let denominator = digits::<5>(key);
                        inputs.iter().all(|input| {
                            (bound..order).all(|j| coefficient(input, &denominator, j) == 0)
                        })
                    });
                    let relations = Matrix::simultaneous_pade(&series, order, degree).unwrap();
                    assert_eq!(
                        relations.is_some(),
                        feasible,
                        "{inputs:?}, order={order}, degree={degree}"
                    );
                    if let Some(relations) = relations {
                        assert_eq!(relations.len(), inputs.len());
                        let denominator = &relations[0].denominator;
                        assert!(denominator.degree().is_some_and(|d| d <= degree));
                        let denominator_digits: Vec<_> =
                            denominator.coefficients().map(Elem::to_raw).collect();
                        for (input, relation) in inputs.iter().zip(&relations) {
                            assert_eq!(&relation.denominator, denominator);
                            assert!(relation.numerator.degree().is_none_or(|d| d < bound));
                            for j in 0..order {
                                assert_eq!(
                                    relation.numerator.coefficient(j).to_raw(),
                                    coefficient(input, &denominator_digits, j),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn simultaneous_pade_zero_numerator_uses_the_common_valuation() {
    let series = [poly(&[0, 0, 1]), poly(&[0, 2]), poly(&[0, 0, 0, 0, 0, 1])];
    for degree in [4, usize::MAX] {
        let relations = Matrix::simultaneous_pade(&series, 4, degree)
            .unwrap()
            .unwrap();
        for relation in relations {
            assert!(relation.numerator.is_zero());
            assert_eq!(relation.denominator, poly(&[0, 0, 0, 1]));
        }
    }
    let relations = Matrix::simultaneous_pade(&series[2..], 4, 4)
        .unwrap()
        .unwrap();
    assert!(relations[0].numerator.is_zero());
    assert!(relations[0].denominator.is_one());
    assert!(matches!(
        Matrix::simultaneous_pade(&[poly(&[1])], usize::MAX, usize::MAX),
        Err(MatrixError::GeometryOverflow { .. }),
    ));
    let capacity = isize::MAX as usize;
    assert!(matches!(
        Matrix::simultaneous_pade(&[poly(&[1])], capacity, capacity),
        Err(MatrixError::AllocationFailed { .. }),
    ));
}

#[test]
fn unique_scalar_pade_relation_agrees_with_truncated_euclid() {
    // The two high-coefficient equations on the denominator have rank two.
    // Their solution line is spanned by 1 + x, so only field-unit scaling is free.
    let series = poly(&[1, 1, 2, 1]);
    let modulus = poly(&[0, 0, 0, 0, 1]);
    let eea = truncated_eea(&modulus, &series, 2).unwrap();
    let relation = Matrix::pade_relation(&series, 4, 2).unwrap();
    assert_eq!(relation.denominator.monic(), poly(&[1, 1]));
    assert_eq!(
        relation.numerator.multiply(&eea.b_cofactor).unwrap(),
        eea.remainder.multiply(&relation.denominator).unwrap(),
    );
}

// Column-major input fixture; candidate and output rows have degree below two.
const COLUMNS: [[[u64; 2]; 2]; 2] = [[[1, 1], [2, 1]], [[0, 1], [1, 0]]];

fn input_matrix() -> Matrix {
    Matrix::from_entries(
        2,
        2,
        (0..2)
            .flat_map(|row| COLUMNS.iter().map(move |column| poly(&column[row])))
            .collect(),
    )
    .unwrap()
}

fn row_residual(row: &[u64; 4], column: &[[u64; 2]; 2]) -> [u64; 3] {
    core::array::from_fn(|j| {
        (coefficient(&row[..2], &column[0], j) + coefficient(&row[2..], &column[1], j)) % PRIME
    })
}

fn bounded_rows() -> impl Iterator<Item = [u64; 4]> {
    (0..PRIME.pow(4)).map(digits::<4>)
}

fn verify_bounded_module(basis: &Matrix, accepts: impl Fn(&[u64; 4]) -> bool) {
    assert_eq!(basis.shape(), (2, 2));
    assert!(basis.is_popov(&[0, 0]));
    let entries = core::array::from_fn::<_, 2, _>(|column| {
        core::array::from_fn::<_, 2, _>(|row| {
            basis
                .entry(row, column)
                .unwrap()
                .coefficients()
                .map(Elem::to_raw)
                .collect::<Vec<_>>()
        })
    });
    let count = entries.iter().flatten().map(Vec::len).max().unwrap() + 1;
    let mut actual = BTreeSet::new();
    // Unshifted predictable degree means every in-bound vector has multipliers of degree < 2.
    for multiplier in bounded_rows() {
        let value = |column: usize, j| {
            (coefficient(&multiplier[..2], &entries[column][0], j)
                + coefficient(&multiplier[2..], &entries[column][1], j))
                % PRIME
        };
        if (0..2).all(|column| (2..count).all(|j| value(column, j) == 0)) {
            actual.insert(core::array::from_fn(|i| value(i / 2, i % 2)));
        }
    }
    let expected = bounded_rows().filter(accepts).collect::<BTreeSet<_>>();
    assert_eq!(actual, expected);
}

#[test]
fn scalar_approximants_generate_the_exact_bounded_solution_space() {
    let basis = input_matrix().approximant_basis(&[2, 1], &[0, 0]).unwrap();
    verify_bounded_module(&basis.basis, |row| {
        let [a, b, _] = row_residual(row, &COLUMNS[0]);
        a == 0 && b == 0 && row_residual(row, &COLUMNS[1])[0] == 0
    });
}

#[test]
fn scalar_interpolation_generates_the_exact_bounded_solution_space() {
    let one = Elem::<F>::ONE;
    let two = Elem::<F>::from_raw(2);
    let constraints = [
        InterpolationConstraint::new(one, 0, 2),
        InterpolationConstraint::new(two, 1, 1),
        InterpolationConstraint::new(one, 0, 1),
    ];
    let basis = input_matrix()
        .interpolation_basis(&constraints, &[0, 0])
        .unwrap();
    verify_bounded_module(&basis.basis, |row| {
        let [a, b, c] = row_residual(row, &COLUMNS[0]);
        let [u, v, w] = row_residual(row, &COLUMNS[1]);
        (a + b + c).is_multiple_of(PRIME)
            && (b + 2 * c).is_multiple_of(PRIME)
            && (u + 2 * v + w).is_multiple_of(PRIME)
    });
}
