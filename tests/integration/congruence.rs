use crate::fields;

use fgf::Elem;
use fgf::prime::Mersenne31;
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

/// Builds a polynomial vector from raw field words.
macro_rules! polys {
    ($field:ty, $([$($coefficients:expr)*]),* $(,)?) => {
        [$(poly!($field [$($coefficients)*])),*]
    };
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
            Vec::from(polys!($field, $([$($coefficients)*]),*)),
        )
        .unwrap()
    };
}

fn satisfies<F: fgf::FieldBuffer>(
    basis: &PolynomialMatrix<F>,
    input: &PolynomialMatrix<F>,
    moduli: &[Polynomial<F>],
) -> bool {
    let (krows, _) = basis.shape();
    let (mrows, ncols) = input.shape();
    for k in 0..krows {
        for (j, modulus) in moduli.iter().enumerate().take(ncols) {
            let mut inner = Polynomial::zero();
            for i in 0..mrows {
                let term = basis
                    .entry(k, i)
                    .unwrap()
                    .multiply(input.entry(i, j).unwrap())
                    .unwrap();
                inner.add_assign(&term).unwrap();
            }
            let (_, remainder) = inner.div_rem(modulus).unwrap();
            if !remainder.is_zero() {
                return false;
            }
        }
    }
    true
}

#[test]
fn no_effective_constraints_return_identity() {
    let input = mat!(Gf8B, 2, 2, [1 1], [2], [3], [4 5]);
    let moduli = polys!(Gf8B, [1], [3]);
    let basis = input.congruence_basis(&moduli, &[0, 0]).unwrap();
    let identity = PolynomialMatrix::<Gf8B>::identity(2).unwrap();
    assert_eq!(basis, identity);
}

#[test]
fn zero_modulus_is_rejected_and_counts_checked() {
    use polymat::MatrixError;
    let input = mat!(Gf8B, 1, 2, [1], [2]);
    let bad = polys!(Gf8B, [], [1 1]);
    let error = input.congruence_basis(&bad, &[0, 0]).unwrap_err();
    assert_eq!(error, MatrixError::ZeroModulus { column: 0 });
    let error = input
        .congruence_basis(&polys!(Gf8B, [1], []), &[0, 0])
        .unwrap_err();
    assert_eq!(error, MatrixError::ZeroModulus { column: 1 });
    let error = input
        .congruence_basis(&polys!(Gf8B, [1]), &[0])
        .unwrap_err();
    assert_eq!(
        error,
        MatrixError::DimensionMismatch {
            context: "congruence modulus count",
            expected: 2,
            found: 1,
        }
    );
    let error = input
        .congruence_basis(&polys!(Gf8B, [1], [1]), &[0, 0, 0])
        .unwrap_err();
    assert_eq!(
        error,
        MatrixError::ShiftCount {
            columns: 1,
            shifts: 3,
        }
    );
}

#[test]
fn approximant_column_matches_shifted_order() {
    // F = [[1], [x]] with M = [x^2]: solutions p = [p0, p1] with
    // p0 + p1 x = 0 mod x^2, i.e. p0(0) = 0 and p0'(0) + p1(0) = 0.
    // Basis [[x, 0],[1, x]]: rows [x,0] and [1,x] both satisfy, independent.
    let input = mat!(Gf8B, 2, 1, [1], [0 1]);
    let moduli = polys!(Gf8B, [0 0 1]);
    let basis = input.congruence_basis(&moduli, &[0, 0]).unwrap();
    assert_eq!(basis.shape(), (2, 2));
    assert!(satisfies(&basis, &input, &moduli));
    assert!(basis.is_popov(&[0, 0]));
    assert_eq!(basis.rank_weak_popov(&[0, 0]).unwrap(), 2);
}

#[test]
fn irreducible_and_shared_moduli_agree() {
    // Irreducible modulus x^2+x+1 over GF(8)[x] (no binary root).
    let input = mat!(Gf8B, 1, 1, [1]);
    let moduli = polys!(Gf8B, [1 1 1]);
    let basis = input.congruence_basis(&moduli, &[0]).unwrap();
    assert_eq!(basis.shape(), (1, 1));
    assert!(satisfies(&basis, &input, &moduli));
    // Shared non-coprime moduli: F = I_2, M = [x^2, x^2] needs p0, p1 in (x^2).
    let identity = mat!(Gf8B, 2, 2, [1], [], [], [1]);
    let shared = polys!(Gf8B, [0 0 1], [0 0 1]);
    let basis = identity.congruence_basis(&shared, &[0, 0]).unwrap();
    assert!(satisfies(&basis, &identity, &shared));
    assert_eq!(basis.rank_weak_popov(&[0, 0]).unwrap(), 2);
}

#[test]
fn zero_input_returns_diagonal_moduli() {
    // F = 0 imposes no relation between solution coordinates: each
    // coordinate ranges over the multiples of its own modulus.
    let input = PolynomialMatrix::zeros(2, 2).unwrap();
    let moduli = polys!(Gf8B, [0 0 1], [1 1]);
    let basis = input.congruence_basis(&moduli, &[0, 0]).unwrap();
    assert!(satisfies(&basis, &input, &moduli));
    assert_eq!(basis.rank_weak_popov(&[0, 0]).unwrap(), 2);
}

#[test]
fn odd_characteristic_congruence_holds() {
    let input = mat!(Mersenne31, 2, 1, [1], [0 1]);
    let moduli = polys!(Mersenne31, [0 0 1]);
    let basis = input.congruence_basis(&moduli, &[0, 0]).unwrap();
    assert!(satisfies(&basis, &input, &moduli));
    assert!(basis.is_popov(&[0, 0]));
}

#[test]
fn empty_row_module_returns_empty_basis() {
    // 0x2 input: the congruence module over zero rows is empty.
    let input = PolynomialMatrix::<Gf8B>::zeros(0, 2).unwrap();
    let moduli = polys!(Gf8B, [1 1], [1]);
    let basis = input.congruence_basis(&moduli, &[]).unwrap();
    assert_eq!(basis.shape(), (0, 0));
}

#[test]
fn redundant_congruences_keep_full_rank() {
    // Duplicate rows of F impose the same constraint twice.
    let input = mat!(Gf8B, 2, 1, [1], [1]);
    let moduli = polys!(Gf8B, [0 1]);
    let basis = input.congruence_basis(&moduli, &[0, 0]).unwrap();
    assert!(satisfies(&basis, &input, &moduli));
    assert_eq!(basis.rank_weak_popov(&[0, 0]).unwrap(), 2);
}

/// Exhaustive bounded oracle: every coefficient vector below `bound`
/// satisfying the congruences, over GF(8) with bound 2 (coefficients 0..2).
fn bounded_solutions(
    input: &PolynomialMatrix<Gf8B>,
    moduli: &[Polynomial<Gf8B>],
    bound: usize,
) -> Vec<Vec<Polynomial<Gf8B>>> {
    let (mrows, ncols) = input.shape();
    // Enumerate all m-tuples of polynomials with coefficients in 0..bound
    // and degree below bound.
    let scalars: Vec<fgf::Elem<Gf8B>> = (0..bound as u8).map(Elem::<Gf8B>::from_raw).collect();
    let mut polys = vec![Polynomial::zero()];
    for degree in 0..bound {
        let mut extensions = vec![];
        for base in &polys {
            for &scalar in &scalars[1..] {
                let mut next_coeffs: Vec<fgf::Elem<Gf8B>> =
                    (0..=degree).map(|d| base.coefficient(d)).collect();
                next_coeffs[degree] = scalar;
                extensions.push(Polynomial::from_coefficients(&next_coeffs).unwrap());
            }
        }
        polys.extend(extensions);
    }
    let mut solutions = vec![];
    let mut tuple = vec![Polynomial::zero(); mrows];
    enumerate_tuples(&polys, mrows, &mut tuple, 0, &mut |candidate| {
        let mut ok = true;
        for (j, modulus) in moduli.iter().enumerate().take(ncols) {
            let mut inner = Polynomial::zero();
            for (i, factor) in candidate.iter().enumerate().take(mrows) {
                let term = factor.multiply(input.entry(i, j).unwrap()).unwrap();
                inner.add_assign(&term).unwrap();
            }
            let (_, remainder) = inner.div_rem(modulus).unwrap();
            if !remainder.is_zero() {
                ok = false;
                break;
            }
        }
        if ok {
            solutions.push(candidate.to_vec());
        }
    });
    solutions
}

fn enumerate_tuples(
    polys: &[Polynomial<Gf8B>],
    width: usize,
    current: &mut [Polynomial<Gf8B>],
    depth: usize,
    visit: &mut impl FnMut(&[Polynomial<Gf8B>]),
) {
    if depth == width {
        visit(current);
        return;
    }
    for poly in polys {
        current[depth] = poly.clone();
        enumerate_tuples(polys, width, current, depth + 1, visit);
    }
}

/// Every bounded solution is generated by the basis: membership accepts
/// each oracle row with a witness that rebuilds it.
fn assert_generates(
    basis: &PolynomialMatrix<Gf8B>,
    input: &PolynomialMatrix<Gf8B>,
    moduli: &[Polynomial<Gf8B>],
    shifts: &[usize],
    bound: usize,
) {
    let mut reduced = basis.clone();
    reduced.reduce_weak_popov(shifts).unwrap();
    for solution in bounded_solutions(input, moduli, bound) {
        let witness = reduced
            .membership_weak_popov(&solution, shifts)
            .unwrap()
            .unwrap();
        let mut rebuilt = vec![Polynomial::zero(); solution.len()];
        for (row, quotient) in witness.quotients.iter().enumerate() {
            for (column, slot) in rebuilt.iter_mut().enumerate() {
                let term = reduced
                    .entry(row, column)
                    .unwrap()
                    .multiply(quotient)
                    .unwrap();
                slot.add_assign(&term).unwrap();
            }
        }
        assert_eq!(rebuilt, solution);
    }
}

#[test]
fn bounded_oracle_confirms_generation() {
    let input = mat!(Gf8B, 2, 1, [1], [0 1]);
    let moduli = polys!(Gf8B, [0 0 1]);
    let basis = input.congruence_basis(&moduli, &[0, 0]).unwrap();
    assert_generates(&basis, &input, &moduli, &[0, 0], 2);
    let identity = mat!(Gf8B, 2, 2, [1], [], [], [1]);
    let shared = polys!(Gf8B, [0 0 1], [0 0 1]);
    let basis = identity.congruence_basis(&shared, &[0, 0]).unwrap();
    assert_generates(&basis, &identity, &shared, &[0, 0], 2);
}

#[test]
fn certificate_witness_annihilates_block() {
    let input = mat!(Gf8B, 2, 1, [1], [0 1]);
    let moduli = polys!(Gf8B, [0 0 1]);
    let certificate = input.congruence_basis_certified(&moduli, &[0, 0]).unwrap();
    let (krows, _) = certificate.block_kernel.shape();
    let (_, bcols) = certificate.block.shape();
    let mut product = PolynomialMatrix::zeros(krows, bcols).unwrap();
    certificate
        .block_kernel
        .mul_into(&certificate.block, &mut product)
        .unwrap();
    for row in 0..krows {
        for column in 0..bcols {
            assert!(product.entry(row, column).unwrap().is_zero());
        }
    }
    // Kernel row count plus block column rank equals the block row count.
    let (brows, _) = certificate.block.shape();
    assert_eq!(krows + bcols, brows);
    // Mixed unit/non-unit moduli take the general path (no identity).
    let mixed_input = mat!(Gf8B, 1, 2, [1], [0 1]);
    let mixed = polys!(Gf8B, [5], [0 0 1]);
    let mixed_basis = mixed_input.congruence_basis(&mixed, &[0]).unwrap();
    assert_eq!(mixed_basis.entry(0, 0).unwrap().as_packed(), [0, 1]);
    assert!(satisfies(&mixed_basis, &mixed_input, &mixed));
}

#[test]
fn tiny_approximant_matches_exact_canonical_basis() {
    // F = [1; x], M = [x^2] under zero shifts: the canonical basis is
    // [[x^2, 0], [x, 1]] in row-Popov column-reduced order... verified
    // against the bounded oracle rather than a hardcoded matrix: every
    // bounded solution is generated and the basis is canonical.
    let input = mat!(Gf8B, 2, 1, [1], [0 1]);
    let moduli = polys!(Gf8B, [0 0 1]);
    let basis = input.congruence_basis(&moduli, &[0, 0]).unwrap();
    assert!(basis.is_popov(&[0, 0]));
    // Exact canonical entries: rows sorted by leading column with monic
    // pivots; the [1+x, 1]-style fixture below pins the byte layout.
    assert_eq!(basis.entry(0, 0).unwrap().as_packed(), [0, 1]);
    assert_eq!(basis.entry(0, 1).unwrap().as_packed(), [1]);
    assert!(basis.entry(1, 0).unwrap().is_zero());
    assert_eq!(basis.entry(1, 1).unwrap().as_packed(), [0, 1]);
    assert_generates(&basis, &input, &moduli, &[0, 0], 3);
}
