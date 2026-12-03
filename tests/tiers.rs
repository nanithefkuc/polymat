//! Packed-span tier runs for polymat's polynomial operations.
//!
//! Every fixture keeps live packed spans of at least 32 bytes — degree 32 or
//! more over `GF(2^8)`, degree 16 or more over `GF(2^16)`, degree 8 or more
//! over `Mersenne31` — so a forced-tier run (`SIMD_BACKEND=<tier>` with
//! `just test-tiers-strict`) reaches `fgf`'s packed SIMD kernels through
//! `poly-ring` on long spans.

mod common;
mod fields;

#[cfg(feature = "simd")]
use fgf::Backend;
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldBuffer, FiniteField};
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

type B = Elem<Gf8B>;
type W = Elem<Gf16>;
type P = Elem<Mersenne31>;

/// GF(2^16) as the quadratic extension of the Rijndael base field.
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

fn b(value: u8) -> B {
    Elem::<Gf8B>::from_raw(value)
}

fn w(value: u16) -> W {
    Elem::<Gf16>::from_raw(value)
}

fn p(value: u32) -> P {
    Elem::<Mersenne31>::from_raw(value)
}

/// A degree-`degree` polynomial over `GF(2^8)`; every coefficient is nonzero.
fn span_b(degree: usize) -> Polynomial<Gf8B> {
    let coefficients: alloc::vec::Vec<B> = (0..=degree).map(|i| b(i as u8 | 1)).collect();
    Polynomial::from_coefficients(&coefficients).unwrap()
}

/// A degree-`degree` polynomial over `GF(2^16)`; every coefficient is nonzero.
fn span_w(degree: usize) -> Polynomial<Gf16> {
    let coefficients: alloc::vec::Vec<W> = (0..=degree).map(|i| w(i as u16 | 1)).collect();
    Polynomial::from_coefficients(&coefficients).unwrap()
}

/// A degree-`degree` polynomial over `Mersenne31`; every coefficient is
/// nonzero and below the modulus.
fn span_p(degree: usize) -> Polynomial<Mersenne31> {
    let coefficients: alloc::vec::Vec<P> = (0..=degree).map(|i| p(i as u32 * 2 + 1)).collect();
    Polynomial::from_coefficients(&coefficients).unwrap()
}

fn matrix<F: FieldBuffer>(
    rows: usize,
    columns: usize,
    entries: alloc::vec::Vec<Polynomial<F>>,
) -> PolynomialMatrix<F> {
    PolynomialMatrix::from_entries(rows, columns, entries).unwrap()
}

/// Returns the leading column of one row under zero shifts, using the
/// reducer's own scan order: the greatest `(degree, column)` pair wins.
fn leading_column<F: FieldBuffer>(reduced: &PolynomialMatrix<F>, row: usize) -> Option<usize> {
    let (_, columns) = reduced.shape();
    let mut leading: Option<(usize, usize)> = None;
    for column in 0..columns {
        let Some(degree) = reduced.entry(row, column).unwrap().degree() else {
            continue;
        };
        if leading.is_none_or(|current| (degree, column) > current) {
            leading = Some((degree, column));
        }
    }
    leading.map(|(_, column)| column)
}

/// Counts rows carrying at least one nonzero entry.
fn nonzero_rows<F: FieldBuffer>(reduced: &PolynomialMatrix<F>) -> usize {
    let (rows, columns) = reduced.shape();
    (0..rows)
        .filter(|row| {
            (0..columns).any(|column| reduced.entry(*row, column).unwrap().degree().is_some())
        })
        .count()
}

/// Asserts the weak Popov invariant under zero shifts: every nonzero row has
/// a distinct leading column.
fn assert_weak_popov_invariants<F: FieldBuffer>(reduced: &PolynomialMatrix<F>) {
    let (rows, _) = reduced.shape();
    let leading: alloc::vec::Vec<usize> = (0..rows)
        .filter_map(|row| leading_column(reduced, row))
        .collect();
    assert_eq!(
        leading.len(),
        nonzero_rows(reduced),
        "leading positions must cover every nonzero row"
    );
    for (index, column) in leading.iter().enumerate() {
        assert!(
            !leading[index + 1..].contains(column),
            "leading columns must be distinct: {leading:?}"
        );
    }
}

fn reduce_fixture<F: FieldBuffer + PartialEq>(
    span: fn(usize) -> Polynomial<F>,
    degrees: [usize; 5],
) {
    let [first, second, third, fourth, fifth] = degrees;
    let original = matrix(
        3,
        2,
        alloc::vec![
            span(first),
            span(second),
            span(third),
            span(fourth),
            span(fifth),
            Polynomial::zero(),
        ],
    );

    let mut one_shot = original.clone();
    one_shot.reduce_weak_popov(&[0, 0]).unwrap();

    let mut reduced = original.clone();
    let transform = reduced.reduce_weak_popov_tracked(&[0, 0]).unwrap();

    let mut product = PolynomialMatrix::zeros(3, 2).unwrap();
    transform.mul_into(&original, &mut product).unwrap();
    assert_eq!(product, reduced, "transform must satisfy U * A == R");
    assert_eq!(
        transform.determinant().unwrap().degree(),
        Some(0),
        "transform U must be unimodular"
    );
    assert_eq!(one_shot, reduced, "both reductions must agree");

    assert_weak_popov_invariants(&reduced);
}

#[test]
fn gf8_reduction_keeps_module_and_weak_popov_invariants() {
    // Degree 32 or more over GF(2^8) spans at least 32 packed bytes.
    reduce_fixture(span_b, [40, 33, 35, 32, 32]);
}

#[test]
fn gf16_reduction_keeps_module_and_weak_popov_invariants() {
    // Degree 16 over GF(2^16) spans 32 packed bytes.
    reduce_fixture(span_w, [18, 17, 16, 16, 16]);
}

#[test]
fn mersenne31_reduction_keeps_module_and_weak_popov_invariants() {
    // Degree 8 over Mersenne31 spans 32 packed bytes.
    reduce_fixture(span_p, [10, 9, 8, 8, 8]);
}

#[test]
fn gf8_approximant_basis_matches_congruence() {
    let input = matrix(
        2,
        1,
        alloc::vec![span_b(40), Polynomial::from_coefficients(&[b(1)]).unwrap(),],
    );
    let result = input.approximant_basis(&[33], &[0, 0]).unwrap();

    assert_ne!(
        result.basis,
        PolynomialMatrix::identity(2).unwrap(),
        "a nonzero order must impose constraints"
    );
    assert_eq!(result.independent_constraints, 33);
    assert_eq!(result.basis.determinant().unwrap().degree(), Some(33));

    // Every row of the basis times the input vanishes modulo x^33.
    for k in 0..2 {
        let mut inner = Polynomial::zero();
        for i in 0..2 {
            let term = result
                .basis
                .entry(k, i)
                .unwrap()
                .multiply(input.entry(i, 0).unwrap())
                .unwrap();
            inner.add_assign(&term).unwrap();
        }
        for degree in 0..33 {
            assert!(
                inner.coefficient(degree).is_zero(),
                "congruence fails at degree {degree}"
            );
        }
    }
}

#[test]
fn gf8_product_matches_independent_evaluation() {
    let left = matrix(
        2,
        2,
        alloc::vec![span_b(34), span_b(33), span_b(32), span_b(32),],
    );
    let right = matrix(2, 1, alloc::vec![span_b(33), span_b(32)]);

    let mut product = PolynomialMatrix::zeros(2, 1).unwrap();
    left.mul_into(&right, &mut product).unwrap();

    // Row-major evaluation at a fixed point checks the product independently
    // of the staged accumulation.
    let point = b(0x53);
    let left_values = left.evaluate_to_vec(point).unwrap();
    let right_values = right.evaluate_to_vec(point).unwrap();
    let product_values = product.evaluate_to_vec(point).unwrap();

    assert_eq!(
        product_values[0],
        left_values[0]
            .mul(right_values[0])
            .add(left_values[1].mul(right_values[1]))
    );
    assert_eq!(
        product_values[1],
        left_values[2]
            .mul(right_values[0])
            .add(left_values[3].mul(right_values[1]))
    );
}

#[test]
fn gf16_product_matches_entrywise_reference() {
    let left_coefficients: [alloc::vec::Vec<W>; 4] = [
        (0..=17).map(|i| w(i as u16 | 1)).collect(),
        (0..=16).map(|i| w(i as u16 | 1)).collect(),
        (0..=16).map(|i| w(i as u16 | 1)).collect(),
        (0..=16).map(|i| w(i as u16 | 1)).collect(),
    ];
    let right_coefficients: [alloc::vec::Vec<W>; 2] = [
        (0..=16).map(|i| w(i as u16 | 1)).collect(),
        (0..=16).map(|i| w(i as u16 | 1)).collect(),
    ];
    let left = matrix(
        2,
        2,
        alloc::vec![
            Polynomial::from_coefficients(&left_coefficients[0]).unwrap(),
            Polynomial::from_coefficients(&left_coefficients[1]).unwrap(),
            Polynomial::from_coefficients(&left_coefficients[2]).unwrap(),
            Polynomial::from_coefficients(&left_coefficients[3]).unwrap(),
        ],
    );
    let right = matrix(
        2,
        1,
        alloc::vec![
            Polynomial::from_coefficients(&right_coefficients[0]).unwrap(),
            Polynomial::from_coefficients(&right_coefficients[1]).unwrap(),
        ],
    );

    let mut product = PolynomialMatrix::zeros(2, 1).unwrap();
    left.mul_into(&right, &mut product).unwrap();

    // Independent entry check: each product entry is accumulated with a
    // scalar coefficient loop from the crate's test helpers.
    for row in 0..2 {
        let mut expected: alloc::vec::Vec<W> = alloc::vec::Vec::new();
        for inner in 0..2 {
            let term = common::polynomial_multiply(
                &left_coefficients[row * 2 + inner],
                &right_coefficients[inner],
            );
            common::polynomial_add(&mut expected, &term);
        }
        let expected = Polynomial::from_coefficients(&expected).unwrap();
        assert_eq!(
            product.entry(row, 0).unwrap(),
            &expected,
            "entrywise product disagrees at row {row}"
        );
    }
}

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    let Ok(requested) = std::env::var("POLYMAT_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown POLYMAT_REQUIRE_TIER `{requested}`"));
    assert_eq!(
        fgf::backend(),
        tier,
        "host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8B>(),
        tier,
        "Gf8B resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8B>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf16>(),
        tier,
        "Gf16 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf16>().name()
    );
    let expected_m31 = match tier {
        Backend::V3GfniCrypto => Backend::V3,
        other => other,
    };
    assert_eq!(
        fgf::backend_for::<Mersenne31>(),
        expected_m31,
        "Mersenne31 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Mersenne31>().name(),
        expected_m31.name()
    );
}

extern crate alloc;
