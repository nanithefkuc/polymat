use crate::fields;

use fgf::Elem;
use fgf::prime::Mersenne31;
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;
use polymat::internals::leibniz_determinant;

type B = Elem<Gf8B>;
type P = Elem<Mersenne31>;

fn b(value: u8) -> B {
    Elem::<Gf8B>::from_raw(value)
}

fn p(value: u32) -> P {
    Elem::<Mersenne31>::from_raw(value)
}

fn poly_b(coefficients: &[B]) -> Polynomial<Gf8B> {
    Polynomial::from_coefficients(coefficients).unwrap()
}

fn poly_p(coefficients: &[P]) -> Polynomial<Mersenne31> {
    Polynomial::from_coefficients(coefficients).unwrap()
}

#[test]
fn determinant_matches_leibniz_with_signs() {
    // Swap matrix [[0,1],[1,0]] has determinant -1 = 1 in char 2, -1 odd.
    let swap8 = PolynomialMatrix::from_entries(
        2,
        2,
        alloc::vec![
            Polynomial::zero(),
            poly_b(&[b(1)]),
            poly_b(&[b(1)]),
            Polynomial::zero(),
        ],
    )
    .unwrap();
    assert_eq!(
        swap8.determinant().unwrap(),
        leibniz_determinant(&swap8).unwrap()
    );
    let swap31 = PolynomialMatrix::from_entries(
        2,
        2,
        alloc::vec![
            Polynomial::zero(),
            poly_p(&[p(1)]),
            poly_p(&[p(1)]),
            Polynomial::zero(),
        ],
    )
    .unwrap();
    assert_eq!(
        swap31.determinant().unwrap(),
        leibniz_determinant(&swap31).unwrap()
    );
    let mut neg_one = poly_p(&[p(1)]);
    neg_one.scale_assign(p(1).neg());
    assert_eq!(swap31.determinant().unwrap(), neg_one);
    // Singular input gives zero; 0-by-0 gives one.
    let singular = PolynomialMatrix::from_entries(
        2,
        2,
        alloc::vec![
            poly_b(&[b(1), b(1)]),
            poly_b(&[b(1)]),
            poly_b(&[b(1), b(1)]),
            poly_b(&[b(1)]),
        ],
    )
    .unwrap();
    assert!(singular.determinant().unwrap().is_zero());
    let empty = PolynomialMatrix::<Gf8B>::zeros(0, 0).unwrap();
    assert!(empty.determinant().unwrap().is_one());
    // 3x3 agreement with Leibniz, both fields.
    let three = PolynomialMatrix::from_entries(
        3,
        3,
        alloc::vec![
            poly_b(&[b(1), b(1)]),
            poly_b(&[b(2)]),
            poly_b(&[b(0), b(1)]),
            poly_b(&[b(1)]),
            poly_b(&[b(1), b(0), b(1)]),
            poly_b(&[b(3)]),
            poly_b(&[b(0), b(1)]),
            poly_b(&[b(4)]),
            poly_b(&[b(1), b(1), b(1)]),
        ],
    )
    .unwrap();
    assert_eq!(
        three.determinant().unwrap(),
        leibniz_determinant(&three).unwrap()
    );
    assert!(leibniz_determinant(&three).is_ok());
    assert!(
        PolynomialMatrix::<Gf8B>::zeros(2, 3)
            .unwrap()
            .determinant()
            .is_err()
    );
    assert!(
        leibniz_determinant(&PolynomialMatrix::<Gf8B>::zeros(0, 0).unwrap())
            .unwrap()
            .is_one()
    );
}

#[test]
fn leibniz_oracle_rejects_oversize_input() {
    use polymat::MatrixError;
    let error = leibniz_determinant(&PolynomialMatrix::<Gf8B>::zeros(7, 7).unwrap()).unwrap_err();
    assert_eq!(
        error,
        MatrixError::DimensionMismatch {
            context: "leibniz determinant size",
            expected: 6,
            found: 7,
        }
    );
}

/// Deterministic coefficient stream for square fixtures.
struct SquareStream(u64);

impl SquareStream {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    fn square<F: fgf::FieldBuffer>(
        &mut self,
        size: usize,
        decode: impl Fn(u64) -> Elem<F>,
    ) -> PolynomialMatrix<F> {
        let mut entries = Vec::with_capacity(size * size);
        for _ in 0..size * size {
            if self.next().is_multiple_of(5) {
                entries.push(Polynomial::zero());
                continue;
            }
            let degree = (self.next() % 4) as usize;
            let coefficients: Vec<Elem<F>> = (0..=degree).map(|_| decode(self.next())).collect();
            entries.push(Polynomial::from_coefficients(&coefficients).unwrap());
        }
        PolynomialMatrix::from_entries(size, size, entries).unwrap()
    }
}

fn assert_determinant_agrees<F: fgf::FieldBuffer>(matrix: &PolynomialMatrix<F>, note: &str) {
    assert_eq!(
        matrix.determinant().unwrap(),
        leibniz_determinant(matrix).unwrap(),
        "{note}"
    );
}

#[test]
fn determinant_matches_leibniz_for_every_size_through_six() {
    let mut stream = SquareStream(0x51ed_270b);
    for size in 0..=6 {
        for _ in 0..3 {
            let binary = stream.square::<Gf8B>(size, |value| b((value % 256) as u8));
            assert_determinant_agrees(&binary, "binary dense");
            let odd = stream.square::<Mersenne31>(size, |value| p((value % 2_000_000_003) as u32));
            assert_determinant_agrees(&odd, "odd dense");
        }
    }
}

fn assert_structural_cases<F: fgf::FieldBuffer>(
    stream: &mut SquareStream,
    size: usize,
    decode: impl Fn(u64) -> Elem<F>,
    unit: impl Fn() -> Polynomial<F>,
) {
    let dense = stream.square(size, &decode);
    let monomial = |degree: usize| {
        let mut value = unit();
        value
            .add_scaled_shifted_assign(Elem::<F>::ONE, &unit(), degree)
            .unwrap();
        value
    };
    assert_determinant_agrees(&dense, "dense");

    // Swapping two rows negates the determinant; characteristic two
    // makes negation the identity.
    let mut swapped_entries = Vec::with_capacity(size * size);
    for row in 0..size {
        for column in 0..size {
            let source = match row {
                0 => 1,
                1 => 0,
                other => other,
            };
            swapped_entries.push(dense.entry(source, column).cloned().unwrap());
        }
    }
    let swapped = PolynomialMatrix::from_entries(size, size, swapped_entries).unwrap();
    let mut negated = dense.determinant().unwrap();
    negated.scale_assign(fgf::FieldElem::neg(Elem::<F>::ONE));
    assert_eq!(swapped.determinant().unwrap(), negated, "swap parity");

    // Singular shapes: a repeated row, a dependent last row, and a zero
    // last column, which only the final pivot can observe.
    let mut repeated = dense.clone();
    let mut dependent = dense.clone();
    let mut zero_column = dense.clone();
    for column in 0..size {
        let first = dense.entry(0, column).cloned().unwrap();
        repeated.set_entry(size - 1, column, first.clone()).unwrap();
        // Rows 0 and 1 are distinct from the last row only from three
        // rows up; below that a zero last row is the dependent case.
        let sum = if size >= 3 {
            first
                .add(&dense.entry(1, column).cloned().unwrap())
                .unwrap()
        } else {
            Polynomial::zero()
        };
        dependent.set_entry(size - 1, column, sum).unwrap();
        zero_column
            .set_entry(column, size - 1, Polynomial::zero())
            .unwrap();
    }
    for (singular, note) in [
        (&repeated, "repeated row"),
        (&dependent, "dependent last row"),
        (&zero_column, "zero last column"),
    ] {
        assert!(leibniz_determinant(singular).unwrap().is_zero(), "{note}");
        assert!(singular.determinant().unwrap().is_zero(), "{note}");
    }

    // A zero leading entry forces a pivot swap at step 0, and a
    // high-degree entry above a unit selects the lower-degree pivot.
    let mut leading_zero = dense.clone();
    leading_zero.set_entry(0, 0, Polynomial::zero()).unwrap();
    assert_determinant_agrees(&leading_zero, "zero leading entry");
    let mut low_degree_below = dense.clone();
    low_degree_below.set_entry(0, 0, monomial(5)).unwrap();
    low_degree_below.set_entry(1, 0, unit()).unwrap();
    assert_determinant_agrees(&low_degree_below, "lowest-degree pivot below");

    // Constant entries keep every pivot constant, so each step divides by
    // a constant.
    let mut constant_entries = Vec::with_capacity(size * size);
    for _ in 0..size * size {
        constant_entries.push(Polynomial::from_coefficients(&[decode(stream.next())]).unwrap());
    }
    let constants = PolynomialMatrix::from_entries(size, size, constant_entries).unwrap();
    assert_determinant_agrees(&constants, "constant entries");

    // The identity has determinant one; a diagonal matrix has the product
    // of its diagonal entries.
    assert!(
        PolynomialMatrix::<F>::identity(size)
            .unwrap()
            .determinant()
            .unwrap()
            .is_one()
    );
    let mut diagonal_entries = Vec::with_capacity(size * size);
    for row in 0..size {
        for column in 0..size {
            diagonal_entries.push(if row == column {
                monomial(row + 1)
            } else {
                Polynomial::zero()
            });
        }
    }
    let diagonal = PolynomialMatrix::from_entries(size, size, diagonal_entries).unwrap();
    let mut product = unit();
    for row in 0..size {
        product = product
            .multiply(&diagonal.entry(row, row).cloned().unwrap())
            .unwrap();
    }
    assert_eq!(diagonal.determinant().unwrap(), product, "diagonal");
}

#[test]
fn determinant_structure_cases_match_leibniz_and_signs() {
    let mut stream = SquareStream(0x2545_f491);
    for size in 2..=6 {
        assert_structural_cases::<Gf8B>(
            &mut stream,
            size,
            |value| b((value % 256) as u8),
            || poly_b(&[b(1)]),
        );
        assert_structural_cases::<Mersenne31>(
            &mut stream,
            size,
            |value| p((value % 2_000_000_003) as u32),
            || poly_p(&[p(1)]),
        );
    }
}
extern crate alloc;
