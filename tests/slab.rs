//! Differential tests for the promoted reducers against reference controls.
//!
//! The promoted [`PolynomialMatrix`] reducers and the slab-backed entry
//! points run against the independent owned reference controls on shared
//! deterministic fixtures across four fields and at several initial slab
//! widths. Tracked runs additionally check the witness contract
//! `U * A == R` and unimodularity of `U`.

mod fields;

use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem};
use fields::Gf8B;
use poly_ring::poly::Polynomial;
use polymat::{
    MatrixError, PolynomialMatrix, ReduceError,
    internals::{
        SlabWorkspace, approximant_basis_scalar_reference, reduce_weak_popov_owned_reference,
        reduce_weak_popov_slab_with_initial_width, reduce_weak_popov_tracked_owned_reference,
        reduce_weak_popov_tracked_slab_scratch, reduce_weak_popov_tracked_slab_with_initial_width,
    },
};

type Gf16 = fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;

const WIDTHS: [usize; 3] = [0, 1, 4];

/// Dense 3-by-3 fixture; coefficients are low-to-high per entry.
const BASIC: [&[u64]; 9] = [
    &[1, 2],
    &[3],
    &[0, 5],
    &[7],
    &[1, 1],
    &[2],
    &[0, 3],
    &[1],
    &[1, 0, 1],
];

/// Cascade fixture under shifts `[20, 0, 0]`: rows collide on column 0 with
/// a degree-16-to-3 gap, so repeated updates repack the widening column 1
/// and column 2 windows while the tracked witness accumulates shifted
/// pivot-witness rows.
const REPITCH: [&[u64]; 9] = [
    &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    &[0, 1],
    &[0, 0, 1],
    &[1, 7, 2, 1],
    &[0, 0, 4],
    &[0, 0, 0, 6],
    &[2],
    &[0, 1],
    &[0, 0, 0, 0, 0, 0, 0, 3],
];

/// Witness-growth fixture: collisions on columns 0 and 1 drive repeated
/// updates whose accumulated shifts leave the tracked witness rows at
/// higher degrees than any reduced basis entry.
const WITNESS: [&[u64]; 12] = [
    &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    &[],
    &[1, 0, 0, 0, 0, 0, 1],
    &[0, 0, 0, 0, 0, 0, 0, 0, 1],
    &[],
    &[1, 1],
    &[0, 0, 0, 0, 1],
    &[],
    &[2],
    &[0, 1],
    &[0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
];

/// Skewed 4-by-5 fixture under zero shifts: column 2 is zero in the pivot
/// rows but carries a degree-8 entry in the last row, whose leading column
/// is column 0, so updates cross an empty middle window while a live
/// high-degree target cell must be preserved.
const SKEWED: [&[u64]; 20] = [
    &[3, 0, 0, 0, 0, 0, 0, 5],
    &[],
    &[],
    &[0, 0, 0, 0, 0, 2],
    &[0, 0, 0, 0, 7],
    &[1, 0, 0, 0, 0, 0, 0, 2],
    &[0, 0, 0, 0, 3],
    &[],
    &[0, 0, 4],
    &[0, 0, 0, 0, 0, 0, 6],
    &[0, 0, 0, 0, 0, 4],
    &[0, 0, 0, 2],
    &[],
    &[0, 0, 0, 0, 0, 0, 5],
    &[0, 0, 0, 0, 1],
    &[5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7],
    &[2],
    &[0, 0, 0, 0, 0, 0, 0, 0, 9],
    &[4],
    &[1],
];

fn cast_u8(value: u64) -> u8 {
    value as u8
}

fn cast_u16(value: u64) -> u16 {
    value as u16
}

fn cast_u32(value: u64) -> u32 {
    value as u32
}

fn cast_u64(value: u64) -> u64 {
    value
}

fn poly<F: FieldBuffer>(coefficients: &[u64], cast: fn(u64) -> F::Raw) -> Polynomial<F> {
    let coefficients: Vec<Elem<F>> = coefficients
        .iter()
        .map(|&value| Elem::<F>::from_raw(cast(value)))
        .collect();
    Polynomial::from_coefficients(&coefficients).unwrap()
}

fn build<F: FieldBuffer>(
    rows: usize,
    columns: usize,
    spec: &[&[u64]],
    cast: fn(u64) -> F::Raw,
) -> PolynomialMatrix<F> {
    assert_eq!(spec.len(), rows * columns, "fixture entry count");
    let entries = spec.iter().map(|entry| poly::<F>(entry, cast)).collect();
    PolynomialMatrix::from_entries(rows, columns, entries).unwrap()
}

fn max_entry_degree<F: FieldBuffer>(matrix: &PolynomialMatrix<F>) -> usize {
    let (rows, columns) = matrix.shape();
    let mut maximum = 0;
    for row in 0..rows {
        for column in 0..columns {
            if let Some(degree) = matrix.entry(row, column).and_then(Polynomial::degree) {
                maximum = maximum.max(degree);
            }
        }
    }
    maximum
}

/// Pseudo-random field element from the LCG state in `seed`.
fn next_elem<F: FieldBuffer>(seed: &mut u64) -> Elem<F> {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    F::decode(&seed.to_le_bytes()[..F::BYTES])
}

/// Advances the LCG state in `seed` and returns its low bits.
fn next_bits(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed
}

/// Dense matrix whose entry in row `r`, column `c` has degree
/// `(ceiling + 5 * r + 3 * c) % (ceiling + 1)`, so entry lengths spread
/// over every value up to `ceiling + 1`.
fn seeded_matrix<F: FieldBuffer>(
    rows: usize,
    columns: usize,
    ceiling: usize,
    seed: &mut u64,
) -> PolynomialMatrix<F> {
    let mut entries = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        for column in 0..columns {
            let degree = (ceiling + 5 * row + 3 * column) % (ceiling + 1);
            let coefficients: Vec<Elem<F>> = (0..=degree).map(|_| next_elem(seed)).collect();
            entries.push(Polynomial::from_coefficients(&coefficients).unwrap());
        }
    }
    PolynomialMatrix::from_entries(rows, columns, entries).unwrap()
}

/// Per-column shifts drawn from the LCG state in `seed`, each below `span`.
fn seeded_shifts(count: usize, span: u64, seed: &mut u64) -> Vec<usize> {
    (0..count)
        .map(|_| (next_bits(seed) % span) as usize)
        .collect()
}

/// Runs one built matrix through the promoted reducers and every initial
/// slab width and compares exact output against the owned reference
/// controls, then checks the witness contract.
fn check_built_reduction<F: FieldBuffer + PartialEq>(
    input: &PolynomialMatrix<F>,
    shifts: &[usize],
) {
    let (rows, columns) = input.shape();

    let mut reference = input.clone();
    reduce_weak_popov_owned_reference(&mut reference, shifts).unwrap();

    let mut public = input.clone();
    public.reduce_weak_popov(shifts).unwrap();
    assert_eq!(public, reference, "public reduction diverged");

    let mut tracked_reference = input.clone();
    let witness_reference =
        reduce_weak_popov_tracked_owned_reference(&mut tracked_reference, shifts).unwrap();
    assert_eq!(
        tracked_reference, reference,
        "tracked reference reduction diverged"
    );

    let mut tracked_public = input.clone();
    let witness_public = tracked_public.reduce_weak_popov_tracked(shifts).unwrap();
    assert_eq!(
        tracked_public, reference,
        "public tracked reduction diverged"
    );
    assert_eq!(witness_public, witness_reference, "public witness diverged");

    for width in WIDTHS {
        let mut candidate = input.clone();
        reduce_weak_popov_slab_with_initial_width(&mut candidate, shifts, width).unwrap();
        assert_eq!(candidate, reference, "untracked mismatch, width {width}");

        let mut tracked = input.clone();
        let witness =
            reduce_weak_popov_tracked_slab_with_initial_width(&mut tracked, shifts, width).unwrap();
        assert_eq!(tracked, reference, "tracked mismatch, width {width}");
        assert_eq!(
            witness, witness_reference,
            "witness mismatch, width {width}"
        );

        let mut product = PolynomialMatrix::<F>::zeros(rows, columns).unwrap();
        witness.mul_into(input, &mut product).unwrap();
        assert_eq!(
            product, reference,
            "witness does not reproduce the reduction, width {width}"
        );

        let determinant = witness.determinant().unwrap();
        assert_eq!(
            determinant.degree(),
            Some(0),
            "witness determinant is not a unit, width {width}"
        );
    }
}

/// Runs one fixture through the reference-controlled reducers.
fn check_reduction<F: FieldBuffer + PartialEq>(
    rows: usize,
    columns: usize,
    spec: &[&[u64]],
    shifts: &[usize],
    cast: fn(u64) -> F::Raw,
) {
    check_built_reduction(&build::<F>(rows, columns, spec, cast), shifts);
}

/// Compares the promoted approximant against the scalar per-constraint
/// reference control on basis, independent-constraint count, and
/// determinant degree alike.
fn check_approximant<F: FieldBuffer + PartialEq>(
    input: &PolynomialMatrix<F>,
    orders: &[usize],
    shifts: &[usize],
) {
    let reference = approximant_basis_scalar_reference(input, orders, shifts).unwrap();
    let candidate = input.approximant_basis(orders, shifts).unwrap();
    assert_eq!(
        candidate.basis, reference.basis,
        "approximant basis mismatch"
    );
    assert_eq!(
        candidate.independent_constraints, reference.independent_constraints,
        "independent-constraint count mismatch"
    );
    assert_eq!(
        candidate.basis.determinant().unwrap().degree(),
        reference.basis.determinant().unwrap().degree(),
        "approximant determinant degree mismatch"
    );
}

/// Packed-length approximant check: the common column order spans at least
/// one full lane of the field's packed path, so the scalar reference reads a
/// multi-lane packed row. Every independent constraint raises the basis
/// determinant degree by one from the identity.
fn check_packed_approximant<F: FieldBuffer + PartialEq>(order: usize, seed: &mut u64) {
    let input = seeded_matrix::<F>(3, 3, order - 1, seed);
    let shifts = seeded_shifts(3, 4, seed);
    let orders = [order; 3];
    check_approximant(&input, &orders, &shifts);

    let constraints = input
        .approximant_basis(&orders, &shifts)
        .unwrap()
        .independent_constraints;
    assert_eq!(
        constraints,
        orders.iter().sum::<usize>(),
        "packed-length constraints are not all independent"
    );
    assert_eq!(
        approximant_basis_scalar_reference(&input, &orders, &shifts)
            .unwrap()
            .basis
            .determinant()
            .unwrap()
            .degree(),
        Some(constraints),
        "packed-length determinant degree disagrees with the constraint count"
    );
}
fn check_pade_shaped<F: FieldBuffer + PartialEq>(cast: fn(u64) -> F::Raw) {
    let series: [&[u64]; 2] = [&[1, 1, 1], &[0, 1, 0, 1]];
    let order = 6;
    let denominator_degree = 2;
    let count = series.len();
    let mut input = PolynomialMatrix::<F>::zeros(count + 1, count).unwrap();
    let one = Polynomial::<F>::one().unwrap();
    for (column, coefficients) in series.iter().enumerate() {
        input.set_entry(column, column, one.clone()).unwrap();
        let series_poly = poly::<F>(coefficients, cast);
        input
            .set_entry(count, column, series_poly.negated())
            .unwrap();
    }
    let numerator_degree = order - denominator_degree - 1;
    let limit = numerator_degree.max(denominator_degree);
    let orders = vec![order; count];
    let shifts = vec![
        limit - numerator_degree,
        limit - numerator_degree,
        limit - denominator_degree,
    ];
    check_approximant::<F>(&input, &orders, &shifts);
}

#[test]
fn slab_matches_owned_reduction_across_fields() {
    check_reduction::<Gf8B>(3, 3, &BASIC, &[0, 0, 0], cast_u8);
    check_reduction::<Gf16>(3, 3, &BASIC, &[0, 0, 0], cast_u16);
    check_reduction::<Mersenne31>(3, 3, &BASIC, &[0, 0, 0], cast_u32);
    check_reduction::<Goldilocks>(3, 3, &BASIC, &[0, 0, 0], cast_u64);
    // Shifted runs exercise shifted-degree arithmetic in the slab scan.
    check_reduction::<Gf8B>(3, 3, &BASIC, &[1, 0, 2], cast_u8);
    check_reduction::<Gf16>(3, 3, &BASIC, &[1, 0, 2], cast_u16);
    check_reduction::<Mersenne31>(3, 3, &BASIC, &[1, 0, 2], cast_u32);
    check_reduction::<Goldilocks>(3, 3, &BASIC, &[1, 0, 2], cast_u64);
}

#[test]
fn forced_repitch_matches_owned_reduction_across_fields() {
    check_reduction::<Gf8B>(3, 3, &REPITCH, &[20, 0, 0], cast_u8);
    check_reduction::<Gf16>(3, 3, &REPITCH, &[20, 0, 0], cast_u16);
    check_reduction::<Mersenne31>(3, 3, &REPITCH, &[20, 0, 0], cast_u32);
    check_reduction::<Goldilocks>(3, 3, &REPITCH, &[20, 0, 0], cast_u64);
}

#[test]
fn tracked_witness_outgrows_the_reduced_basis_across_fields() {
    check_witness_growth::<Gf8B>(cast_u8);
    check_witness_growth::<Gf16>(cast_u16);
    check_witness_growth::<Mersenne31>(cast_u32);
    check_witness_growth::<Goldilocks>(cast_u64);
}

fn check_witness_growth<F: FieldBuffer>(cast: fn(u64) -> F::Raw) {
    let input = build::<F>(4, 3, &WITNESS, cast);
    let shifts = [0, 0, 0];
    let mut tracked = input.clone();
    let witness = tracked.reduce_weak_popov_tracked(&shifts).unwrap();
    let basis_degrees = max_entry_degree(&tracked);
    let witness_degrees = max_entry_degree(&witness);
    assert!(
        witness_degrees > basis_degrees,
        "witness degrees {witness_degrees} stayed within the reduced basis degrees {basis_degrees}"
    );
}

#[test]
fn skewed_sparse_rows_match_owned_reduction_across_fields() {
    check_reduction::<Gf8B>(4, 5, &SKEWED, &[0; 5], cast_u8);
    check_reduction::<Gf16>(4, 5, &SKEWED, &[0; 5], cast_u16);
    check_reduction::<Mersenne31>(4, 5, &SKEWED, &[0; 5], cast_u32);
    check_reduction::<Goldilocks>(4, 5, &SKEWED, &[0; 5], cast_u64);
}

#[test]
fn empty_and_zero_shapes_match_owned_reduction() {
    check_reduction::<Gf8B>(0, 0, &[], &[], cast_u8);
    check_reduction::<Gf8B>(0, 4, &[], &[0, 0, 0, 0], cast_u8);
    check_reduction::<Gf8B>(4, 0, &[], &[], cast_u8);
    check_reduction::<Gf8B>(
        3,
        3,
        &[&[], &[], &[], &[], &[], &[], &[], &[], &[]],
        &[0, 0, 0],
        cast_u8,
    );
}

#[test]
fn shift_count_error_leaves_matrix_unchanged() {
    let spec: [&[u64]; 6] = [&[1, 2], &[3], &[0, 5], &[7], &[1, 1], &[2]];
    let input = build::<Gf8B>(2, 3, &spec, cast_u8);
    let shifts = [0, 0];
    let mut candidate = input.clone();
    let error = reduce_weak_popov_slab_with_initial_width(&mut candidate, &shifts, 0).unwrap_err();
    assert_eq!(
        error,
        MatrixError::ShiftCount {
            columns: 3,
            shifts: 2
        }
    );
    assert_eq!(candidate, input, "failed untracked run mutated the matrix");

    let mut tracked = input.clone();
    let error =
        reduce_weak_popov_tracked_slab_with_initial_width(&mut tracked, &shifts, 0).unwrap_err();
    assert_eq!(
        error,
        MatrixError::ShiftCount {
            columns: 3,
            shifts: 2
        }
    );
    assert_eq!(tracked, input, "failed tracked run mutated the matrix");
}

#[test]
fn degree_overflow_error_matches_the_owned_reducer_and_leaves_matrix_unchanged() {
    let spec: [&[u64]; 4] = [&[1], &[], &[0, 1], &[]];
    let input = build::<Gf8B>(2, 2, &spec, cast_u8);
    let shifts = [usize::MAX, 0];
    let mut reference = input.clone();
    let reference_error = reduce_weak_popov_owned_reference(&mut reference, &shifts).unwrap_err();
    assert_eq!(
        reference_error,
        MatrixError::Reduction(ReduceError::DegreeOverflow {
            degree: 1,
            shift: usize::MAX
        })
    );
    let mut public = input.clone();
    let public_error = public.reduce_weak_popov(&shifts).unwrap_err();
    assert_eq!(public_error, reference_error);
    assert_eq!(public, input, "failed public run mutated the matrix");

    let mut candidate = input.clone();
    let error = reduce_weak_popov_slab_with_initial_width(&mut candidate, &shifts, 0).unwrap_err();
    assert_eq!(error, reference_error);
    assert_eq!(candidate, input, "failed untracked run mutated the matrix");

    let mut tracked = input.clone();
    let error =
        reduce_weak_popov_tracked_slab_with_initial_width(&mut tracked, &shifts, 0).unwrap_err();
    assert_eq!(error, reference_error);
    assert_eq!(tracked, input, "failed tracked run mutated the matrix");
}

#[test]
fn residual_window_matches_owned_approximant_across_fields() {
    let basic = build::<Gf8B>(3, 3, &BASIC, cast_u8);
    // Unequal orders with a zero order mixed in.
    check_approximant(&basic, &[3, 0, 5], &[0, 1, 2]);
    // Zero orders impose nothing and return the identity.
    check_approximant(&basic, &[0, 0, 0], &[0, 0, 0]);
    // Unbalanced shifts.
    check_approximant(&basic, &[2, 4, 1], &[0, 7, 3]);

    let cast16: fn(u64) -> u16 = cast_u16;
    let basic16 = build::<Gf16>(3, 3, &BASIC, cast16);
    check_approximant(&basic16, &[3, 0, 5], &[0, 1, 2]);
    check_approximant(&basic16, &[0, 0, 0], &[0, 0, 0]);
    check_approximant(&basic16, &[2, 4, 1], &[0, 7, 3]);

    let cast32: fn(u64) -> u32 = cast_u32;
    let basic32 = build::<Mersenne31>(3, 3, &BASIC, cast32);
    check_approximant(&basic32, &[3, 0, 5], &[0, 1, 2]);
    check_approximant(&basic32, &[0, 0, 0], &[0, 0, 0]);
    check_approximant(&basic32, &[2, 4, 1], &[0, 7, 3]);

    let basic64 = build::<Goldilocks>(3, 3, &BASIC, cast_u64);
    check_approximant(&basic64, &[3, 0, 5], &[0, 1, 2]);
    check_approximant(&basic64, &[0, 0, 0], &[0, 0, 0]);
    check_approximant(&basic64, &[2, 4, 1], &[0, 7, 3]);
}

#[test]
fn residual_window_matches_on_simultaneous_pade_shapes_across_fields() {
    check_pade_shaped::<Gf8B>(cast_u8);
    check_pade_shaped::<Gf16>(cast_u16);
    check_pade_shaped::<Mersenne31>(cast_u32);
    check_pade_shaped::<Goldilocks>(cast_u64);
}

#[test]
fn residual_window_matches_owned_approximant_on_packed_lengths() {
    // Orders whose coefficient count spans at least one full lane in each
    // field's packed representation.
    let mut seed = 0x1234_5678_9abc_def0;
    check_packed_approximant::<Gf8B>(33, &mut seed);
    check_packed_approximant::<Gf16>(17, &mut seed);
    check_packed_approximant::<Mersenne31>(12, &mut seed);
}

#[test]
fn seeded_lane_crossing_sweep_matches_owned_reduction_across_fields() {
    // Entry lengths up to 41 coefficients straddle every lane and unroll
    // boundary of each field's packed path.
    for ceiling in 0..=40 {
        let mut seed = 0x9e37_79b9_7f4a_7c15 ^ ceiling as u64;
        let shifts = seeded_shifts(4, 7, &mut seed);
        check_built_reduction(&seeded_matrix::<Gf8B>(4, 4, ceiling, &mut seed), &shifts);
        check_built_reduction(&seeded_matrix::<Gf16>(4, 4, ceiling, &mut seed), &shifts);
        check_built_reduction(
            &seeded_matrix::<Mersenne31>(4, 4, ceiling, &mut seed),
            &shifts,
        );
        check_built_reduction(
            &seeded_matrix::<Goldilocks>(4, 4, ceiling, &mut seed),
            &shifts,
        );
    }
}

#[test]
fn slab_workspace_controls_and_noop_fast_path_hold() {
    let mut workspace = SlabWorkspace::<Gf8B>::default();
    assert_eq!(workspace.initial_min_width(), 0);
    workspace.set_initial_min_width(4);
    assert_eq!(workspace.initial_min_width(), 4);

    let input = build::<Gf8B>(3, 3, &BASIC, cast_u8);
    let mut reduced = input.clone();
    let witness = reduce_weak_popov_tracked_slab_scratch(&mut reduced, &[0, 0, 0], &mut workspace)
        .expect("tracked slab scratch succeeds");
    assert!(workspace.retained_bytes() > 0);
    assert!(!format!("{workspace:?}").is_empty());

    let mut reference = input.clone();
    let ref_witness = reduce_weak_popov_tracked_owned_reference(&mut reference, &[0, 0, 0])
        .expect("reference succeeds");
    assert_eq!(reduced, reference);
    assert_eq!(witness, ref_witness);

    // Reference controls report ShiftCount on mismatched shift lengths.
    let err = reduce_weak_popov_owned_reference(&mut reference, &[0, 0]).unwrap_err();
    assert!(matches!(
        err,
        MatrixError::ShiftCount {
            columns: 3,
            shifts: 2
        }
    ));
    let err = reduce_weak_popov_tracked_owned_reference(&mut reference, &[0, 0]).unwrap_err();
    assert!(matches!(
        err,
        MatrixError::ShiftCount {
            columns: 3,
            shifts: 2
        }
    ));

    // ReduceError Display formats without panicking.
    let display = format!(
        "{}",
        ReduceError::ShiftCount {
            columns: 3,
            shifts: 2
        }
    );
    assert!(!display.is_empty());

    // Already-weak-Popov sparse input takes the no-op fast path.
    let mut seed = 0x517c_c1b7_2722_0a95;
    let long_poly = seeded_matrix::<Gf16>(1, 1, 64, &mut seed)
        .entry(0, 0)
        .unwrap()
        .clone();
    let sparse = PolynomialMatrix::from_entries(
        4,
        1,
        vec![
            long_poly,
            Polynomial::zero(),
            Polynomial::zero(),
            Polynomial::zero(),
        ],
    )
    .unwrap();
    let mut work = sparse.clone();
    work.reduce_weak_popov(&[0]).unwrap();
    assert_eq!(work, sparse);
    let mut tracked = sparse.clone();
    let u = tracked.reduce_weak_popov_tracked(&[0]).unwrap();
    assert_eq!(tracked, sparse);
    assert_eq!(u, PolynomialMatrix::identity(4).unwrap());
}
