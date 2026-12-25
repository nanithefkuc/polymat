use crate::fields::Gf8B;
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FiniteField};
use poly_ring::poly::Polynomial;
use polymat::{MatrixError, PolynomialMatrix, PopovLeadingTerm, ReduceError, ReductionWorkspace};

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

fn poly_from<F: FieldBuffer>(values: &[u64]) -> Polynomial<F> {
    let coeffs: Vec<Elem<F>> = values
        .iter()
        .map(|&value| F::decode(&value.to_le_bytes()[..F::BYTES]))
        .collect();
    Polynomial::from_coefficients(&coeffs).unwrap()
}

fn sentinel<F: FieldBuffer>(columns: usize) -> Vec<Polynomial<F>> {
    (0..columns)
        .map(|index| poly_from::<F>(&[7 + u64::try_from(index).unwrap(), 1]))
        .collect()
}

fn manual_min_shifted_row<F: FieldBuffer>(
    matrix: &PolynomialMatrix<F>,
    shifts: &[usize],
) -> Option<(usize, PopovLeadingTerm)> {
    let (rows, columns) = matrix.shape();
    let mut best: Option<(usize, PopovLeadingTerm)> = None;
    for row in 0..rows {
        let mut lead: Option<PopovLeadingTerm> = None;
        for (column, &shift) in shifts.iter().enumerate().take(columns) {
            let Some(degree) = matrix.entry(row, column).and_then(Polynomial::degree) else {
                continue;
            };
            let shifted_degree = degree.checked_add(shift).unwrap();
            let candidate = PopovLeadingTerm {
                degree,
                column,
                shifted_degree,
            };
            if lead.is_none_or(|cur| {
                (candidate.shifted_degree, candidate.column) > (cur.shifted_degree, cur.column)
            }) {
                lead = Some(candidate);
            }
        }
        let Some(term) = lead else {
            continue;
        };
        if best.is_none_or(|(_, cur)| {
            (term.shifted_degree, term.column) < (cur.shifted_degree, cur.column)
        }) {
            best = Some((row, term));
        }
    }
    best
}

fn check_empty_and_zero_shapes<F: FieldBuffer + PartialEq>() {
    let mut ws = ReductionWorkspace::<F>::new();
    assert_eq!(ws.reduced_shape(), (0, 0));
    assert_eq!(ws.row_leading_term(0), None);
    assert_eq!(ws.leading_row_for_column(0), None);
    assert_eq!(ws.min_shifted_row(), None);
    assert_eq!(ws.row_nonzero_len(0), None);
    assert!(matches!(
        ws.export_row_into(0, &mut []),
        Err(MatrixError::IndexOutOfBounds {
            row: 0,
            column: 0,
            rows: 0,
            columns: 0,
        })
    ));
    assert!(matches!(
        ws.export_row_prefix_into(0, &mut []),
        Err(MatrixError::IndexOutOfBounds {
            row: 0,
            column: 0,
            rows: 0,
            columns: 0,
        })
    ));

    // (0, 0)
    let m00 = PolynomialMatrix::<F>::zeros(0, 0).unwrap();
    let mut out0 = Vec::new();
    assert_eq!(
        m00.reduce_weak_popov_min_row_into(&[], &mut ws, &mut out0)
            .unwrap(),
        None
    );
    assert_eq!(ws.reduced_shape(), (0, 0));
    assert_eq!(ws.min_shifted_row(), None);
    assert_eq!(m00.rank_weak_popov(&[]).unwrap(), 0);
    assert!(matches!(
        ws.export_row_into(0, &mut []),
        Err(MatrixError::IndexOutOfBounds {
            rows: 0,
            columns: 0,
            ..
        })
    ));

    // (0, 3)
    let m03 = PolynomialMatrix::<F>::zeros(0, 3).unwrap();
    let mut out3 = sentinel::<F>(3);
    let saved3 = out3.clone();
    assert_eq!(
        m03.reduce_weak_popov_min_row_into(&[0, 1, 2], &mut ws, &mut out3)
            .unwrap(),
        None
    );
    assert_eq!(out3, saved3);
    assert_eq!(ws.reduced_shape(), (0, 3));
    assert_eq!(ws.row_leading_term(0), None);
    assert_eq!(ws.leading_row_for_column(1), None);
    assert_eq!(ws.min_shifted_row(), None);
    assert_eq!(ws.row_nonzero_len(0), None);
    assert_eq!(m03.rank_weak_popov(&[0, 1, 2]).unwrap(), 0);

    // (3, 0)
    let m30 = PolynomialMatrix::<F>::zeros(3, 0).unwrap();
    assert_eq!(
        m30.reduce_weak_popov_min_row_into(&[], &mut ws, &mut out0)
            .unwrap(),
        None
    );
    assert_eq!(ws.reduced_shape(), (3, 0));
    assert_eq!(ws.row_leading_term(0), None);
    assert_eq!(ws.leading_row_for_column(0), None);
    assert_eq!(ws.min_shifted_row(), None);
    assert_eq!(ws.row_nonzero_len(0), Some(0));
    assert_eq!(ws.row_nonzero_len(3), None);
    ws.export_row_into(2, &mut []).unwrap();
    ws.export_row_prefix_into(2, &mut []).unwrap();
    assert_eq!(m30.rank_weak_popov(&[]).unwrap(), 0);

    // All-zero (3, 4)
    let m34 = PolynomialMatrix::<F>::zeros(3, 4).unwrap();
    let mut out4 = sentinel::<F>(4);
    let saved4 = out4.clone();
    assert_eq!(
        m34.reduce_weak_popov_min_row_into(&[2, 0, 1, 3], &mut ws, &mut out4)
            .unwrap(),
        None
    );
    assert_eq!(out4, saved4);
    assert_eq!(ws.reduced_shape(), (3, 4));
    for row in 0..3 {
        assert_eq!(ws.row_leading_term(row), None);
        assert_eq!(ws.row_nonzero_len(row), Some(0));
    }
    for col in 0..4 {
        assert_eq!(ws.leading_row_for_column(col), None);
    }
    assert_eq!(ws.leading_row_for_column(4), None);
    assert_eq!(ws.min_shifted_row(), None);
    ws.export_row_prefix_into(0, &mut []).unwrap();
    assert_eq!(m34.rank_weak_popov(&[2, 0, 1, 3]).unwrap(), 0);
}

fn check_single_row_and_overflow_recovery<F: FieldBuffer + PartialEq>() {
    let mut ws = ReductionWorkspace::<F>::new();
    let row = PolynomialMatrix::from_entries(
        1,
        3,
        vec![
            poly_from::<F>(&[1, 2, 1]),
            poly_from::<F>(&[3, 1]),
            Polynomial::zero(),
        ],
    )
    .unwrap();
    let mut out = sentinel::<F>(3);
    // Intra-row tie: col 0 has deg 2 + shift 0 = 2; col 1 has deg 1 + shift 1 = 2 -> greater column (1).
    let term = row
        .reduce_weak_popov_min_row_into(&[0, 1, 5], &mut ws, &mut out)
        .unwrap()
        .unwrap();
    assert_eq!(
        term,
        PopovLeadingTerm {
            degree: 1,
            column: 1,
            shifted_degree: 2,
        }
    );
    assert_eq!(out, row.row(0).unwrap());
    assert_eq!(ws.reduced_shape(), (1, 3));
    assert_eq!(ws.row_leading_term(0), Some(term));
    assert_eq!(ws.leading_row_for_column(1), Some((0, term)));
    assert_eq!(ws.leading_row_for_column(0), None);
    assert_eq!(ws.row_nonzero_len(0), Some(2));
    assert_eq!(row.rank_weak_popov(&[0, 1, 5]).unwrap(), 1);

    // Single-row degree overflow must fail, invalidate workspace, and leave `out` untouched.
    let saved = sentinel::<F>(3);
    out.clone_from(&saved);
    let err = row
        .reduce_weak_popov_min_row_into(&[usize::MAX, 0, 0], &mut ws, &mut out)
        .unwrap_err();
    assert_eq!(
        err,
        MatrixError::Reduction(ReduceError::DegreeOverflow {
            degree: 2,
            shift: usize::MAX,
        })
    );
    assert_eq!(out, saved);
    assert_eq!(ws.reduced_shape(), (0, 0));
    assert_eq!(ws.min_shifted_row(), None);
    assert_eq!(ws.row_leading_term(0), None);
    assert_eq!(ws.leading_row_for_column(1), None);
    assert_eq!(ws.row_nonzero_len(0), None);
    assert!(matches!(
        row.rank_weak_popov(&[usize::MAX, 0, 0]),
        Err(MatrixError::Reduction(ReduceError::DegreeOverflow { .. }))
    ));

    // Subsequent valid call recovers cleanly.
    let recovered = row
        .reduce_weak_popov_min_row_into(&[0, 0, 0], &mut ws, &mut out)
        .unwrap()
        .unwrap();
    assert_eq!(recovered.column, 0);
    assert_eq!(ws.reduced_shape(), (1, 3));
    assert_eq!(out, row.row(0).unwrap());
}

fn check_tie_breaking_and_errors<F: FieldBuffer + PartialEq>() {
    // Inter-row tie: equal shifted_degree (3) picks smaller leading_column (0 over 2),
    // regardless of which row index holds it.
    let tie_a = PolynomialMatrix::from_entries(
        2,
        3,
        vec![
            poly_from::<F>(&[1]),
            Polynomial::zero(),
            poly_from::<F>(&[1, 1]),
            poly_from::<F>(&[1, 0, 0, 1]),
            Polynomial::zero(),
            Polynomial::zero(),
        ],
    )
    .unwrap();
    let shifts = [0, 0, 2];
    let mut ws = ReductionWorkspace::<F>::new();
    let mut out = sentinel::<F>(3);
    let term_a = tie_a
        .reduce_weak_popov_min_row_into(&shifts, &mut ws, &mut out)
        .unwrap()
        .unwrap();
    assert_eq!(
        term_a,
        PopovLeadingTerm {
            degree: 3,
            column: 0,
            shifted_degree: 3,
        }
    );
    assert_eq!(out, tie_a.row(1).unwrap());
    assert_eq!(ws.leading_row_for_column(0), Some((1, term_a)));
    assert_eq!(
        ws.leading_row_for_column(2),
        Some((
            0,
            PopovLeadingTerm {
                degree: 1,
                column: 2,
                shifted_degree: 3,
            }
        ))
    );
    assert_eq!(ws.leading_row_for_column(1), None);

    // Swap rows so smaller leading column sits in row 0.
    let tie_b = PolynomialMatrix::from_entries(
        2,
        3,
        vec![
            poly_from::<F>(&[1, 0, 0, 1]),
            Polynomial::zero(),
            Polynomial::zero(),
            poly_from::<F>(&[1]),
            Polynomial::zero(),
            poly_from::<F>(&[1, 1]),
        ],
    )
    .unwrap();
    let term_b = tie_b
        .reduce_weak_popov_min_row_into(&shifts, &mut ws, &mut out)
        .unwrap()
        .unwrap();
    assert_eq!(term_b, term_a);
    assert_eq!(out, tie_b.row(0).unwrap());

    // Prefix export: reject trailing nonzero columns without mutating `out`.
    let mut short_out = sentinel::<F>(2);
    let saved_short = short_out.clone();
    assert!(matches!(
        ws.export_row_prefix_into(1, &mut short_out),
        Err(MatrixError::DimensionMismatch {
            expected: 3,
            found: 2,
            ..
        })
    ));
    assert_eq!(short_out, saved_short);

    // Prefix export: reject length > columns without mutating `out`.
    let mut long_out = sentinel::<F>(4);
    let saved_long = long_out.clone();
    assert!(matches!(
        ws.export_row_prefix_into(0, &mut long_out),
        Err(MatrixError::DimensionMismatch {
            expected: 3,
            found: 4,
            ..
        })
    ));
    assert_eq!(long_out, saved_long);

    // Prefix export: exact nonzero length succeeds and clears interior zeros.
    let mut exact_out = sentinel::<F>(1);
    ws.export_row_prefix_into(0, &mut exact_out).unwrap();
    assert_eq!(exact_out, [poly_from::<F>(&[1, 0, 0, 1])]);
    let mut wider_out = sentinel::<F>(2);
    ws.export_row_prefix_into(0, &mut wider_out).unwrap();
    assert_eq!(
        wider_out,
        [poly_from::<F>(&[1, 0, 0, 1]), Polynomial::zero()]
    );

    // `export_row_into` checks length and bounds before mutating `out`.
    assert!(matches!(
        ws.export_row_into(0, &mut short_out),
        Err(MatrixError::DimensionMismatch {
            expected: 3,
            found: 2,
            ..
        })
    ));
    assert_eq!(short_out, saved_short);
    assert!(matches!(
        ws.export_row_into(2, &mut out),
        Err(MatrixError::IndexOutOfBounds {
            row: 2,
            column: 0,
            rows: 2,
            columns: 3,
        })
    ));

    // Wrapper validation runs before touching `workspace` or `out`.
    let saved_out = sentinel::<F>(3);
    out.clone_from(&saved_out);
    assert_eq!(
        tie_b
            .reduce_weak_popov_min_row_into(&[0, 1], &mut ws, &mut out)
            .unwrap_err(),
        MatrixError::ShiftCount {
            columns: 3,
            shifts: 2,
        }
    );
    assert_eq!(out, saved_out);
    assert_eq!(ws.reduced_shape(), (2, 3));

    assert!(matches!(
        tie_b.reduce_weak_popov_min_row_into(&shifts, &mut ws, &mut short_out),
        Err(MatrixError::DimensionMismatch {
            expected: 3,
            found: 2,
            ..
        })
    ));
    assert_eq!(short_out, saved_short);
    assert_eq!(ws.reduced_shape(), (2, 3));

    // Direct `workspace.reduce_weak_popov` with wrong shift count invalidates workspace.
    assert_eq!(
        ws.reduce_weak_popov(&tie_b, &[0]).unwrap_err(),
        MatrixError::ShiftCount {
            columns: 3,
            shifts: 1,
        }
    );
    assert_eq!(ws.reduced_shape(), (0, 0));

    // Multi-row degree overflow also invalidates workspace cleanly and recovers.
    let overflow_err = ws
        .reduce_weak_popov(&tie_b, &[0, 0, usize::MAX])
        .unwrap_err();
    assert!(matches!(
        overflow_err,
        MatrixError::Reduction(ReduceError::DegreeOverflow { .. })
    ));
    assert_eq!(ws.reduced_shape(), (0, 0));
    ws.reduce_weak_popov(&tie_b, &shifts).unwrap();
    assert_eq!(ws.reduced_shape(), (2, 3));

    // `retained_bytes` increases when row_leading grows even if columns stay fixed.
    let bytes_2 = ws.retained_bytes();
    let taller = PolynomialMatrix::<F>::zeros(16, 3).unwrap();
    ws.reduce_weak_popov(&taller, &shifts).unwrap();
    assert!(ws.retained_bytes() > bytes_2);
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn check_differential_and_rank<F: FieldBuffer + PartialEq>(seed: &mut u64) {
    let mut ws = ReductionWorkspace::<F>::new();
    for (rows, columns) in [(2, 2), (3, 4), (4, 3), (5, 4), (4, 5)] {
        let mut entries = Vec::with_capacity(rows * columns);
        for _ in 0..rows * columns {
            let r = next_u64(seed);
            let len = if r.is_multiple_of(4) {
                0
            } else {
                1 + usize::try_from(r % 7).unwrap()
            };
            let coeffs: Vec<Elem<F>> = (0..len)
                .map(|_| F::decode(&next_u64(seed).to_le_bytes()[..F::BYTES]))
                .collect();
            entries.push(Polynomial::from_coefficients(&coeffs).unwrap());
        }
        let matrix = PolynomialMatrix::from_entries(rows, columns, entries).unwrap();
        let shifts: Vec<usize> = (0..columns)
            .map(|_| usize::try_from(next_u64(seed) % 6).unwrap())
            .collect();

        let mut expected = matrix.clone();
        expected.reduce_weak_popov(&shifts).unwrap();
        let expected_min = manual_min_shifted_row(&expected, &shifts);
        let expected_rank = (0..rows)
            .filter(|&row| expected.row(row).unwrap().iter().any(|p| !p.is_zero()))
            .count();

        ws.reduce_weak_popov(&matrix, &shifts).unwrap();
        assert_eq!(ws.reduced_shape(), (rows, columns));
        assert_eq!(ws.min_shifted_row(), expected_min);
        assert_eq!(matrix.rank_weak_popov(&shifts).unwrap(), expected_rank);

        let mut out = sentinel::<F>(columns);
        let wrapper_min = matrix
            .reduce_weak_popov_min_row_into(&shifts, &mut ws, &mut out)
            .unwrap();
        assert_eq!(wrapper_min, expected_min.map(|(_, term)| term));
        if let Some((exp_row, exp_term)) = expected_min {
            assert_eq!(out, expected.row(exp_row).unwrap());
            assert_eq!(ws.row_leading_term(exp_row), Some(exp_term));
            assert_eq!(
                ws.leading_row_for_column(exp_term.column),
                Some((exp_row, exp_term))
            );
            let expected_len = expected
                .row(exp_row)
                .unwrap()
                .iter()
                .rposition(|p| !p.is_zero())
                .map_or(0, |idx| idx + 1);
            assert_eq!(ws.row_nonzero_len(exp_row), Some(expected_len));
            let mut prefix = sentinel::<F>(expected_len);
            ws.export_row_prefix_into(exp_row, &mut prefix).unwrap();
            assert_eq!(prefix, &expected.row(exp_row).unwrap()[..expected_len]);
        }
    }

    // Rank-deficient matrix: duplicated row collapses to rank 1.
    let base_row = [poly_from::<F>(&[1, 2]), poly_from::<F>(&[3, 1, 1])];
    let dup = PolynomialMatrix::from_entries(
        3,
        2,
        vec![
            base_row[0].clone(),
            base_row[1].clone(),
            base_row[0].clone(),
            base_row[1].clone(),
            Polynomial::zero(),
            Polynomial::zero(),
        ],
    )
    .unwrap();
    assert_eq!(dup.rank_weak_popov(&[0, 1]).unwrap(), 1);
    assert!(matches!(
        dup.rank_weak_popov(&[0]),
        Err(MatrixError::ShiftCount {
            columns: 2,
            shifts: 1,
        })
    ));
}

#[test]
fn staged_inspection_min_row_and_rank_across_fields() {
    let mut seed = 0x5EED_C0DE_1234_5678u64;
    check_empty_and_zero_shapes::<Gf8B>();
    check_single_row_and_overflow_recovery::<Gf8B>();
    check_tie_breaking_and_errors::<Gf8B>();
    check_differential_and_rank::<Gf8B>(&mut seed);

    check_empty_and_zero_shapes::<Gf16>();
    check_single_row_and_overflow_recovery::<Gf16>();
    check_tie_breaking_and_errors::<Gf16>();
    check_differential_and_rank::<Gf16>(&mut seed);

    check_empty_and_zero_shapes::<Mersenne31>();
    check_single_row_and_overflow_recovery::<Mersenne31>();
    check_tie_breaking_and_errors::<Mersenne31>();
    check_differential_and_rank::<Mersenne31>(&mut seed);

    check_empty_and_zero_shapes::<Goldilocks>();
    check_single_row_and_overflow_recovery::<Goldilocks>();
    check_tie_breaking_and_errors::<Goldilocks>();
    check_differential_and_rank::<Goldilocks>(&mut seed);
}
