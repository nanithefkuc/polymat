//! Public-API basis workloads on representative small shapes.
//!
//! Small dense matrices with nonuniform shifts and per-column orders stand
//! in for interpolation-module geometry; they are approximations, not
//! wired engine plans. The workloads time the module operations a consumer
//! calls without claiming decoder throughput.

use core::time::Duration;
use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fgf::{
    Elem, FieldBuffer, FieldElem, FiniteField, binary, binary::BinaryField, extension::Extension,
};
use poly_ring::poly::{Polynomial, series_divide};
use polymat::{InterpolationConstraint, PolynomialMatrix};

type Gf8B = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;
type Gf16 = FiniteField<2, 16, Extension<binary::Rijndael16, 2>>;

fn dense<F: FieldBuffer>(rows: usize, columns: usize, seed: &mut u64) -> PolynomialMatrix<F> {
    let mut entries = Vec::with_capacity(rows * columns);
    for _ in 0..rows * columns {
        let degree = (*seed % 8) as usize;
        *seed = seed.wrapping_add(1);
        let mut coefficients = Vec::with_capacity(degree + 1);
        for _ in 0..=degree {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bytes = seed.to_le_bytes();
            coefficients.push(F::decode(&bytes[..F::BYTES]));
        }
        entries.push(Polynomial::from_coefficients(&coefficients).unwrap());
    }
    PolynomialMatrix::from_entries(rows, columns, entries).unwrap()
}

fn shifts(columns: usize, stride: usize) -> Vec<usize> {
    (0..columns).map(|column| column * stride).collect()
}

fn gs_module<F: FieldBuffer + BinaryField>() -> PolynomialMatrix<F> {
    let one = Elem::<F>::ONE;
    let mut vanishing = Polynomial::<F>::one().unwrap();
    for point in 0..32 {
        vanishing = vanishing
            .multiply_x_plus(Elem::<F>::from_index(point).unwrap())
            .unwrap();
    }
    let received = Polynomial::from_coefficients(&core::array::from_fn::<_, 32, _>(|degree| {
        Elem::<F>::from_index((13 * degree as u128 + 7) % 251 + 1).unwrap()
    }))
    .unwrap();
    let received_squared = received.multiply(&received).unwrap();
    let mut entries = vec![Polynomial::zero(); 16];
    entries[0] = vanishing.multiply(&vanishing).unwrap();
    entries[4] = vanishing.multiply(&received).unwrap();
    entries[5] = vanishing;
    entries[8] = received_squared.clone();
    entries[10] = Polynomial::constant(one).unwrap();
    entries[13] = received_squared;
    entries[15] = Polynomial::constant(one).unwrap();
    PolynomialMatrix::from_entries(4, 4, entries).unwrap()
}

fn run_field<F: FieldBuffer + BinaryField>(criterion: &mut Criterion, name: &str) {
    let mut group = criterion.benchmark_group(format!("basis/{name}"));
    group.measurement_time(Duration::from_secs(2));
    // Consumer interpolation geometry: small multiplicity module.
    let mut seed = 0x1234_5678_9abc_def0;
    let basis = dense::<F>(3, 4, &mut seed);
    let shifts = shifts(4, 3);
    group.throughput(Throughput::Elements(12));
    group.bench_function(BenchmarkId::new("weak_popov", "3x4"), |bencher| {
        bencher.iter(|| {
            let mut work = basis.clone();
            work.reduce_weak_popov(&shifts).unwrap();
            black_box(work);
        });
    });
    // Coupled-congruence shape: taller module with per-column orders.
    let coupled = dense::<F>(4, 3, &mut seed);
    let orders = [4, 3, 5];
    group.bench_function(BenchmarkId::new("approximant", "4x3"), |bencher| {
        bencher.iter(|| {
            let result = coupled.approximant_basis(&orders, &[0, 0, 0, 0]).unwrap();
            black_box(result);
        });
    });
    let interpolation_shifts = [0, 2, 4];
    let constraints = [
        InterpolationConstraint::new(Elem::<F>::ZERO, 0, 4),
        InterpolationConstraint::new(Elem::<F>::ONE, 0, 3),
        InterpolationConstraint::new(Elem::<F>::ONE, 1, 4),
    ];
    group.bench_function(BenchmarkId::new("interpolation", "3x4"), |bencher| {
        bencher.iter(|| {
            black_box(
                basis
                    .interpolation_basis(black_box(&constraints), &interpolation_shifts)
                    .unwrap(),
            );
        });
    });
    // Canonical form on the same interpolation geometry.
    group.bench_function(BenchmarkId::new("popov", "3x4"), |bencher| {
        bencher.iter(|| {
            let mut work = basis.clone();
            work.reduce_popov(&shifts).unwrap();
            black_box(work);
        });
    });
    // Unreduced membership maps the witness back to the original rows.
    let target = basis.row(0).unwrap().to_vec();
    group.bench_function(BenchmarkId::new("membership-unreduced", "3x4"), |bencher| {
        bencher.iter(|| {
            black_box(
                basis
                    .membership_weak_popov(&target, &shifts)
                    .unwrap()
                    .unwrap(),
            );
        });
    });
    // Shifted kernel basis indexed on the kernel coordinates.
    group.bench_function(BenchmarkId::new("left-kernel-shifted", "3x4"), |bencher| {
        bencher.iter(|| {
            black_box(basis.left_kernel_weak_popov(&[0, 1, 2]).unwrap());
        });
    });
    // Complete scalar Padé selection over the approximant basis.
    let series = basis.entry(0, 0).unwrap().clone();
    group.bench_function(BenchmarkId::new("pade-complete", "order-4"), |bencher| {
        bencher.iter(|| {
            black_box(PolynomialMatrix::<F>::pade_relation(&series, 4, 1).unwrap());
        });
    });
    let order = 16;
    let degree = 4;
    let denominator = Polynomial::from_coefficients(&[Elem::<F>::ONE, Elem::<F>::ONE]).unwrap();
    let series: Vec<_> = coupled
        .row(0)
        .unwrap()
        .iter()
        .map(|numerator| series_divide(numerator, &denominator, order).unwrap())
        .collect();
    let witness = PolynomialMatrix::<F>::simultaneous_pade(&series, order, degree)
        .unwrap()
        .unwrap();
    for (input, relation) in series.iter().zip(&witness) {
        assert!(!relation.denominator.is_zero());
        assert!(relation.denominator.degree().unwrap() <= degree);
        assert!(
            relation
                .numerator
                .degree()
                .is_none_or(|d| d < order - degree)
        );
        assert_eq!(relation.denominator, witness[0].denominator);
        assert_eq!(
            input
                .multiply_truncated(&relation.denominator, order)
                .unwrap(),
            relation.numerator
        );
    }
    group.bench_function(
        BenchmarkId::new("simultaneous-pade", "3-series-order-16"),
        |bencher| {
            bencher.iter(|| {
                black_box(
                    PolynomialMatrix::<F>::simultaneous_pade(black_box(&series), order, degree)
                        .unwrap()
                        .unwrap(),
                );
            });
        },
    );
    let module = gs_module::<F>();
    let module_shifts = [0, 10, 20, 30];
    let mut reduced = module.clone();
    reduced.reduce_weak_popov(&module_shifts).unwrap();
    assert!(reduced.is_weak_popov(&module_shifts));
    group.throughput(Throughput::Elements(16));
    group.bench_function(BenchmarkId::new("gs-module", "n32-m2-ell3"), |bencher| {
        bencher.iter_batched(
            || module.clone(),
            |mut work| {
                work.reduce_weak_popov(black_box(&module_shifts)).unwrap();
                black_box(work)
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

fn basis(criterion: &mut Criterion) {
    run_field::<Gf8B>(criterion, "gf8");
    run_field::<Gf16>(criterion, "gf16");
    min_row_export::run(criterion);
    #[cfg(feature = "internals")]
    reference_controls::run(criterion);
}

/// Paired comparison between full-matrix export (`reduce_weak_popov_scratch`
/// plus scanning the exported matrix for the minimum shifted row) and
/// single-row export (`reduce_weak_popov_min_row_into`) on lower-triangular
/// GS-shaped modules.
///
/// Warm arms reset matrix entries outside the timed region so retained buffer
/// capacities exclude upper-triangular allocation noise; cold arms clone the
/// lower-triangular input (and pass a fresh zero output row) outside the timed
/// region to reflect un-warmed export allocation savings.
mod min_row_export {
    use super::{Gf16, shifts};
    use core::cell::RefCell;
    use core::time::Duration;
    use criterion::{BatchSize, BenchmarkId, Criterion};
    use fgf::{Elem, FieldBuffer, FieldElem, binary::BinaryField};
    use poly_ring::poly::Polynomial;
    use polymat::{PolynomialMatrix, PopovLeadingTerm, ReductionWorkspace};
    use std::hint::black_box;

    fn gs_module_m2<F: FieldBuffer + BinaryField>(
        points: usize,
        received_degree: usize,
        list_size: usize,
    ) -> PolynomialMatrix<F> {
        let size = list_size + 1;
        let one = Elem::<F>::ONE;
        let mut vanishing = Polynomial::<F>::one().unwrap();
        for point in 0..points {
            vanishing = vanishing
                .multiply_x_plus(Elem::<F>::from_index(point as u128).unwrap())
                .unwrap();
        }
        let received_coefficients: Vec<_> = (0..=received_degree)
            .map(|degree| Elem::<F>::from_index((13 * degree as u128 + 7) % 251 + 1).unwrap())
            .collect();
        let received = Polynomial::from_coefficients(&received_coefficients).unwrap();
        let received_squared = received.multiply(&received).unwrap();
        let mut entries = vec![Polynomial::zero(); size * size];
        entries[0] = vanishing.multiply(&vanishing).unwrap();
        if size > 1 {
            entries[size] = vanishing.multiply(&received).unwrap();
            entries[size + 1] = vanishing;
        }
        for row in 2..size {
            entries[row * size + (row - 2)] = received_squared.clone();
            entries[row * size + row] = Polynomial::constant(one).unwrap();
        }
        PolynomialMatrix::from_entries(size, size, entries).unwrap()
    }

    fn reset_matrix<F: FieldBuffer>(
        target: &mut PolynomialMatrix<F>,
        source: &PolynomialMatrix<F>,
    ) {
        target.clear_entries();
        let (rows, columns) = source.shape();
        for row in 0..rows {
            for column in 0..columns {
                target
                    .assign_entry(row, column, source.entry(row, column).unwrap())
                    .unwrap();
            }
        }
    }

    fn scan_min_shifted_row<F: FieldBuffer>(
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) -> Option<(usize, PopovLeadingTerm)> {
        let (rows, columns) = matrix.shape();
        let mut best: Option<(usize, PopovLeadingTerm)> = None;
        for row in 0..rows {
            let entries = matrix.row(row)?;
            let mut lead: Option<PopovLeadingTerm> = None;
            for (column, (entry, &shift)) in entries.iter().take(columns).zip(shifts).enumerate() {
                let Some(degree) = entry.degree() else {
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

    fn bench_pair<F: FieldBuffer + PartialEq>(
        group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
        label: &str,
        module: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) {
        let columns = module.shape().1;
        let mut ws = ReductionWorkspace::<F>::new();
        let mut warm_mat = module.clone();
        warm_mat.reduce_weak_popov_scratch(shifts, &mut ws).unwrap();
        let (expected_row, expected_term) = scan_min_shifted_row(&warm_mat, shifts).unwrap();
        let expected = warm_mat.row(expected_row).unwrap().to_vec();
        reset_matrix(&mut warm_mat, module);

        let mut warm_out = vec![Polynomial::zero(); columns];
        let got = module
            .reduce_weak_popov_min_row_into(shifts, &mut ws, &mut warm_out)
            .unwrap();
        assert_eq!(got, Some(expected_term));
        assert_eq!(warm_out, expected);

        let warm_cell = RefCell::new(warm_mat);
        let ws_warm = RefCell::new(ws);
        let out_cell = RefCell::new(warm_out);
        group.bench_function(
            BenchmarkId::new(format!("{label}_warm"), "full_export"),
            |bencher| {
                bencher.iter_batched(
                    || reset_matrix(&mut warm_cell.borrow_mut(), module),
                    |()| {
                        let mut mat = warm_cell.borrow_mut();
                        let mut ws = ws_warm.borrow_mut();
                        mat.reduce_weak_popov_scratch(black_box(shifts), black_box(&mut ws))
                            .unwrap();
                        black_box(scan_min_shifted_row(&mat, black_box(shifts)));
                    },
                    BatchSize::PerIteration,
                );
            },
        );
        group.bench_function(
            BenchmarkId::new(format!("{label}_warm"), "min_row_export"),
            |bencher| {
                bencher.iter_batched(
                    || {
                        for entry in out_cell.borrow_mut().iter_mut() {
                            entry.set_zero();
                        }
                    },
                    |()| {
                        let mut ws = ws_warm.borrow_mut();
                        let mut out = out_cell.borrow_mut();
                        black_box(
                            module
                                .reduce_weak_popov_min_row_into(
                                    black_box(shifts),
                                    black_box(&mut ws),
                                    black_box(&mut out),
                                )
                                .unwrap(),
                        );
                    },
                    BatchSize::PerIteration,
                );
            },
        );

        let mut ws_cold = ws_warm.into_inner();
        group.bench_function(
            BenchmarkId::new(format!("{label}_cold"), "full_export"),
            |bencher| {
                bencher.iter_batched(
                    || module.clone(),
                    |mut work| {
                        work.reduce_weak_popov_scratch(black_box(shifts), black_box(&mut ws_cold))
                            .unwrap();
                        black_box(scan_min_shifted_row(&work, black_box(shifts)));
                    },
                    BatchSize::SmallInput,
                );
            },
        );
        group.bench_function(
            BenchmarkId::new(format!("{label}_cold"), "min_row_export"),
            |bencher| {
                bencher.iter_batched(
                    || vec![Polynomial::zero(); columns],
                    |mut out| {
                        black_box(
                            module
                                .reduce_weak_popov_min_row_into(
                                    black_box(shifts),
                                    black_box(&mut ws_cold),
                                    black_box(&mut out),
                                )
                                .unwrap(),
                        );
                    },
                    BatchSize::SmallInput,
                );
            },
        );
    }

    pub(super) fn run(criterion: &mut Criterion) {
        let mut group = criterion.benchmark_group("min_row_export/gf16");
        group.measurement_time(Duration::from_secs(2));

        let gs32 = gs_module_m2::<Gf16>(32, 31, 3);
        let s32 = shifts(4, 10);
        bench_pair(&mut group, "gs_module_n32_ell3", &gs32, &s32);

        let gs128 = gs_module_m2::<Gf16>(128, 127, 3);
        let s128 = shifts(4, 40);
        bench_pair(&mut group, "gs_module_n128_ell3", &gs128, &s128);

        let gs64_l7 = gs_module_m2::<Gf16>(64, 63, 7);
        let s64_l7 = shifts(8, 20);
        bench_pair(&mut group, "gs_module_n64_ell7", &gs64_l7, &s64_l7);

        group.finish();
    }
}

/// Slab and reference-control benchmarks beside the promoted public paths.
///
/// Every arm clones its input outside the timed region, so a timed region
/// holds only the reduction or the basis construction. The `reference` arm
/// times the internals owned per-entry controls, the `public` arm the
/// promoted public methods, and the `warm` arm the slab reducers sharing
/// one pre-warmed [`SlabWorkspace`] across all iterations.
#[cfg(feature = "internals")]
mod reference_controls {
    use super::{Gf8B, Gf16, shifts};
    use core::time::Duration;
    use criterion::{BatchSize, BenchmarkGroup, BenchmarkId, Criterion};
    use fgf::{Elem, FieldBuffer, FieldElem, binary::BinaryField, prime::Mersenne31};
    use poly_ring::poly::Polynomial;
    use polymat::PolynomialMatrix;
    use polymat::internals::{
        SlabWorkspace, approximant_basis_scalar_reference, reduce_weak_popov_owned_reference,
        reduce_weak_popov_slab_scratch, reduce_weak_popov_tracked_owned_reference,
        reduce_weak_popov_tracked_slab_scratch,
    };
    use std::hint::black_box;

    fn next_elem<F: FieldBuffer>(seed: &mut u64) -> Elem<F> {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        F::decode(&seed.to_le_bytes()[..F::BYTES])
    }

    fn polynomial<F: FieldBuffer>(coefficients: &[Elem<F>]) -> Polynomial<F> {
        Polynomial::from_coefficients(coefficients).unwrap()
    }

    /// Polynomial of degree exactly `degree`.
    fn exact_degree<F: FieldBuffer>(degree: usize, seed: &mut u64) -> Polynomial<F> {
        let mut coefficients: Vec<_> = (0..degree).map(|_| next_elem::<F>(seed)).collect();
        coefficients.push(Elem::<F>::ONE);
        polynomial(&coefficients)
    }

    /// Dense matrix whose every entry has degree exactly `degree`.
    fn dense_degree<F: FieldBuffer>(
        rows: usize,
        columns: usize,
        degree: usize,
        seed: &mut u64,
    ) -> PolynomialMatrix<F> {
        let mut entries = Vec::with_capacity(rows * columns);
        for _ in 0..rows * columns {
            entries.push(exact_degree(degree, seed));
        }
        PolynomialMatrix::from_entries(rows, columns, entries).unwrap()
    }

    /// One-point multiplicity module over `points` evaluation points, whose
    /// received word has degree `received_degree`.
    fn gs_module_points<F: FieldBuffer + BinaryField>(
        points: usize,
        received_degree: usize,
    ) -> PolynomialMatrix<F> {
        let one = Elem::<F>::ONE;
        let mut vanishing = Polynomial::<F>::one().unwrap();
        for point in 0..points {
            vanishing = vanishing
                .multiply_x_plus(Elem::<F>::from_index(point as u128).unwrap())
                .unwrap();
        }
        let received_coefficients: Vec<_> = (0..=received_degree)
            .map(|degree| Elem::<F>::from_index((13 * degree as u128 + 7) % 251 + 1).unwrap())
            .collect();
        let received = polynomial(&received_coefficients);
        let received_squared = received.multiply(&received).unwrap();
        let mut entries = vec![Polynomial::zero(); 16];
        entries[0] = vanishing.multiply(&vanishing).unwrap();
        entries[4] = vanishing.multiply(&received).unwrap();
        entries[5] = vanishing;
        entries[8] = received_squared.clone();
        entries[10] = polynomial(&[one]);
        entries[13] = received_squared;
        entries[15] = polynomial(&[one]);
        PolynomialMatrix::from_entries(4, 4, entries).unwrap()
    }

    /// 4-by-5 matrix whose middle column is wide in one row only.
    fn skewed_middle<F: FieldBuffer>(seed: &mut u64) -> PolynomialMatrix<F> {
        let mut entries = Vec::with_capacity(20);
        for row in 0..4 {
            for column in 0..5 {
                let entry = match (row, column) {
                    (0, 2) => exact_degree(64, seed),
                    (_, 2) => Polynomial::zero(),
                    _ => exact_degree(7, seed),
                };
                entries.push(entry);
            }
        }
        PolynomialMatrix::from_entries(4, 5, entries).unwrap()
    }

    type WallGroup<'a> = BenchmarkGroup<'a, criterion::measurement::WallTime>;

    fn bench_reference<F: FieldBuffer>(
        group: &mut WallGroup<'_>,
        id: &str,
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) {
        group.bench_function(BenchmarkId::new(id, "reference"), |bencher| {
            bencher.iter_batched(
                || matrix.clone(),
                |mut work| {
                    reduce_weak_popov_owned_reference(&mut work, shifts).unwrap();
                    black_box(work);
                },
                BatchSize::SmallInput,
            );
        });
    }

    fn bench_public<F: FieldBuffer>(
        group: &mut WallGroup<'_>,
        id: &str,
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) {
        group.bench_function(BenchmarkId::new(id, "public"), |bencher| {
            bencher.iter_batched(
                || matrix.clone(),
                |mut work| {
                    work.reduce_weak_popov(shifts).unwrap();
                    black_box(work);
                },
                BatchSize::SmallInput,
            );
        });
    }

    fn bench_warm<F: FieldBuffer>(
        group: &mut WallGroup<'_>,
        id: &str,
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) {
        let mut workspace = SlabWorkspace::<F>::new();
        reduce_weak_popov_slab_scratch(&mut matrix.clone(), shifts, &mut workspace).unwrap();
        group.bench_function(BenchmarkId::new(id, "warm"), |bencher| {
            bencher.iter_batched(
                || matrix.clone(),
                |mut work| {
                    reduce_weak_popov_slab_scratch(&mut work, shifts, &mut workspace).unwrap();
                    black_box(work);
                },
                BatchSize::SmallInput,
            );
        });
    }

    fn bench_tracked_reference<F: FieldBuffer>(
        group: &mut WallGroup<'_>,
        id: &str,
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) {
        group.bench_function(BenchmarkId::new(id, "reference"), |bencher| {
            bencher.iter_batched(
                || matrix.clone(),
                |mut work| {
                    let witness =
                        reduce_weak_popov_tracked_owned_reference(&mut work, shifts).unwrap();
                    black_box((work, witness));
                },
                BatchSize::SmallInput,
            );
        });
    }

    fn bench_tracked_public<F: FieldBuffer>(
        group: &mut WallGroup<'_>,
        id: &str,
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) {
        group.bench_function(BenchmarkId::new(id, "public"), |bencher| {
            bencher.iter_batched(
                || matrix.clone(),
                |mut work| {
                    let witness = work.reduce_weak_popov_tracked(shifts).unwrap();
                    black_box((work, witness));
                },
                BatchSize::SmallInput,
            );
        });
    }

    fn bench_tracked_warm<F: FieldBuffer>(
        group: &mut WallGroup<'_>,
        id: &str,
        matrix: &PolynomialMatrix<F>,
        shifts: &[usize],
    ) {
        let mut workspace = SlabWorkspace::<F>::new();
        reduce_weak_popov_tracked_slab_scratch(&mut matrix.clone(), shifts, &mut workspace)
            .unwrap();
        group.bench_function(BenchmarkId::new(id, "warm"), |bencher| {
            bencher.iter_batched(
                || matrix.clone(),
                |mut work| {
                    let witness =
                        reduce_weak_popov_tracked_slab_scratch(&mut work, shifts, &mut workspace)
                            .unwrap();
                    black_box((work, witness));
                },
                BatchSize::SmallInput,
            );
        });
    }

    fn bench_approximant<F: FieldBuffer>(
        group: &mut WallGroup<'_>,
        id: &str,
        matrix: &PolynomialMatrix<F>,
        orders: &[usize],
        shifts: &[usize],
    ) {
        group.bench_function(BenchmarkId::new(id, "reference"), |bencher| {
            bencher.iter(|| {
                black_box(approximant_basis_scalar_reference(matrix, orders, shifts).unwrap());
            });
        });
        group.bench_function(BenchmarkId::new(id, "public"), |bencher| {
            bencher.iter(|| {
                black_box(matrix.approximant_basis(orders, shifts).unwrap());
            });
        });
    }

    /// Field-generic workloads: tracked reduction and the approximant order sweep.
    fn run_field<F: FieldBuffer>(criterion: &mut Criterion, name: &str) {
        let mut group = criterion.benchmark_group(format!("reference/{name}"));
        group.measurement_time(Duration::from_secs(2));
        let mut seed = 0x0d5e_7c3a_1b2f_4691;

        // Tracked reduction on a square degree-16 module.
        let tracked = dense_degree::<F>(4, 4, 16, &mut seed);
        let tracked_shifts = shifts(4, 4);
        bench_tracked_reference(&mut group, "tracked_4x4_deg16", &tracked, &tracked_shifts);
        bench_tracked_public(&mut group, "tracked_4x4_deg16", &tracked, &tracked_shifts);
        bench_tracked_warm(&mut group, "tracked_4x4_deg16", &tracked, &tracked_shifts);

        // Approximant order sweep on a tall module.
        let coupled = dense_degree::<F>(4, 3, 7, &mut seed);
        bench_approximant(
            &mut group,
            "approximant_4x3_ord16",
            &coupled,
            &[16; 3],
            &[0; 4],
        );
        bench_approximant(
            &mut group,
            "approximant_4x3_ord64",
            &coupled,
            &[64; 3],
            &[0; 4],
        );
        group.finish();
    }

    /// Binary-field workloads: small dense reduction and the multiplicity module.
    fn run_binary_field<F: FieldBuffer + BinaryField>(criterion: &mut Criterion, name: &str) {
        let mut group = criterion.benchmark_group(format!("reference/{name}"));
        group.measurement_time(Duration::from_secs(2));
        let mut seed = 0x0d5e_7c3a_1b2f_4691;

        let basis = dense_degree::<F>(3, 4, 7, &mut seed);
        let basis_shifts = shifts(4, 3);
        bench_reference(&mut group, "weak_popov_3x4", &basis, &basis_shifts);
        bench_public(&mut group, "weak_popov_3x4", &basis, &basis_shifts);

        let module_shifts = [0, 10, 20, 30];
        let module = gs_module_points::<F>(32, 31);
        bench_reference(&mut group, "gs_module_n32_ell3", &module, &module_shifts);
        bench_public(&mut group, "gs_module_n32_ell3", &module, &module_shifts);
        bench_warm(&mut group, "gs_module_n32_ell3", &module, &module_shifts);
        group.finish();
    }

    /// GF(2^16)-only workloads: the wide multiplicity module, a module whose
    /// received word is far shorter than its vanishing polynomial, and the
    /// skewed column.
    fn run_gf16(criterion: &mut Criterion) {
        let mut group = criterion.benchmark_group("reference/gf16");
        group.measurement_time(Duration::from_secs(2));
        let mut seed = 0x0d5e_7c3a_1b2f_4691;

        // Received word of degree one below the point count, with shifts
        // spanning the received degree.
        let wide_shifts = [0, 40, 80, 120];
        let wide = gs_module_points::<Gf16>(128, 127);
        bench_reference(&mut group, "gs_module_n128_ell3", &wide, &wide_shifts);
        bench_warm(&mut group, "gs_module_n128_ell3", &wide, &wide_shifts);

        // Same vanishing polynomial with the short received word: slab windows
        // are padded far past the live entries.
        let padded_shifts = [0, 10, 20, 30];
        let padded = gs_module_points::<Gf16>(128, 31);
        bench_reference(&mut group, "padding_stress_n128", &padded, &padded_shifts);
        bench_warm(&mut group, "padding_stress_n128", &padded, &padded_shifts);

        let skewed = skewed_middle::<Gf16>(&mut seed);
        let skewed_shifts = shifts(5, 1);
        bench_reference(&mut group, "skewed_middle_4x5", &skewed, &skewed_shifts);
        bench_warm(&mut group, "skewed_middle_4x5", &skewed, &skewed_shifts);
        group.finish();
    }

    /// Mersenne31 workload: prime-field reduction on a degree-16 square.
    fn run_prime(criterion: &mut Criterion) {
        let mut group = criterion.benchmark_group("reference/m31");
        group.measurement_time(Duration::from_secs(2));
        let mut seed = 0x0d5e_7c3a_1b2f_4691;
        let prime = dense_degree::<Mersenne31>(4, 4, 16, &mut seed);
        let prime_shifts = shifts(4, 4);
        bench_reference(&mut group, "prime_4x4_deg16", &prime, &prime_shifts);
        bench_warm(&mut group, "prime_4x4_deg16", &prime, &prime_shifts);
        group.finish();
    }

    pub(super) fn run(criterion: &mut Criterion) {
        run_binary_field::<Gf8B>(criterion, "gf8");
        run_field::<Gf8B>(criterion, "gf8");
        run_gf16(criterion);
        run_binary_field::<Gf16>(criterion, "gf16");
        run_field::<Gf16>(criterion, "gf16");
        run_prime(criterion);
        run_field::<Mersenne31>(criterion, "m31");
    }
}
criterion_group!(benches, basis);
criterion_main!(benches);
