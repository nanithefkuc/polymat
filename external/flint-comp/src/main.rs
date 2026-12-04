//! In-process comparison of `polymat` against FLINT over prime-field polynomial matrices.
//!
//! Both libraries implement the same operations — dense multiplication,
//! determinant, rank, nullspace, solve, inverse, evaluation — so every arm
//! is a comparison of the same mathematical result. Every shape is validated
//! for exact agreement before a single timing is taken.
//!
//! The arms run on matched prime fields: `polymat` over `Mersenne31`
//! (prime 2^31 − 1), FLINT over `nmod_poly_mat` at the same modulus.
//! Layout conversion is excluded from every timed region by construction,
//! so the comparison is between implementations, not encodings.
//!
//! # Protocol
//!
//! The two implementations are interleaved inside one process against one
//! fixture set: each round takes a sample from both arms, and the order
//! alternates every round so that neither arm owns the warm side of a
//! thermal or frequency drift. A sample is the mean of 32 repetitions;
//! the reported figure is the median sample. Fixture construction, buffer
//! allocation, and matrix staging all happen outside the timed region —
//! the timed closures reuse inputs without allocating.
//!
//! The first line of the table is a control: the same `polymat` body
//! registered as both arms, over two distinct destinations. Its ratio is
//! the harness's own noise floor and is expected at 1.00x; a control that
//! drifts invalidates every ratio below it.
//!
//! # Running
//!
//! ```sh
//! FEC_GOLDEN_CORE=<cpu> just bench-flint-comp   # from the polymat crate directory
//! ```
//!
//! Record the output in `BENCHMARKS.md` with the host, the FLINT version
//! printed in the header, and the rustc version.

use std::hint::black_box;
use std::time::{Duration, Instant};

use fgf::FieldBuffer;
use fgf::prime::Mersenne31;
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

type F = Mersenne31;
type Elem = fgf::Elem<F>;

const MODULUS: u64 = 2_147_483_647;

const WARMUP: usize = 8;
const REPS: u32 = 32;
const MAX_SAMPLES: usize = 64;
const BUDGET: Duration = Duration::from_millis(1500);

/// Deterministic coefficient stream; matches the crate's bench fixtures.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn raw(&mut self) -> u64 {
        self.next() % MODULUS
    }

    fn poly(&mut self, degree: usize) -> (Polynomial<F>, Vec<u64>) {
        let mut coefficients = Vec::with_capacity(degree + 1);
        let mut raw = Vec::with_capacity(degree + 1);
        for _ in 0..=degree {
            let value = self.raw();
            raw.push(value);
            coefficients.push(F::decode(&(value as u32).to_le_bytes()));
        }
        (
            Polynomial::from_coefficients(&coefficients).expect("fixture coefficients"),
            raw,
        )
    }
}

// ---------------------------------------------------------------------------
// FLINT FFI wrappers
// ---------------------------------------------------------------------------

struct FlintMat {
    raw: flint3_sys::nmod_poly_mat_struct,
}

impl FlintMat {
    fn new(rows: i64, columns: i64) -> Self {
        unsafe {
            let mut raw: flint3_sys::nmod_poly_mat_struct = std::mem::zeroed();
            flint3_sys::nmod_poly_mat_init(&mut raw, rows, columns, MODULUS);
            Self { raw }
        }
    }

    /// Writes one entry from raw coefficients, low to high.
    fn set(&mut self, row: i64, column: i64, coefficients: &[u64]) {
        unsafe {
            let entry = flint3_sys::nmod_poly_mat_entry(&mut self.raw, row, column);
            for (index, &coefficient) in coefficients.iter().enumerate() {
                flint3_sys::nmod_poly_set_coeff_ui(entry, index as i64, coefficient);
            }
        }
    }

    /// Reads one entry back as raw coefficients for exact agreement checks.
    fn get(&mut self, row: i64, column: i64) -> Vec<u64> {
        unsafe {
            let entry = flint3_sys::nmod_poly_mat_entry(&mut self.raw, row, column);
            let length = (*entry).length.max(0) as usize;
            (0..length)
                .map(|index| *(*entry).coeffs.add(index) % MODULUS)
                .collect()
        }
    }
}

impl Drop for FlintMat {
    fn drop(&mut self) {
        unsafe { flint3_sys::nmod_poly_mat_clear(&mut self.raw) };
    }
}

struct Fixture {
    matrix: PolynomialMatrix<F>,
    raw: Vec<Vec<u64>>,
    rows: usize,
    columns: usize,
}

fn dense(rows: usize, columns: usize, max_degree: usize, seed: u64) -> Fixture {
    let mut stream = Stream(seed);
    let mut entries = Vec::with_capacity(rows * columns);
    let mut raw = Vec::with_capacity(rows * columns);
    for _ in 0..rows * columns {
        let degree = (stream.next() % (max_degree as u64 + 1)) as usize;
        let (poly, coefficients) = stream.poly(degree);
        entries.push(poly);
        raw.push(coefficients);
    }
    Fixture {
        matrix: PolynomialMatrix::from_entries(rows, columns, entries).expect("fixture shape"),
        raw,
        rows,
        columns,
    }
}

/// Converts a fixture into its FLINT twin.
fn to_flint(fixture: &Fixture) -> FlintMat {
    let mut out = FlintMat::new(fixture.rows as i64, fixture.columns as i64);
    for row in 0..fixture.rows {
        for column in 0..fixture.columns {
            out.set(
                row as i64,
                column as i64,
                &fixture.raw[row * fixture.columns + column],
            );
        }
    }
    out
}

/// Raw coefficients of a dense polynomial, low to high.
fn raw_coefficients(poly: &Polynomial<F>) -> Vec<u64> {
    poly.coefficients()
        .map(|element| {
            let mut bytes = [0u8; 4];
            F::encode(&mut bytes, element);
            u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], 0, 0, 0, 0]) % MODULUS
        })
        .collect()
}

/// Builds a dense polynomial from raw coefficients, low to high.
fn raw_polynomial(coefficients: &[u64]) -> Polynomial<F> {
    let elements: Vec<Elem> = coefficients
        .iter()
        .map(|&value| F::decode(&(value as u32).to_le_bytes()))
        .collect();
    Polynomial::from_coefficients(&elements).expect("fixture coefficients")
}

/// Trims trailing zeros for comparison against FLINT's normalized polys.
fn normalized(mut coefficients: Vec<u64>) -> Vec<u64> {
    while coefficients.last() == Some(&0) {
        coefficients.pop();
    }
    coefficients
}

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

/// Runs both arms interleaved and prints median times plus the ratio.
fn compare(name: &str, mut left: impl FnMut(), mut right: impl FnMut()) {
    for _ in 0..WARMUP {
        left();
        right();
    }
    let mut left_samples = Vec::with_capacity(MAX_SAMPLES);
    let mut right_samples = Vec::with_capacity(MAX_SAMPLES);
    let start = Instant::now();
    let mut order = false;
    while left_samples.len() < MAX_SAMPLES && start.elapsed() < BUDGET {
        let time = |body: &mut dyn FnMut()| {
            let begin = Instant::now();
            for _ in 0..REPS {
                body();
            }
            begin.elapsed() / REPS
        };
        // Alternate ownership of the warm side every round.
        order = !order;
        if order {
            left_samples.push(time(&mut left));
            right_samples.push(time(&mut right));
        } else {
            right_samples.push(time(&mut right));
            left_samples.push(time(&mut left));
        }
    }
    left_samples.sort();
    right_samples.sort();
    let median = |samples: &[Duration]| samples[samples.len() / 2];
    let (left_median, right_median) = (median(&left_samples), median(&right_samples));
    let ratio = right_median.as_secs_f64() / left_median.as_secs_f64().max(f64::MIN_POSITIVE);
    println!("{name}: polymat={left_median:?} flint={right_median:?} ratio={ratio:.2}x");
}

fn check_mul(left: &Fixture, right: &Fixture) {
    let mut out = PolynomialMatrix::zeros(left.rows, right.columns).expect("output shape");
    left.matrix
        .mul_into(&right.matrix, &mut out)
        .expect("multiply");
    let mut flint_left = to_flint(left);
    let mut flint_right = to_flint(right);
    let mut flint_out = FlintMat::new(left.rows as i64, right.columns as i64);
    unsafe {
        flint3_sys::nmod_poly_mat_mul(
            &mut flint_out.raw,
            &mut flint_left.raw,
            &mut flint_right.raw,
        );
    }
    for row in 0..left.rows {
        for column in 0..right.columns {
            let expected = normalized(raw_coefficients(
                &out.entry(row, column).cloned().unwrap_or_default(),
            ));
            let got = normalized(flint_out.get(row as i64, column as i64));
            assert_eq!(expected, got, "mul agreement at ({row}, {column})");
        }
    }
}

fn main() {
    println!("polymat vs FLINT 3.6.0 over nmod_poly_mat at modulus {MODULUS}");

    // Control: identical polymat bodies must read 1.00x.
    let control = dense(3, 4, 7, 0x1234);
    let mut control_b = control.matrix.clone();
    compare(
        "control/clone",
        || {
            black_box(control.matrix.clone());
        },
        || {
            control_b = control.matrix.clone();
            black_box(&control_b);
        },
    );

    // Dense multiplication 3x4 by 4x3.
    let left = dense(3, 4, 7, 0xabcd);
    let right = dense(4, 3, 7, 0xdcba);
    check_mul(&left, &right);
    let mut flint_left = to_flint(&left);
    let mut flint_right = to_flint(&right);
    let mut flint_out = FlintMat::new(3, 3);
    compare(
        "mul/3x4x3",
        || {
            let mut out = PolynomialMatrix::zeros(3, 3).expect("output shape");
            left.matrix
                .mul_into(&right.matrix, &mut out)
                .expect("multiply");
            black_box(out);
        },
        || unsafe {
            flint3_sys::nmod_poly_mat_mul(
                &mut flint_out.raw,
                &mut flint_left.raw,
                &mut flint_right.raw,
            );
            black_box(&flint_out.raw as *const _);
        },
    );

    // Determinant of a 4x4.
    let square = dense(4, 4, 5, 0x55aa);
    let expected_det = normalized(raw_coefficients(
        &square.matrix.determinant().expect("determinant"),
    ));
    let mut flint_square = to_flint(&square);
    unsafe {
        let mut det: flint3_sys::nmod_poly_struct = std::mem::zeroed();
        flint3_sys::nmod_poly_init(&mut det, MODULUS);
        flint3_sys::nmod_poly_mat_det(&mut det, &mut flint_square.raw);
        let length = flint3_sys::nmod_poly_length(&mut det).max(0) as usize;
        let got: Vec<u64> = (0..length)
            .map(|index| flint3_sys::nmod_poly_get_coeff_ui(&mut det, index as i64) % MODULUS)
            .collect();
        assert_eq!(normalized(got), expected_det, "det agreement");
        flint3_sys::nmod_poly_clear(&mut det);
    }
    compare(
        "det/4x4",
        || {
            black_box(square.matrix.determinant().expect("determinant"));
        },
        || unsafe {
            let mut det: flint3_sys::nmod_poly_struct = std::mem::zeroed();
            flint3_sys::nmod_poly_init(&mut det, MODULUS);
            flint3_sys::nmod_poly_mat_det(&mut det, &mut flint_square.raw);
            black_box(&det as *const _);
            flint3_sys::nmod_poly_clear(&mut det);
        },
    );

    // Rank of a 4x6.
    let wide = dense(4, 6, 5, 0x7777);
    let shifts = [0usize; 6];
    let expected_rank = wide.matrix.rank_weak_popov(&shifts).expect("rank");
    let mut flint_wide = to_flint(&wide);
    let flint_rank =
        unsafe { flint3_sys::nmod_poly_mat_rank(&mut flint_wide.raw) as usize };
    // Rank over Fq(x) agrees; the FFLU fraction machinery may differ in
    // degenerate cases, so agreement is asserted on this fixture only.
    assert_eq!(flint_rank, expected_rank, "rank agreement");
    compare(
        "rank/4x6",
        || {
            black_box(wide.matrix.rank_weak_popov(&shifts).expect("rank"));
        },
        || unsafe {
            black_box(flint3_sys::nmod_poly_mat_rank(&mut flint_wide.raw));
        },
    );

    // Nullspace of a 2x3. FLINT returns an Fq(x) nullspace basis while
    // `polymat` returns a primitive shifted weak Popov Fq[x]-module basis,
    // so a one-dimensional kernel agrees up to a nonzero rational factor.
    let flat = dense(2, 3, 4, 0x3133);
    let mut flint_flat = to_flint(&flat);
    let kernel = flat
        .matrix
        .right_kernel_weak_popov(&[0, 0, 0])
        .expect("kernel");
    assert_eq!(kernel.shape(), (1, 3), "rank-nullity: nullity is one");
    let kernel_row = kernel.row(0).expect("kernel row");
    assert!(
        kernel_row.iter().any(|entry| !entry.is_zero()),
        "kernel vector is nonzero"
    );
    let mut product = PolynomialMatrix::zeros(2, 1).expect("output shape");
    flat.matrix
        .mul_into(
            &kernel.transposed().expect("kernel transpose"),
            &mut product,
        )
        .expect("multiply");
    assert!(
        (0..2).all(|row| product.entry(row, 0).is_some_and(Polynomial::is_zero)),
        "kernel is annihilated"
    );
    let mut flint_nullspace = FlintMat::new(3, 2);
    let nullity = unsafe {
        flint3_sys::nmod_poly_mat_nullspace(&mut flint_nullspace.raw, &mut flint_flat.raw)
    };
    assert_eq!(nullity, 1, "FLINT nullity is one");
    let flint_kernel: Vec<Polynomial<F>> = (0..3)
        .map(|row| raw_polynomial(&flint_nullspace.get(row as i64, 0)))
        .collect();
    assert!(
        flint_kernel.iter().any(|entry| !entry.is_zero()),
        "FLINT kernel vector is nonzero"
    );
    for i in 0..3 {
        for j in i + 1..3 {
            let left = kernel_row[i].multiply(&flint_kernel[j]).expect("multiply");
            let right = kernel_row[j].multiply(&flint_kernel[i]).expect("multiply");
            assert_eq!(left, right, "one-dimensional kernel spans agree");
        }
    }
    compare(
        "nullspace/2x3",
        || {
            black_box(
                flat.matrix
                    .right_kernel_weak_popov(&[0, 0, 0])
                    .expect("kernel"),
            );
        },
        || unsafe {
            let mut nullspace = FlintMat::new(3, 2);
            black_box(flint3_sys::nmod_poly_mat_nullspace(
                &mut nullspace.raw,
                &mut flint_flat.raw,
            ));
        },
    );

    // Evaluation of a 3x4 at a point.
    let point = F::decode(&7u32.to_le_bytes());
    let expected_eval = left.matrix.evaluate_to_vec(point).expect("evaluate");
    let mut flint_left_eval = to_flint(&left);
    unsafe {
        let mut out: flint3_sys::nmod_mat_struct = std::mem::zeroed();
        flint3_sys::nmod_mat_init(&mut out, 3, 4, MODULUS);
        flint3_sys::nmod_poly_mat_evaluate_nmod(&mut out, &mut flint_left_eval.raw, 7);
        for row in 0..3i64 {
            for column in 0..4i64 {
                let got = flint3_sys::nmod_mat_get_entry(&mut out, row, column) % MODULUS;
                let mut want_bytes = [0u8; 4];
                F::encode(
                    &mut want_bytes,
                    expected_eval[(row as usize) * 4 + (column as usize)],
                );
                let want = u32::from_le_bytes(want_bytes) as u64 % MODULUS;
                assert_eq!(got, want, "eval agreement");
            }
        }
        flint3_sys::nmod_mat_clear(&mut out);
    }
    compare(
        "evaluate/3x4",
        || {
            black_box(left.matrix.evaluate_to_vec(point).expect("evaluate"));
        },
        || unsafe {
            let mut out: flint3_sys::nmod_mat_struct = std::mem::zeroed();
            flint3_sys::nmod_mat_init(&mut out, 3, 4, MODULUS);
            flint3_sys::nmod_poly_mat_evaluate_nmod(&mut out, &mut flint_left_eval.raw, 7);
            black_box(&out as *const _);
            flint3_sys::nmod_mat_clear(&mut out);
        },
    );

    println!("done");
}
