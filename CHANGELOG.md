# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `membership_weak_popov` accepts arbitrary generators, reduces a clone with
  tracked `U`, and maps membership quotients through `U` to original row
  order. `membership_reduced_weak_popov` provides the reduced-input primitive
  with a checked shifted weak Popov precondition.
- `shifted_row_degrees` and `pivot_profile` return per-row optional metadata,
  reject wrong shift lengths with `MatrixError::ShiftCount`, and use checked
  degree addition. Reduced form is a caller precondition; engine-specific
  minimal-row selection stays outside the crate.
- `left_kernel_weak_popov` and `right_kernel_weak_popov` reduce complete kernel
  generators under shifts indexed by kernel coordinates: input rows for the
  left kernel and input columns for the right kernel.
- Padé relation selection excludes zero denominators and reports `Ok(None)`
  when no candidate satisfies its numerator bounds.
  `simultaneous_pade` exposes the shared-denominator construction;
  upper-bound completeness is the selection contract, rather than an exact
  denominator-degree requirement.
- `PolynomialMatrix::into_entries` consumes the matrix into its shape and
  row-major vector; `PolynomialMatrix::row` checks the row index and borrows
  an immutable slice without mutable aliasing.
- `polymat::internals::minor_gcd` exposes determinantal-divisor checks through
  the re-export-only facade, outside the stable crate root.
- `pade_relation` shares the singleton `simultaneous_pade` construction and
  retains its scalar `PadeRelation` return type.
- Mathematical row selection belongs to the module constructors. Their
  contracts describe degrees and congruences; exact-degree selection,
  candidate policy, and decoding decisions belong to consuming engines.
- `ShiftPreparation::from_signed` accepts empty shifts with a zero offset;
  `reduce_weak_popov_signed` accepts empty shifts on a matrix without columns.
- `MatrixError` reports `usize` arithmetic overflow with `GeometryOverflow`
  and splits every other geometry failure into `DimensionMismatch`,
  `IndexOutOfBounds`, `ZeroModulus`, `EmptyInput`, and `NotWeakPopov`.
  Membership, solving, and the Padé constructors express a well-shaped
  problem without a solution as `Ok(None)`, as `polynomial_inverse`
  expresses non-invertibility.
- Owned `PolynomialMatrix` storage provides normalized rectangular entries,
  empty shapes, checked construction and access, transpose, staged arithmetic,
  evaluation, and signed-shift preparation.
- `PopovLeadingTerm`, `WeakPopovRow`, `WeakPopovBasis`, `WeakPopovScratch`,
  `weak_popov`, `weak_popov_scratch`, and `weak_popov_basis_scratch` provide
  shifted reduction over caller-owned storage. `ReduceError` preserves
  geometry, degree, allocation, metadata, and termination failures.
- `WeakPopovScratch::retained_bytes` reports retained schedule storage without
  requiring assumptions about the schedule entry representation.
- `rank_weak_popov`, `MembershipWitness`, and `ExactSolution` expose rank,
  polynomial quotients, and a particular solution with the complete
  right-kernel module; `pivot_profile` exposes per-row leading metadata.
- `order_weak_popov`, `reduce_popov`, `reduce_popov_tracked`, the Popov
  validators, and `predictable_degree` distinguish weak, ordered, and
  canonical forms with unimodular witnesses.
- `approximant_basis`, `congruence_basis`, and `congruence_basis_certified`
  construct canonical shifted module bases with constraint counts or
  projection-completeness certificates.
- `interpolation_basis` imposes confluent Hasse constraints;
  `interpolation_moduli` constructs their column moduli. Duplicate
  point/column constraints merge by maximum multiplicity. `hermite_pade`
  returns a nonzero relation subject to per-coordinate degree bounds.
- `hermite_form` and `smith_form` return normal forms with unimodular
  witnesses. `determinant` retains field units and swap signs;
  `polynomial_inverse` handles unimodular square matrices.
- The `internals` facade exposes `weak_popov_basis_reference` as an untuned
  full-rescan control and `leibniz_determinant` as a differential oracle.
- The `basis` benchmark target and dev-only system-FLINT harness cover public
  operations. [BENCHMARKS.md](BENCHMARKS.md) owns measurements and reproduction.

### Changed

- **Breaking:** `polymat` uses `fgf` 4.2.1 and `poly-ring` 2.1.0.
  Use `fgf::FieldBuffer` bounds, `fgf::Elem<F>` for elements, and
  `poly_ring::poly::Polynomial` for entries. `MatrixError::Polynomial`
  wraps `poly_ring::AllocationError`. Match the same registry pins in
  consumers. See the [poly-ring 2.0 migration notes](https://github.com/nanithefkuc/poly-ring/blob/v2.0.0/CHANGELOG.md#200---2026-12-02).
- `PolynomialMatrix::reduce_weak_popov` and `reduce_weak_popov_tracked` run on
  a private contiguous whole-span row slab delegated to `fgf::ops::mul_add`,
  avoiding redundant leading-term scans ([#2](https://github.com/nanithefkuc/polymat/issues/2)).
  A reduction failure now leaves the input matrix unchanged, and both methods
  can report `MatrixError::GeometryOverflow` and `MatrixError::AllocationFailed`.
- `PolynomialMatrix::approximant_basis` uses an active-column truncated
  residual window with `fgf::ops::mul_add_matrix_at` fan-out; the scalar
  reference control uses `Polynomial::product_coefficient` ([#3](https://github.com/nanithefkuc/polymat/issues/3)).
- The `internals` facade also exposes `reduce_weak_popov_owned_reference`,
  `reduce_weak_popov_tracked_owned_reference`,
  `approximant_basis_scalar_reference`, `SlabWorkspace`, and the scratch /
  initial-width slab helpers.

### Fixed

- Enforce both numerator and denominator degree bounds in
  `PolynomialMatrix::simultaneous_pade` ([#1](https://github.com/nanithefkuc/polymat/issues/1)).
- Preserve unimodular left and right witnesses in `PolynomialMatrix::smith_form`
  when a Bézout cofactor `a` is nonzero.
- **Breaking:** `membership_weak_popov`, `membership_reduced_weak_popov`,
  `solve_weak_popov`, `simultaneous_pade`, and `hermite_pade` report a
  well-shaped problem without a solution as `Ok(None)` instead of
  `Err(MatrixError::NoSolution)`; match `Ok(None)` where the caller handled
  `NoSolution`.
- **Breaking:** `MatrixError` narrows `GeometryOverflow` to `usize`
  arithmetic overflow and adds `DimensionMismatch`, `IndexOutOfBounds`,
  `ZeroModulus`, `EmptyInput`, and `NotWeakPopov`; match the new variants
  and compare their numeric fields instead of the `context` string.
- **Breaking:** `membership_reduced_weak_popov` checks its precondition and
  reports `MatrixError::NotWeakPopov` instead of reading leading terms of
  unreduced input; reduce the input with `reduce_weak_popov` first or match
  the new variant.
- **Breaking:** `reduced_leading_columns` is removed; use the checked
  `pivot_profile`, whose rows carry `(column, shifted degree)` pairs.
- **Breaking:** Kernel shifts index kernel coordinates. Callers pass `m`
  shifts to `left_kernel_weak_popov` for an m-by-n input, rather than the
  input-column shifts used for reduction, and `n` shifts to
  `right_kernel_weak_popov`.
 - **Breaking:** The reduced-input primitive is named
 `membership_reduced_weak_popov`; callers with reduced generators use this
 name and satisfy its shifted weak Popov precondition. Callers with arbitrary
 generators use `membership_weak_popov`, whose witnesses refer to original
 row order. The reduced form is a documented caller precondition; the routine
 reads leading terms without verifying it.
- **Breaking:** `minor_gcd` belongs to the `internals` facade, not the stable
  root. Callers enable `internals` and import `polymat::internals::minor_gcd`;
  the facade carries no compatibility promise.
- **Breaking:** Padé exact denominator-degree selection belongs to consuming
  engines. Callers treat the degree argument as an upper bound and perform
  exact-degree selection in the engine; unsatisfiable relation selection
  reports `Ok(None)` rather than an error.
- **Breaking:** Polynomial-module reduction belongs to `polymat`, not `gfm`.
  Consumers depend on `polymat` and import its reducers and `ReduceError`;
  ordinary Fq matrix storage and elimination remain in `gfm`.
- Cancelling row updates use the negative leading-coefficient ratio in both
  binary and odd-characteristic fields.
- **Breaking:** Equal-leading-degree collisions reduce the lower-indexed row.
  Consumers with stored tied-basis outputs regenerate them under this
  deterministic tie rule.
- `ReduceError::InvalidLeadingTerm` identifies the row whose advertised
  leading coefficient is zero.

### Fixed

- Enforce both degree bounds in simultaneous Padé selection and return
  `Ok(None)` for infeasible systems. [#1](https://github.com/nanithefkuc/polymat/issues/1).
