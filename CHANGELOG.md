# Changelog

Notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/); entries link to public change
records holding decisions and migration notes.

## [Unreleased]

## [1.2.0] - 2026-12-25

### Added

- Workspace-staged weak-Popov reduction, cached leading-term inspection, and
  selective row export on opaque `ReductionWorkspace<F>`:
  `reduce_weak_popov`, `reduced_shape`, `row_leading_term`,
  `leading_row_for_column`, `min_shifted_row`, `row_nonzero_len`,
  `export_row_into`, and `export_row_prefix_into`.
- `PolynomialMatrix::reduce_weak_popov_min_row_into` convenience wrapper for
  reducing inside a reusable workspace and exporting only the row minimizing
  `(shifted_degree, leading_column)`.
  [#23](https://github.com/nanithefkuc/polymat/issues/23).

### Changed

- Implement `PolynomialMatrix::rank_weak_popov` over an internal
  `ReductionWorkspace` without cloning the input matrix or exporting reduced
  rows.

### Fixed

- Reset `SlabData` dimensions (`rows`, `columns`, `row_stride`) on every
  `layout` and load-reservation failure path so failed loads never leave stale
  dimensions beside empty layout vectors.

## [1.1.2] - 2026-12-21

### Changed

- Eliminate inner-loop heap allocations in `mul_truncated_into`,
  `canonicalize_popov` / `canonicalize_popov_tracked`, `is_weak_popov`,
  `minor_2x2_into`, `membership_weak_popov`, and `solve_weak_popov` ([#20](https://github.com/nanithefkuc/polymat/issues/20)).
- Replace `approximant_basis`'s sequential residual-window loop with a
  slab-backed divide-and-conquer PM-Basis algorithm reusing slab storage
  across recursion levels ([#20](https://github.com/nanithefkuc/polymat/issues/20)).
- Replace `interpolation_basis`'s per-derivative Hasse loop with batched
  Hasse-jet block updates (reusing `poly_ring::jet::JetPlan` above the
  Horner threshold) ([#20](https://github.com/nanithefkuc/polymat/issues/20)).
- Harden `SlabData` sparse padding across `load_from_matrix`, `layout`,
  `repitch`, and `update` while keeping contiguous cross-column `mul_add` spans
  up to `last_degree` ([#20](https://github.com/nanithefkuc/polymat/issues/20)).

## [1.1.1] - 2026-12-19

### Changed

- Relax `Cargo.toml` exact `=` dependency pins to three-component SemVer caret
  floors (`fgf = "4.5.0"`, `poly-ring = "2.3.0"`, dev-only
  `criterion = "0.8.2"`) so downstream crates unify cleanly across compatible
  upstream releases ([#17](https://github.com/nanithefkuc/polymat/issues/17),
  [#18](https://github.com/nanithefkuc/polymat/pull/18)).

## [1.1.0] - 2026-12-15

### Added

- Opaque `ReductionWorkspace<F>` (`new`, `with_initial_width`, `retained_bytes`,
  `Default`) and `PolynomialMatrix::reduce_weak_popov_scratch` for reusable
  steady-state zero-allocation shifted weak-Popov reduction without exposing
  internal slab types ([#15](https://github.com/nanithefkuc/polymat/issues/15)).
- `PolynomialMatrix::assign_entry` and `PolynomialMatrix::clear_entries` for
  in-place matrix entry population preserving retained buffer capacities
  ([#15](https://github.com/nanithefkuc/polymat/issues/15)).
- `simd512` feature forwarding `fgf/simd512` and `poly-ring/simd512`
  ([#15](https://github.com/nanithefkuc/polymat/issues/15)).

### Changed

- Propagate `std` and `simd` to `poly-ring` alongside `fgf`, and pin
  `fgf = "=4.5.0"` and `poly-ring = "=2.3.0"`
  ([#15](https://github.com/nanithefkuc/polymat/issues/15)).

## [1.0.2] - 2026-12-09

### Changed

- Faster small determinants: division-free expansion for `n <= 4` and a
  leaner Bareiss elimination for larger matrices.
- Faster full-rank `2x3` right kernels via a primitive 2x2-minor fast path;
  results and error contracts are unchanged.
- Pin `fgf = "=4.3.2"` and `poly-ring = "=2.1.2"`. Consumers with direct
  dependencies on `fgf` or `poly-ring` must match those pins.

## [1.0.1] - 2026-12-04

### Changed

- Depend on `fgf` 4.3.0 and `poly-ring` 2.1.1.

## [1.0.0] - 2026-12-03

### Added

- Shifted weak Popov reduction over owned matrices, caller-owned rows, and
  slab-backed bases, with unimodular witnesses and `WeakPopovScratch`.
- Left and right kernel generators, rank over Fq(x), membership quotients,
  and exact polynomial solutions carrying the complete right-kernel module.
- Approximant, congruence, and confluent Hasse interpolation bases plus
  simultaneous Padé relations, in canonical shifted form; duplicate
  constraints merge by maximum multiplicity.
- Row Hermite and Smith forms with unimodular witnesses, the field-valued
  determinant, and checked polynomial inversion of unimodular square inputs.
- `into_entries` and the checked `row` accessor; signed-shift preparation
  accepting empty shifts with a zero offset.
- `membership_reduced_weak_popov` with a checked precondition for callers
  already holding a reduction; `membership_weak_popov` reducing arbitrary
  generators and mapping quotients back to original row order.
- `pade_relation` sharing the `simultaneous_pade` construction; `minor_gcd`
  and the reduction reference controls behind the `internals` facade.

### Changed

- **Breaking:** Depend on `fgf` 4.2.1 and `poly-ring` 2.1.0: entries are
  `poly_ring::poly::Polynomial`, elements use `fgf::Elem`, and
  `MatrixError::Polynomial` wraps `poly_ring::AllocationError`; hosted CI
  coverage shards run the GFNI tier under Intel SDE.
  [#4](https://github.com/nanithefkuc/polymat/pull/4)
- **Breaking:** Membership, solving, and Padé constructors report a
  well-shaped problem without a solution as `Ok(None)`, not `NoSolution`.
- **Breaking:** `MatrixError` narrows `GeometryOverflow` to `usize` overflow
  and adds `DimensionMismatch`, `IndexOutOfBounds`, `ZeroModulus`,
  `EmptyInput`, and `NotWeakPopov`; match the new variants.
- **Breaking:** Kernel shifts index kernel coordinates: `m` shifts for
  `left_kernel_weak_popov` and `n` for `right_kernel_weak_popov` of an
  m-by-n input.
- **Breaking:** `reduced_leading_columns` is removed, use the checked
  `pivot_profile`; `minor_gcd` moves to `polymat::internals`.
- **Breaking:** Padé degree bounds are upper bounds; exact-degree selection
  belongs to consuming engines, and unsatisfiable selection reports
  `Ok(None)` rather than an error.
- **Breaking:** Polynomial-module reduction belongs to `polymat`, not `gfm`;
  ordinary Fq elimination remains in `gfm`.
- Equal-leading-degree collisions reduce the lower-indexed row, and row
  updates add the negative leading-coefficient ratio in every characteristic.
- Reduction runs on a private whole-span row slab through
  `fgf::ops::mul_add`, avoiding redundant leading-term scans, and leaves the
  input matrix unchanged on failure.
  [#2](https://github.com/nanithefkuc/polymat/issues/2)
- `approximant_basis` uses an active-column truncated residual window with
  `fgf::ops::mul_add_matrix_at` fan-out.
  [#3](https://github.com/nanithefkuc/polymat/issues/3)

### Fixed

- Enforce both numerator and denominator degree bounds in
  `simultaneous_pade`; infeasible systems report `Ok(None)`.
  [#1](https://github.com/nanithefkuc/polymat/issues/1)
- Preserve unimodular Smith-form witnesses when a Bézout cofactor is
  nonzero; `ReduceError::InvalidLeadingTerm` identifies the offending row.
