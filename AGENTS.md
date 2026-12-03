# Repository Guidelines

`polymat` owns matrices and finitely generated row modules over Fq[x]. Field
arithmetic comes from `fgf`; scalar polynomial arithmetic composes `poly-ring`.
Ordinary Fq matrix storage and Gaussian elimination remain in `gfm`.
Interpolation geometry, shifts chosen from code parameters, candidate selection,
and decoding decisions stay in consuming engines, as do their coefficient slabs;
`polymat`'s own reduction slab is private and follows the `fgf::ops` rule under
Change discipline.

## Required workflow

Routine commands run from the crate root through the shared `just` surface:

```sh
just test
just test-tiers-strict
just features
just lint
just doc
just validate
```

`just test` exercises all features. `just test-tiers-strict` forces each tier
in `TIERS` with `SIMD_BACKEND` and `POLYMAT_REQUIRE_TIER`, so a silent
downgrade fails instead of passing as a weaker arm. `just features` exercises
no-default, default, and all-feature closures. `just lint` checks formatting
and runs Clippy at both feature ends; `just doc` denies rustdoc warnings.
`just validate` is the pull-request gate, including coverage.

The crate uses edition 2024 and MSRV 1.93. `justfile` is a byte-identical
vendored copy of the umbrella canonical file; shared changes originate there
and propagate through `just sync`. Crate-specific values and recipes belong
in `crate.just`.

## Surface invariants

 - `membership_weak_popov` accepts arbitrary generators, reduces a clone with tracked `U`, and maps reduced-membership quotients through `U` to original row order; `membership_reduced_weak_popov` checks the shift count and the shifted weak Popov precondition and reports `NotWeakPopov` on violation.
 - `shifted_row_degrees` and `pivot_profile` return per-row optional metadata with `ShiftCount` and checked degree addition; reduced form is a caller precondition, and engine-specific minimal-row selection stays outside the crate.
- Kernel shifts index kernel coordinates: `left_kernel_weak_popov` takes `m` shifts for input rows and reduces the generators under them; `right_kernel_weak_popov` takes `n` shifts for input columns.
- Padé upper-bound selection requires completeness whenever a solution exists, `Ok(None)` for unsatisfiable multi-series inputs, and a nonzero denominator; exact-degree selection belongs to engines.
- `into_entries` consumes the matrix into its shape and row-major vector; `row` checks its index and borrows an immutable slice without mutable aliasing.
- `minor_gcd` is reachable only through the `internals` facade, not the stable crate root.
- `pade_relation` shares the singleton `simultaneous_pade` construction and retains its scalar `PadeRelation` return type.
- Mathematical row selection stays in the crate; public constructor contracts describe degrees and congruences, not decoding policy.
- `ShiftPreparation::from_signed` accepts empty shifts with zero offset; `reduce_weak_popov_signed` accepts empty shifts on a matrix without columns.
- `MatrixError` reports `usize` arithmetic overflow with `GeometryOverflow` and splits every other geometry failure into `DimensionMismatch`, `IndexOutOfBounds`, `ZeroModulus`, `EmptyInput`, and `NotWeakPopov`; membership, solving, and Padé constructors represent a well-shaped problem without a solution as `Ok(None)`, as `polynomial_inverse` represents non-invertibility.

## Change discipline

- A polynomial pivot is not a field unit. Module reduction remains over Fq[x],
  not Gaussian elimination over Fq or Fq(x).
- Weak Popov form guarantees distinct leading positions among nonzero rows;
  ordered and canonical forms have separate contracts.
- Cancellation uses subtraction. An adding row-update callback receives the
  negative leading-coefficient ratio in every characteristic.
- The private contiguous row slab performs only module row operations through
  `fgf::ops`: shifted `mul_add`, `copy_within`, and canonical zero-byte degree
  scans. Polynomial products, division, and evaluation remain in `poly-ring`.
- Custom leading metadata agrees with the adapter's degree and coefficient
  scan before it drives indexing or termination.
- The crate root retains `#![forbid(unsafe_code)]`. Field and polynomial
  arithmetic remain dependency-owned, without private replacement rings.
- Only the integration tests `tests/zero_alloc.rs` and `tests/slab_zero_alloc.rs`
  contain `unsafe`: test-only counting `GlobalAlloc` wrappers that delegate
  to `std::alloc::System`. The library carries none.
- `src/` uses a two-level module layout: `matrix/`, `reduction/`, `basis/`,
  and `normal/` hold their operation subtrees with module-named files beside
  their directories and no `mod.rs`. `src/lib.rs` holds crate documentation,
  declarations, and root re-exports.
- Error types retain manual `Display` implementations and `std::error::Error`
  integration behind `std`.

## Dependencies and features

The package is 0.1.0 with `publish = false`, distributed through git until
first publication. `fgf = "=4.2.1"` and `poly-ring = "=2.1.0"` are
registry-pinned. `poly-ring` pins the matching field-matrix and optional
transform releases. Dependency pins remain honest independently of local
dependency overrides.

`default = ["std", "simd"]`. `std` enables `fgf` runtime support; `simd`
forwards to `fgf/simd` and implies `std`. Without defaults the crate uses
`no_std` plus `alloc`. `internals` changes reachability only through a
re-export-only facade with no compatibility promise. It exposes
`weak_popov_basis_reference`, `leibniz_determinant`, `minor_gcd`,
`reduce_weak_popov_owned_reference`, `reduce_weak_popov_tracked_owned_reference`,
`approximant_basis_scalar_reference`, `SlabWorkspace`,
`reduce_weak_popov_slab_scratch`, `reduce_weak_popov_slab_with_initial_width`,
`reduce_weak_popov_tracked_slab_scratch`, and
`reduce_weak_popov_tracked_slab_with_initial_width` without enabling
dependency features or changing implementation behavior.

## Tests and coverage

Integration tests defend observable contracts, including witnesses, empty
shapes, shift arities, invalid inputs, and non-membership. Deterministic
coefficient fixtures cover binary and odd-characteristic fields. Independent
coefficient loops verify algebraic certificates rather than another production
reducer. The full-rescan reducer remains an untuned control for the cached
schedule.

`TIERS` is `v3_gfni_crypto v3 v2 scalar`: polynomial operations reach
`poly-ring`'s `fgf::ops` packed SIMD paths when `simd` is enabled, so tier
runs are meaningful. `MIRI` is empty: the library forbids unsafe code, and
the test-only counting `GlobalAlloc` wrappers in `tests/zero_alloc.rs` and
`tests/slab_zero_alloc.rs` listed above are its only unsafe residue.
`COV_IGNORE` is empty; every source line counts toward coverage.
`COV_EMULATED_TIERS` is `v3_gfni_crypto`: hosted runners differ in CPU
generation and `SIMD_BACKEND` only downgrades, so that tier's coverage shard
runs every test process under Intel SDE through
`.github/scripts/sde-runner.sh`. `just cover-shard <shard>` writes one
shard's `.profraw` files plus a build-identity record into
`coverage-<shard>/`, and `just cover-merge` verifies every shard came from
the same tree and toolchain before enforcing the coverage gate across all
shards. Regression tests defend behavior, not source text, forwarding
structure, or exact error prose.

## Benchmarks

The `basis` target covers public module operations. Pinned comparisons run
through the shared recipe with an identified core:

```sh
FEC_GOLDEN_CORE=<cpu> just bench-flint-comp
```

The recipe needs system FLINT discoverable through pkg-config and fails loudly
when it is absent. The dev-only harness lives in `external/flint-comp`; the
crate and its build never vendor or link FLINT. Comparison rounds interleave
the self suite and harness with shuffled unit order. Each timed arm has an
independent correctness check and an unchanged control.

[BENCHMARKS.md](BENCHMARKS.md) owns measurements, environment, aggregation,
timing boundaries, and reproduction details. Performance claims require
pinned, interleaved measurements against an unchanged callable control;
unpinned runs and results from separate sessions do not establish a change.

## Documentation and review

Rustdoc owns item contracts, preconditions, errors, layout, and ownership.
`README.md` owns scope, installation, features, and examples. `BENCHMARKS.md`
owns measurements; `CHANGELOG.md` owns user-visible behavior and migration.
Every public module, type, trait, and function has a summary, and every
fallible public function names its real errors under `# Errors`.

Prose uses third person and present tense, without temporal status or
benchmark figures outside the measurement tables. Public files never cite
planning material. Export changes receive a caller audit and a clean cutover
without obsolete aliases. Commit subjects stay near ten words and use
`polymat: short verb phrase`.
