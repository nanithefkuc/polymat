# AGENTS.md — `polymat`

Crate-local operating guide for `polymat` (shared ecosystem rules live in root
`AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & contribution rules:** `CONTRIBUTING.md`
- **Public measurements:** `BENCHMARKS.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{bench,checks,coverage}.sh`)

---

## Scope & Tooling Quick Start

`polymat` owns matrices and finitely generated row modules over 𝔽q[x]. Field
arithmetic comes from `fgf`; scalar polynomial arithmetic composes `poly-ring`;
ordinary 𝔽q matrix storage and elimination stay in `gfm`. Decoding policy,
code-parameter shifts, and candidate selection stay in consuming engines.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` / `just test tiers-strict` — host tests,
  tier sweep, or fail-closed strict tier sweep (`POLYMAT_REQUIRE_TIER`).
- `just validate` / `just validate <check>` — full PR gate or single check
  (`lint`, `doc`, `deps`, `features`, `miri`, `coverage`, `coverage-html`,
  `msrv`, `cross`, `package`, `publish-dry`).
- `just release-preflight <X.Y.Z> [BASE]` — advisory audit of `release:*`
  Issues and open PRs (`U9`).
- `just bench <mode> [ARGS]` — crate benchmarks (pin to `ETALE_CORE` under
  `etale-bench` per `B2`); modes in `scripts/bench.sh`.

Normal `cargo` commands are fine for fast inner-loop work.

---

## Module Layout & Surface Invariants (`A1`, `A2`)

`src/` uses a two-level layout: `matrix/`, `reduction/`, `basis/`, and `normal/`
with module-named parent files and no `mod.rs`. `src/lib.rs` holds crate docs,
declarations, and root re-exports. `internals` (`internals = []`) is a
visibility-only re-export facade with no stability promise.

- `membership_weak_popov` accepts arbitrary generators and maps reduced
  quotients through `U`; `membership_reduced_weak_popov` checks shift count and
  the shifted weak Popov precondition (`NotWeakPopov`).
- `shifted_row_degrees` and `pivot_profile` return per-row optional metadata
  with `ShiftCount` and checked degree addition; reduced form is a caller
  precondition.
- Kernel shifts index kernel coordinates: `left_kernel_weak_popov` takes `m`
  shifts; `right_kernel_weak_popov` takes `n` shifts.
- `ShiftPreparation::from_signed` accepts empty shifts with zero offset;
  `reduce_weak_popov_signed` accepts empty shifts on a zero-column matrix.
- `minor_gcd` is `internals`-only. `pade_relation` shares `simultaneous_pade`
  and returns scalar `PadeRelation`.
- `MatrixError` reports `usize` overflow as `GeometryOverflow` and splits
  geometry failures into `DimensionMismatch`, `IndexOutOfBounds`, `ZeroModulus`,
  `EmptyInput`, and `NotWeakPopov`; unsatisfiable well-shaped problems return
  `Ok(None)`. Error types keep manual `Display` and `std`-gated `Error`.

---

## Domain Invariants (Frozen for 1.x)

- **Module reduction over 𝔽q[x]:** Polynomial pivots are not field units. Weak
  Popov form guarantees distinct leading positions among nonzero rows; ordered
  and canonical forms have separate contracts.
- **Characteristic-exact cancellation:** Row cancellation uses subtraction; adding
  callbacks receive the negated leading-coefficient ratio in every
  characteristic.
- **Private contiguous row slab:** Performs only module row ops via `fgf::ops`
  (shifted `mul_add`, `copy_within`, canonical zero-byte degree scans).
  Polynomial products, division, and evaluation remain in `poly-ring`.
- **Dependencies & `no_std`:** Runtime deps use three-component SemVer caret
  floors for `fgf` and `poly-ring` (`U4`, zero `=` pins; single-copy
  unification enforced in `just validate deps` and floors verified via
  `-Z direct-minimal-versions`). `default = ["std", "simd"]`; `simd` forwards
  `fgf/simd` and `poly-ring/simd` and implies `std`; `simd512` forwards
  `fgf/simd512` and `poly-ring/simd512` and implies `simd`. Without defaults,
  `no_std` + `alloc`.

---

## Backends, Coverage & Benchmarks

- **Dispatch & tiers:** `TIERS` is `v3_gfni_crypto v3 v2 scalar`.
  `POLYMAT_REQUIRE_TIER` enforces fail-closed tier resolution in
  `tests/tiers.rs`.
- **Coverage (`U7`):** `COV_IGNORE` is empty (≥95% line coverage). CI runs the
  `native` shard plus Intel SDE shard `v3_gfni_crypto` via
  `.github/scripts/sde-runner.sh` (`just _cover-shard` / `just _cover-merge`).
- **Unsafe / Miri:** Library code forbids `unsafe` (`MIRI` is empty); see
  `UNSAFE.md` for the two test-only `CountingAllocator` wrappers.
- **Benchmarks (`B1–B5`):** `basis` covers public module operations;
  `just bench flint-comp` runs the dev-only system-FLINT comparison in
  `external/flint-comp` (never vendored or linked by the crate).
