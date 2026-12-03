> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# polymat — Polynomial Matrices and Modules

`polymat` owns matrices and finitely generated row modules over Fq[x]. It
provides checked polynomial-matrix storage, shifted reduction, kernels,
membership witnesses, exact solving, and structured module bases.

| Main property | What it provides |
| --- | --- |
| Owned storage | Rectangular row-major matrices of normalized polynomials, including empty shapes. |
| Module-preserving reduction | Shifted weak, ordered weak, and canonical row Popov forms. |
| Algebraic witnesses | Unimodular transforms, kernel generators, membership quotients, and exact solutions. |
| Structured modules | Approximant, congruence, confluent interpolation, and Padé constructions. |
| Normal forms | Row Hermite and Smith forms, determinant, and polynomial inverse. |
| Storage adapters | Caller-owned rows and indexed coefficient slabs with reusable reduction scratch. |
| Portable execution | Scalar field elements, safe Rust, and `no_std` with `alloc`. |

`polymat` is a polynomial-module library, not a field library, scalar
polynomial ring, ordinary matrix solver, or decoding engine. Field arithmetic
comes from `fgf`; scalar polynomial arithmetic composes `poly-ring`; ordinary
Fq matrix storage and elimination remain in `gfm`. Interpolation geometry,
shifts chosen from code parameters, candidate selection, and decoding decisions
stay in consuming engines.

## Installation

The minimum supported Rust version is 1.93, edition 2024. The package version
is 0.1.0 with `publish = false`; distribution is through git until first
publication. Examples use the same dependency pins as the library:

```toml
[dependencies]
polymat = { git = "https://github.com/nanithefkuc/polymat" }
fgf = "=4.2.1"
poly-ring = { version = "=2.1.0", default-features = false }
```

`fgf` and `poly-ring` are exact registry dependencies. Setting
`default-features = false` on `polymat` selects its `no_std` plus `alloc`
surface; direct dependencies also need their default features disabled for
a `no_std` dependency graph.

## Quick start

A matrix reduces to canonical Popov form under column-indexed shifts:

```rust
use fgf::{FiniteField, binary};
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

type AesField = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;

let one = Polynomial::<AesField>::one().unwrap();
let entries = vec![one.clone(), one];
let rows = entries.len();
let shifts = vec![usize::default()];
let mut matrix = PolynomialMatrix::from_entries(rows, shifts.len(), entries).unwrap();
matrix.reduce_popov(&shifts).unwrap();
assert!(matrix.is_popov(&shifts));
```

## Matrix storage

`PolynomialMatrix::from_entries`, `zeros`, and `identity` construct explicit
rectangular shapes. `shape`, `entry`, and the checked borrowed `row` accessor
expose geometry and immutable entries; `set_entry` preserves normalization.
`into_entries` consumes the matrix into its shape and row-major vector without
mutable aliasing.

`transposed` exchanges rows and columns. `add_into`, `sub_into`, `mul_into`,
and `mul_truncated_into` stage results before replacing the destination, so
errors leave it unchanged. `evaluate_to_vec` returns row-major field elements.
`MatrixError` reports `usize` arithmetic overflow with `GeometryOverflow` and
distinguishes dimension mismatches, out-of-bounds coordinates, zero moduli,
empty input, unrepresentable shifts, allocation, weak-Popov precondition
violations, and underlying polynomial allocation or reduction failures.
Membership, solving, and the Padé constructors report a well-shaped
problem without a solution as `Ok(None)`.

## Reduction

`reduce_weak_popov` preserves the row-generated Fq[x] module and gives every
nonzero row a distinct shifted leading column. Shifted-degree ties choose the
greatest column. A polynomial pivot is not a field unit: this is not Gaussian
elimination over Fq or Fq(x).

`reduce_weak_popov_tracked` returns a unimodular transform satisfying
`U * A = R`. `ShiftPreparation::from_signed` normalizes signed shifts by a
common offset; empty input produces empty shifts and a zero offset.
`reduce_weak_popov_signed` accepts empty shifts for a matrix without columns.
Reduction failures leave the matrix unchanged; an allocation failure while
writing the reduced rows back may leave it partially written.

`WeakPopovRow` and `WeakPopovBasis` adapt caller-owned storage.
`PopovLeadingTerm` describes checked leading metadata. `weak_popov` allocates
schedule storage; `weak_popov_scratch` and `weak_popov_basis_scratch` borrow a
`WeakPopovScratch`. Its `new`, `capacity`, and `retained_bytes` methods expose
workspace construction and retained storage. Adding callbacks receive the
negative leading-coefficient ratio, including in odd characteristic.
`ReduceError` preserves validation and termination failures.

## Kernels, membership, and solving

| Operation | Contract |
| --- | --- |
| `rank_weak_popov` | Rank over Fq(x), computed by module reduction under one shift per input column. |
| `shifted_row_degrees` / `pivot_profile` | Per-row optional shifted degree or pivot; shift length and degree addition are checked, reduced form is a caller precondition. |
| `left_kernel_weak_popov` | Row generators of the left kernel, reduced under one shift per input row. |
| `right_kernel_weak_popov` | Right-kernel vectors stored as rows, reduced under one shift per input column. |
| `membership_weak_popov` | Arbitrary generators reduce on a clone; `MembershipWitness` quotients map through the tracked transform to original row order, and a non-member target reports `Ok(None)`. |
| `membership_reduced_weak_popov` | Fast path whose shift count and shifted weak Popov precondition are checked; non-membership reports `Ok(None)`. |
| `solve_weak_popov` | `ExactSolution` holds a particular polynomial solution and the complete right-kernel module; `Ok(None)` when no polynomial solution exists. |

Kernel shifts index kernel coordinates, not columns of the matrix being
reduced internally. Non-membership reports `Ok(None)`; wrong target shapes
report `MatrixError::DimensionMismatch`. Minimal-row selection
for a consuming algorithm stays with the engine.

## Popov forms

Weak form is not canonical. `order_weak_popov` orders reduced nonzero rows by
leading column, places zero rows last, and returns the applied permutation.
`reduce_popov` also makes pivots monic and reduces other entries in each pivot
column below the pivot degree. `reduce_popov_tracked` carries the unimodular
witness through every operation.

`is_weak_popov`, `is_ordered_weak_popov`, and `is_popov` inspect the respective
forms. `predictable_degree` applies to polynomial combinations of reduced
rows under the same shifts, not arbitrary generators.

## Approximants, congruences, interpolation, and Padé

`approximant_basis` constructs an `ApproximantBasis` for rows whose product
with the input vanishes modulo the per-column powers of `x`.
`congruence_basis` accepts arbitrary nonzero column moduli;
`congruence_basis_certified` adds a `CongruenceCertificate` with the block
matrix and its complete left kernel. Both constructions return canonical
shifted row Popov bases with shifts indexed by input rows.

`InterpolationConstraint` specifies a point, column, and Hasse multiplicity.
`interpolation_basis` returns an `InterpolationBasis`; duplicate point/column
constraints merge by maximum multiplicity. `interpolation_moduli` constructs
the corresponding products of local factors. Hasse coefficients remain valid
in binary and odd-characteristic fields.

`pade_relation` shares the singleton `simultaneous_pade` construction while
returning a scalar `PadeRelation`. Relations satisfy numerator minus series
times denominator congruent to zero modulo the requested power of `x`;
a zero denominator never qualifies. Numerator degrees are strictly below
the order minus the denominator bound, saturating at zero. A zero bound
permits only zero numerators. `simultaneous_pade` reports `Ok(None)` when
there is no relation meeting both bounds. For one series a relation always
exists. `hermite_pade` imposes
per-coordinate strict degree bounds on a nonzero relation and reports
`Ok(None)` when no basis row complies. Mathematical relation selection
belongs to the crate; exact denominator-degree selection and decoding policy
belong to engines. Rustdoc states the bounds and failure behavior of each
constructor.

## Normal forms

`hermite_form` returns `HermiteForm` with leftmost monic pivots and a left
unimodular witness. `smith_form` returns `SmithForm` with monic,
divisibility-ordered diagonal entries and left and right witnesses.
`determinant` retains the field-valued unit and swap signs.
`polynomial_inverse` returns an inverse only for unimodular square inputs;
non-invertibility is `Ok(None)`, not a geometry error.

## Features

| Feature | Effect |
| --- | --- |
| default | enables `std` and `simd` |
| `std` | enables `fgf` runtime support |
| `simd` | forwards to `fgf/simd`; implies `std` |
| `internals` | re-export-only facade exposing reference controls (`weak_popov_basis_reference`, `reduce_weak_popov_owned_reference`, `reduce_weak_popov_tracked_owned_reference`, `approximant_basis_scalar_reference`), oracles (`leibniz_determinant`, `minor_gcd`), and slab workspace helpers (`SlabWorkspace`, `reduce_weak_popov_slab_scratch`, `reduce_weak_popov_slab_with_initial_width`, `reduce_weak_popov_tracked_slab_scratch`, `reduce_weak_popov_tracked_slab_with_initial_width`); no compatibility promise |

Without default features, the crate uses `no_std` plus `alloc`. There is no
separate allocation feature. `internals` changes reachability only; its
surface may change or disappear in any release. `minor_gcd` is not exported
from the stable crate root.

## Platforms and backends

The crate owns no architecture-specific kernels or separate dispatch ladder.
Polynomial operations reach `fgf`'s packed SIMD tiers through `poly-ring`
when the `simd` feature is enabled, and fall back to portable scalar
arithmetic when `simd` is disabled.

## Layout and safety

Entries are normalized `poly-ring` polynomials in row-major order. The shape
retains empty rows and trailing zero columns independently of polynomial
normalization. Borrowed access does not expose mutable aliases.

The crate root declares `#![forbid(unsafe_code)]`. Safe memory access is not a
constant-time guarantee: reduction is data-dependent, and field arithmetic
inherits the variable-time behavior of `fgf`. Secret material requires a
separate audit.

## Performance

[BENCHMARKS.md](BENCHMARKS.md) records public-operation measurements,
environment details, and reproduction requirements. The `basis` benchmark
target covers module operations; `just bench-flint-comp` interleaves the self
suite with a dev-only system-FLINT comparison.

## Building

The shared `just` recipes run from the crate root:

```sh
just build
just features
just test
just doc
just validate
```

## License

MIT — see [LICENSE](LICENSE).
