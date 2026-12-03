> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# polymat — Polynomial Matrices and Modules

`polymat` owns matrices and finitely generated row modules over Fq[x]: checked
storage, shifted reduction, kernels, membership, solving, structured module
bases, and normal forms. It is not a field library, scalar polynomial ring,
ordinary matrix solver, or decoding engine: field arithmetic comes from
[`fgf`](https://github.com/nanithefkuc/fgf), scalar polynomial arithmetic
composes [`poly-ring`](https://github.com/nanithefkuc/poly-ring), and
ordinary Fq matrix storage and Gaussian elimination remain in
[`gfm`](https://github.com/nanithefkuc/gfm). Interpolation geometry, shifts
chosen from code parameters, candidate selection, and decoding decisions stay
in consuming engines, as do their coefficient slabs.

## Installation

The minimum supported Rust version is 1.93, edition 2024. Distribution runs
through git until first publication (`publish = false`):

```toml
[dependencies]
polymat = { git = "https://github.com/nanithefkuc/polymat" }
fgf = "=4.2.1"
poly-ring = "=2.1.0"
```

Setting `default-features = false` on every dependency selects the `no_std`
plus `alloc` surface:

```toml
[dependencies]
polymat = { git = "https://github.com/nanithefkuc/polymat", default-features = false }
fgf = { version = "=4.2.1", default-features = false }
poly-ring = { version = "=2.1.0", default-features = false }
```

## Quick start

Reduce a matrix to canonical Popov form under zero shifts:

```rust
use fgf::{Elem, FiniteField, binary};
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

type Gf8 = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;

fn poly(c: &[u8]) -> Polynomial<Gf8> {
    Polynomial::from_coefficients(&c.iter().map(|&v| Elem::<Gf8>::from_raw(v))
        .collect::<Vec<_>>()).unwrap()
}

let mut matrix = PolynomialMatrix::from_entries(
    2,
    2,
    vec![poly(&[0, 1]), poly(&[1]), poly(&[1]), poly(&[0])],
)
.unwrap();
matrix.reduce_popov(&[0, 0]).unwrap();
assert!(matrix.is_popov(&[0, 0]));

// Rows of the basis vanish modulo x^2 in every column.
let input = PolynomialMatrix::from_entries(
    2,
    2,
    vec![poly(&[1]), poly(&[0, 1]), poly(&[0]), poly(&[1])],
)
.unwrap();
let result = input.approximant_basis(&[2, 2], &[0, 0]).unwrap();
assert_eq!(result.basis.shape(), (2, 2));
```

## Capabilities

| Surface | What it provides |
| --- | --- |
| Module reduction | Shifted weak, ordered weak, and canonical row Popov forms with unimodular witnesses, over owned matrices, caller-owned rows, or indexed slab-backed bases. |
| Kernels, membership, and solving | Left and right kernel generators, rank over Fq(x), membership quotients, and exact solutions carrying the complete right-kernel module. |
| Approximants and interpolation | Approximant, congruence, and confluent Hasse interpolation bases, plus simultaneous Padé relations, in canonical shifted form. |
| Normal forms | Row Hermite and Smith forms with unimodular witnesses, the field-valued determinant, and a checked polynomial inverse. |
| Checked storage | Normalized row-major entries, staged arithmetic, evaluation, and a split error taxonomy reporting geometry, shift, and precondition failures separately. |

Rustdoc states each operation's contract; a well-shaped problem without a
solution reports `Ok(None)`.

## Features

| Feature | Effect |
| --- | --- |
| default | enables `std` and `simd` |
| `std` | enables `fgf` runtime support |
| `simd` | forwards to `fgf/simd`; implies `std` |
| `internals` | re-export-only facade of reference controls, differential oracles, and slab workspace helpers; no compatibility promise |

Without default features, the crate uses `no_std` plus `alloc`; there is no
separate allocation feature.

## Platforms and backends

The crate owns no architecture-specific kernels or dispatch ladder of its
own. Polynomial operations reach `fgf`'s packed SIMD tiers through
`poly-ring` when `simd` is enabled, and fall back to portable scalar
arithmetic otherwise.

## Layout and safety

Entries are normalized `poly-ring` polynomials in row-major order; the shape
retains empty rows and trailing zero columns independently of normalization,
and borrowed access does not expose mutable aliases.

The crate root declares `#![forbid(unsafe_code)]`; safe memory access is not
a constant-time guarantee, because reduction is data-dependent and field
arithmetic inherits the variable-time behavior of `fgf`. Secret material
requires a separate audit.

## Performance

[BENCHMARKS.md](BENCHMARKS.md) records public-operation measurements,
environment, and reproduction requirements. The `basis` target covers module
operations; `just bench-flint-comp` interleaves the self suite with a
dev-only system-FLINT comparison.

## License

MIT — see [LICENSE](LICENSE).
