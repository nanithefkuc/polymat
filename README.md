> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# polymat — Polynomial Matrices and Modules

`polymat` provides matrices and finitely generated row modules over Fq[x]:
checked polynomial-matrix storage, shifted weak and canonical Popov reduction,
kernels, membership, exact solving, approximant and confluent interpolation
bases, simultaneous Padé relations, and Hermite/Smith normal forms.

## Installation

The minimum supported Rust version is 1.93, edition 2024:

```toml
[dependencies]
polymat = "=1.1.0"
fgf = "=4.5.0"
poly-ring = "=2.3.0"
```

Setting `default-features = false` on every dependency selects the `no_std`
plus `alloc` surface:

```toml
[dependencies]
polymat = { version = "=1.1.0", default-features = false }
fgf = { version = "=4.5.0", default-features = false }
poly-ring = { version = "=2.3.0", default-features = false }
```

## Quick start

Two common entry points are **module reduction** (turning arbitrary row
generators into a minimal-degree basis) and **approximant bases** (finding all
low-degree polynomial rows `p` satisfying `p * F ≡ 0 mod x^orders`).

- Use `reduce_weak_popov` (or `reduce_weak_popov_tracked` when you also need
  the unimodular transform `U` with `U * A = R`) when distinct shifted leading
  columns suffice.
- Use `reduce_popov` when you need the unique monic, column-reduced canonical
  form.
- Use `approximant_basis` for order-bounded linear congruences such as key
  equations, Padé relations, and interpolation modules.

```rust
use fgf::{Elem, FiniteField, binary};
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

type Gf8 = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;

fn poly(coeffs: &[u8]) -> Polynomial<Gf8> {
    let elems: Vec<_> = coeffs.iter().map(|&v| Elem::<Gf8>::from_raw(v)).collect();
    Polynomial::from_coefficients(&elems).unwrap()
}

// 1. Reduce [[x, 1], [1, 0]] to canonical row Popov form under uniform shifts [0, 0].
//    Row operations preserve the Fq[x] row module while minimizing shifted row degrees.
let mut matrix = PolynomialMatrix::from_entries(
    2,
    2,
    vec![poly(&[0, 1]), poly(&[1]), poly(&[1]), poly(&[0])],
)
.unwrap();
matrix.reduce_popov(&[0, 0]).unwrap();
assert!(matrix.is_popov(&[0, 0]));

// 2. Compute a canonical shifted approximant basis for F = [[1, x], [0, 1]]:
//    every row p of `result.basis` satisfies (p * F)[j] ≡ 0 (mod x^2) for j = 0, 1.
let input = PolynomialMatrix::from_entries(
    2,
    2,
    vec![poly(&[1]), poly(&[0, 1]), poly(&[0]), poly(&[1])],
)
.unwrap();
let result = input.approximant_basis(&[2, 2], &[0, 0]).unwrap();
assert_eq!(result.basis.shape(), (2, 2));
assert_eq!(result.independent_constraints, 4);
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
| `std` | enables `fgf` and `poly-ring` runtime support |
| `simd` | forwards to `fgf/simd` and `poly-ring/simd`; implies `std` |
| `simd512` | forwards `simd512` across `fgf` and `poly-ring`; implies `simd` |
| `internals` | re-export-only facade of reference controls, differential oracles, and slab workspace helpers; no compatibility promise |

Without default features, the crate uses `no_std` plus `alloc`; there is no
separate allocation feature.

## Platforms and backends

`polymat` supports all platforms and backends that `fgf` supports (with `simd`
and `simd512` forwarding the `fgf` and `poly-ring` tiers):

| Target | Backends (`default` / `simd`) | `--no-default-features` |
| --- | --- | --- |
| `x86_64` | `v3_gfni_crypto` (AVX2 + GFNI/VAES), `v3` (AVX2), `v2` (SSSE3/SSE4.2), `scalar` | `scalar` (`no_std` + `alloc`) |
| `aarch64`, `wasm32`, other targets | `scalar` | `scalar` (`no_std` + `alloc`) |

Backends are selected automatically at runtime and can be downgraded with
`SIMD_BACKEND=<tier>`.

## Layout and safety

Entries are normalized `poly-ring` polynomials in row-major order; the shape
retains empty rows and trailing zero columns independently of normalization,
and borrowed access does not expose mutable aliases.

The crate root declares `#![forbid(unsafe_code)]` (see
[UNSAFE.md](https://github.com/nanithefkuc/polymat/blob/main/UNSAFE.md) for the
test-only allocation counters); safe memory access is not a constant-time
guarantee, because reduction is data-dependent and field arithmetic inherits
the variable-time behavior of `fgf`. Secret material requires a separate audit.

## Performance

[BENCHMARKS.md](https://github.com/nanithefkuc/polymat/blob/main/BENCHMARKS.md)
records public-operation measurements, environment, and reproduction
requirements.

## License

MIT — see [LICENSE](https://github.com/nanithefkuc/polymat/blob/main/LICENSE).
