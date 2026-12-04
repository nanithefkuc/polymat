The benchmark campaign pairs Willow Cove and Golden Cove on the same source
revision and published dependency pins. Units are in the headers.

## Environment

| Host | CPU | OS | Rust | Pinned CPU |
| --- | --- | --- | --- | --- |
| Willow Cove | Intel Core i5-1135G7 | Arch Linux, Linux 7.2.7 | 1.98.1 | 3, isolated |
| Golden Cove | Intel Core i7-12700K | CachyOS, Linux 7.2.6-1-cachyos | 1.98.1 | 8, isolated |

| Setting | Value |
| --- | --- |
| Crate | `polymat` `perf/det-and-kernel` (built on `v1.0.0`, same source on both hosts) |
| Dependencies | `fgf` `=4.2.1`; `poly-ring` `=2.1.0`; `gfm` `=2.1.1`; Criterion `=0.8.2` |
| Build | `--all-features`, no custom `RUSTFLAGS`; `poly-ring` runs without `fft` |
| Execution | `taskset` process affinity on each host's isolated CPU |
| Backends | `fgf::backend_for` reports `V3GfniCrypto` for `GF(2^8)` and `GF(2^16)`, and `V3` for `Mersenne31` |
| Self sampling | Median of three `--quick --noplot` Criterion rounds per host |
| Paired ratios | Median (min–max) of three per-round `public/reference` or `warm/reference` ratios |
| FLINT harness | FLINT 3.6.0; median of five interleaved rounds on each host (`Mersenne31`, mod `2147483647`) |
| Correctness | `slab` and `tiers` integration suites passed on both hosts before timing |

## Basis operations

The workloads live in `benches/basis.rs`. Input generation, shifts, and
orders are prepared outside timing. The measured calls include their own
allocations. The small Weak Popov fixture includes cloning and destruction;
the GS-shaped fixture excludes both. Cells report `Willow Cove/Golden Cove`
medians in nanoseconds.

| Workload | Field | Time (ns) |
| --- | --- | ---: |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^8) | 895/460 |
| `approximant` 4x3 orders 4,3,5 | GF(2^8) | 7909/4315 |
| `interpolation` 3x4 multiplicities 4,3,4 | GF(2^8) | 6225/3274 |
| `membership-unreduced` 3x4 shifts 0,3,6,9 | GF(2^8) | 2652/1408 |
| `left-kernel-shifted` 3x4 shifts 0,1,2 | GF(2^8) | 1541/827 |
| `pade-complete` order 4 denominator bound 1 | GF(2^8) | 1364/738 |
| `simultaneous-pade` 3 series order 16 denominator bound 4 | GF(2^8) | 14917/7949 |
| `gs-module` 4x4 n32 m2 ell3 shifts 0,10,20,30 | GF(2^8) | 20557/10665 |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^16) | 3540/1929 |
| `approximant` 4x3 orders 4,3,5 | GF(2^16) | 14518/7180 |
| `interpolation` 3x4 multiplicities 4,3,4 | GF(2^16) | 14376/6996 |
| `membership-unreduced` 3x4 shifts 0,3,6,9 | GF(2^16) | 12861/6861 |
| `left-kernel-shifted` 3x4 shifts 0,1,2 | GF(2^16) | 1819/970 |
| `pade-complete` order 4 denominator bound 1 | GF(2^16) | 1417/760 |
| `simultaneous-pade` 3 series order 16 denominator bound 4 | GF(2^16) | 18390/9612 |
| `gs-module` 4x4 n32 m2 ell3 shifts 0,10,20,30 | GF(2^16) | 28001/15233 |

## Row-slab and residual-window controls

The `reference/*` group in `benches/basis.rs` pairs the promoted public entry
points (whole-span row slab for `reduce_weak_popov` / `reduce_weak_popov_tracked`,
active-column residual window for `approximant_basis`) and warmed `SlabWorkspace`
replays against the `internals` per-entry and `Polynomial::product_coefficient`
scalar reference controls. Time cells show `reference/target` medians in
microseconds; ratio cells show `target/reference` median (min–max).

| Workload | Field | Arm | Willow Cove (µs) | Willow Cove ratio | Golden Cove (µs) | Golden Cove ratio |
| --- | --- | --- | ---: | --- | ---: | --- |
| `weak_popov` 3x4 | GF(2^8) | public | 3.23/3.23 | 1.003 (0.970–1.010) | 1.65/1.60 | 0.971 (0.966–0.998) |
| `gs-module` n32 ell3 | GF(2^8) | public | 28.12/20.59 | 0.732 (0.727–0.738) | 14.21/10.72 | 0.754 (0.752–0.769) |
| `gs-module` n32 ell3 | GF(2^8) | warm | 28.12/20.13 | 0.716 (0.713–0.724) | 14.21/10.46 | 0.734 (0.734–0.750) |
| `tracked` 4x4 deg16 | GF(2^8) | public | 9.82/8.16 | 0.833 (0.829–0.834) | 5.22/4.31 | 0.828 (0.826–0.830) |
| `tracked` 4x4 deg16 | GF(2^8) | warm | 9.82/7.59 | 0.775 (0.768–0.782) | 5.22/4.06 | 0.780 (0.772–0.783) |
| `weak_popov` 3x4 | GF(2^16) | public | 7.03/4.02 | 0.573 (0.567–0.575) | 3.46/2.19 | 0.633 (0.630–0.634) |
| `gs-module` n32 ell3 | GF(2^16) | public | 37.42/28.06 | 0.750 (0.747–0.751) | 20.50/15.26 | 0.744 (0.740–0.747) |
| `gs-module` n32 ell3 | GF(2^16) | warm | 37.42/27.54 | 0.735 (0.735–0.742) | 20.50/15.06 | 0.734 (0.726–0.738) |
| `gs-module` n128 ell3 | GF(2^16) | warm | 174.4/137.6 | 0.787 (0.784–0.795) | 97.44/76.28 | 0.787 (0.772–0.795) |
| `padding-stress` n128 | GF(2^16) | warm | 25.23/26.46 | 1.050 (1.043–1.050) | 13.86/14.75 | 1.064 (1.060–1.080) |
| `skewed-middle` 4x5 | GF(2^16) | warm | 4.56/3.12 | 0.686 (0.676–0.686) | 2.31/1.67 | 0.725 (0.722–0.727) |
| `tracked` 4x4 deg16 | GF(2^16) | public | 29.73/16.46 | 0.554 (0.553–0.555) | 15.17/8.96 | 0.591 (0.589–0.594) |
| `tracked` 4x4 deg16 | GF(2^16) | warm | 29.73/16.06 | 0.540 (0.536–0.545) | 15.17/8.72 | 0.578 (0.575–0.579) |
| `prime` 4x4 deg16 | `Mersenne31` | warm | 39.47/36.52 | 0.926 (0.924–0.927) | 20.72/20.00 | 0.965 (0.965–0.968) |
| `tracked` 4x4 deg16 | `Mersenne31` | public | 49.08/42.86 | 0.873 (0.873–0.877) | 25.14/23.32 | 0.927 (0.923–0.929) |
| `tracked` 4x4 deg16 | `Mersenne31` | warm | 49.08/42.23 | 0.861 (0.859–0.861) | 25.14/22.87 | 0.910 (0.908–0.911) |
| `approximant` 4x3 orders 16,16,16 | GF(2^8) | public | 30.01/33.58 | 1.119 (1.101–1.152) | 15.09/17.17 | 1.138 (1.117–1.166) |
| `approximant` 4x3 orders 64,64,64 | GF(2^8) | public | 90.09/92.41 | 0.974 (0.959–1.026) | 46.71/47.77 | 1.023 (0.952–1.038) |
| `approximant` 4x3 orders 16,16,16 | GF(2^16) | public | 65.41/62.12 | 0.949 (0.944–0.956) | 30.48/29.86 | 0.980 (0.978–0.983) |
| `approximant` 4x3 orders 64,64,64 | GF(2^16) | public | 136.4/105.9 | 0.779 (0.774–0.787) | 68.60/55.01 | 0.801 (0.800–0.802) |
| `approximant` 4x3 orders 16,16,16 | `Mersenne31` | public | 70.25/60.90 | 0.867 (0.862–0.871) | 33.27/30.43 | 0.914 (0.913–0.917) |
| `approximant` 4x3 orders 64,64,64 | `Mersenne31` | public | 232.0/183.1 | 0.789 (0.786–0.789) | 112.3/93.55 | 0.828 (0.825–0.837) |

## Competitors

The harness at `external/flint-comp` compares polynomial-matrix operations
against system FLINT 3.6.0 on matched `Mersenne31` inputs. FLINT is
LGPL-licensed and participates only in this dev-only comparison; it is never
vendored into the crate or its build and is not a runtime dependency.

Each harness invocation opens with the control row (same `polymat` body in
both arms) and validates every arm before timing. For `nullspace` 2x3,
`polymat` returns a primitive shifted weak Popov Fq[x]-module basis while
FLINT returns an Fq(x) nullspace basis, so validation checks annihilation,
rank-nullity, and one-dimensional span agreement. Layout conversion and
fixture construction stay outside timing; allocations performed by the public
operation remain inside it. Cells are `Willow Cove/Golden Cove`
median-of-five-round medians in microseconds:

| Comparison | Field | `polymat` (µs) | FLINT (µs) |
| --- | --- | ---: | ---: |
| Control, same body both arms | `Mersenne31` | 0.134/0.080 | 0.139/0.082 |
| `mul` 3x4x3 | `Mersenne31` | 10.01/4.75 | 11.58/5.08 |
| `det` 4x4 | `Mersenne31` | 3.13/1.49 | 8.77/4.02 |
| `rank` 4x6 | `Mersenne31` | 1.87/1.02 | 21.79/10.36 |
| `nullspace` 2x3 | `Mersenne31` | 4.62/2.44 | 2.27/1.06 |
| `evaluate` 3x4 | `Mersenne31` | 0.707/0.331 | 0.920/0.451 |

## Reproduction

Run the pinned FLINT comparison from the crate root with `FEC_GOLDEN_CORE`
set to the host's isolated CPU:

```sh
FEC_GOLDEN_CORE=<cpu> just bench-flint-comp
```

The build requires system FLINT discoverable through pkg-config and fails
loudly when it is absent. The self suite runs through `basis`:

```sh
FEC_GOLDEN_CORE=<cpu> just bench basis
```

Every reproduction record includes the source revision, resolved dependencies,
compiler, OS, CPU affinity, build flags, sample aggregation, and resolved
backends.
