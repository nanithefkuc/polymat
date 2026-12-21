The benchmark campaign pairs Willow Cove and Golden Cove on the same source
revision and resolved dependencies. Units are in the headers.

## Environment

| Host | CPU | OS | Rust | Pinned CPU |
| --- | --- | --- | --- | --- |
| Willow Cove | Intel Core i5-1135G7 | Arch Linux, Linux 7.2.7 | 1.100.1 | 3, isolated |
| Golden Cove | Intel Core i7-12700K | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 | 8, isolated |

| Setting | Value |
| --- | --- |
| Crate | `polymat` `1.1.1` (Issue `#20` working tree, same source on both hosts) |
| Dependencies | `fgf` `4.5.0`; `poly-ring` `2.4.0`; `gfm` `2.2.4`; Criterion `0.8.2` |
| Build | `--all-features`, no custom `RUSTFLAGS`; `poly-ring` runs without `fft` |
| Execution | Exclusive CPU lock with `taskset` affinity on each host's isolated CPU, `RAYON_NUM_THREADS=1`, `setarch -R` |
| Backends | `fgf::backend_for` reports `V4x` on Willow Cove (`GF(2^8)`, `GF(2^16)`, and `Mersenne31`); on Golden Cove it reports `V3GfniCrypto` (`GF(2^8)` and `GF(2^16)`) and `V3` (`Mersenne31`) |
| Self sampling | Median of three interleaved `--bench --quick --noplot` Criterion rounds per host |
| Paired ratios | Ratio of the candidate median to the `internals` reference median (`target/reference`) from the same session |
| FLINT harness | Prior `v1.0.0` baseline only (FLINT 3.6.0, `Mersenne31`, mod `2147483647`); not re-run in this session because `external/flint-comp/Cargo.toml` still pins `fgf = "=4.3.2"` |
| Correctness | Full test suite (`150` tests) and strict tier sweep (`v3_gfni_crypto`, `v3`, `v2`, `scalar`) passed on both hosts |

## Basis operations

The workloads live in `benches/basis.rs`. Input generation, shifts, and
orders are prepared outside timing. The measured calls include their own
allocations. The small Weak Popov fixture includes cloning and destruction;
the GS-shaped fixture excludes both. Cells report `Willow Cove/Golden Cove`
medians in nanoseconds.

| Workload | Field | Time (ns) |
| --- | --- | ---: |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^8) | 891/465 |
| `approximant` 4x3 orders 4,3,5 | GF(2^8) | 2741/1587 |
| `interpolation` 3x4 multiplicities 4,3,4 | GF(2^8) | 4748/2572 |
| `popov` 3x4 shifts 0,3,6,9 | GF(2^8) | 1761/936 |
| `membership-unreduced` 3x4 shifts 0,3,6,9 | GF(2^8) | 2497/1361 |
| `left-kernel-shifted` 3x4 shifts 0,1,2 | GF(2^8) | 1513/828 |
| `pade-complete` order 4 denominator bound 1 | GF(2^8) | 1290/702 |
| `simultaneous-pade` 3 series order 16 denominator bound 4 | GF(2^8) | 8277/5093 |
| `gs-module` 4x4 n32 m2 ell3 shifts 0,10,20,30 | GF(2^8) | 20485/10690 |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^16) | 3583/1913 |
| `approximant` 4x3 orders 4,3,5 | GF(2^16) | 6519/3440 |
| `interpolation` 3x4 multiplicities 4,3,4 | GF(2^16) | 8173/4126 |
| `popov` 3x4 shifts 0,3,6,9 | GF(2^16) | 6620/3531 |
| `membership-unreduced` 3x4 shifts 0,3,6,9 | GF(2^16) | 11890/6672 |
| `left-kernel-shifted` 3x4 shifts 0,1,2 | GF(2^16) | 1821/964 |
| `pade-complete` order 4 denominator bound 1 | GF(2^16) | 1338/692 |
| `simultaneous-pade` 3 series order 16 denominator bound 4 | GF(2^16) | 11339/5618 |
| `gs-module` 4x4 n32 m2 ell3 shifts 0,10,20,30 | GF(2^16) | 27486/14899 |

## Row-slab and PM-Basis controls

The `reference/*` group in `benches/basis.rs` pairs the promoted public entry
points (whole-span row slab for `reduce_weak_popov` / `reduce_weak_popov_tracked`,
slab-backed divide-and-conquer PM-Basis for `approximant_basis`) and warmed
`SlabWorkspace` replays against the `internals` per-entry and
`Polynomial::product_coefficient` scalar reference controls. Time cells show
`reference/target` medians in microseconds; ratio cells show
`target/reference` computed from those medians.

| Workload | Field | Mode | Willow Cove (µs) | Willow Cove ratio | Golden Cove (µs) | Golden Cove ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `weak_popov` 3x4 | GF(2^8) | public | 3.20/3.21 | 1.000 | 1.65/1.62 | 0.979 |
| `gs-module` n32 ell3 | GF(2^8) | public | 42.77/20.47 | 0.479 | 13.88/10.70 | 0.771 |
| `gs-module` n32 ell3 | GF(2^8) | warm | 42.77/20.06 | 0.469 | 13.88/10.44 | 0.752 |
| `tracked` 4x4 deg16 | GF(2^8) | public | 9.60/8.06 | 0.839 | 4.82/4.24 | 0.879 |
| `tracked` 4x4 deg16 | GF(2^8) | warm | 9.60/7.46 | 0.777 | 4.82/3.97 | 0.824 |
| `weak_popov` 3x4 | GF(2^16) | public | 7.02/4.03 | 0.575 | 3.45/2.13 | 0.616 |
| `gs-module` n32 ell3 | GF(2^16) | public | 45.86/27.63 | 0.602 | 20.35/14.95 | 0.735 |
| `gs-module` n32 ell3 | GF(2^16) | warm | 45.86/27.12 | 0.591 | 20.35/14.67 | 0.721 |
| `gs-module` n128 ell3 | GF(2^16) | warm | 184.7/122.9 | 0.665 | 97.33/74.97 | 0.770 |
| `padding-stress` n128 | GF(2^16) | warm | 24.67/24.34 | 0.987 | 13.68/14.54 | 1.062 |
| `skewed-middle` 4x5 | GF(2^16) | warm | 4.59/3.18 | 0.692 | 2.29/1.65 | 0.719 |
| `tracked` 4x4 deg16 | GF(2^16) | public | 47.00/16.32 | 0.347 | 15.13/8.74 | 0.577 |
| `tracked` 4x4 deg16 | GF(2^16) | warm | 47.00/15.84 | 0.337 | 15.13/8.55 | 0.565 |
| `prime` 4x4 deg16 | `Mersenne31` | warm | 35.33/30.36 | 0.859 | 16.62/15.62 | 0.939 |
| `tracked` 4x4 deg16 | `Mersenne31` | public | 43.41/37.33 | 0.860 | 20.27/18.92 | 0.933 |
| `tracked` 4x4 deg16 | `Mersenne31` | warm | 43.41/36.53 | 0.842 | 20.27/18.54 | 0.914 |
| `approximant` 4x3 orders 16,16,16 | GF(2^8) | public | 29.82/9.79 | 0.328 | 15.05/6.03 | 0.400 |
| `approximant` 4x3 orders 64,64,64 | GF(2^8) | public | 125.6/61.48 | 0.490 | 47.72/26.27 | 0.551 |
| `approximant` 4x3 orders 16,16,16 | GF(2^16) | public | 66.58/14.69 | 0.221 | 31.51/7.37 | 0.234 |
| `approximant` 4x3 orders 64,64,64 | GF(2^16) | public | 173.9/86.52 | 0.497 | 71.69/39.84 | 0.556 |
| `approximant` 4x3 orders 16,16,16 | `Mersenne31` | public | 69.17/28.18 | 0.407 | 29.23/13.87 | 0.475 |
| `approximant` 4x3 orders 64,64,64 | `Mersenne31` | public | 221.1/132.7 | 0.600 | 98.71/64.93 | 0.658 |

## Competitors

The harness at `external/flint-comp` compares polynomial-matrix operations
against system FLINT 3.6.0 on matched `Mersenne31` inputs. FLINT is
LGPL-licensed and participates only in this dev-only comparison; it is never
vendored into the crate or its build and is not a runtime dependency.

The rows below are retained from the prior `v1.0.0` campaign (`fgf` `=4.2.1`,
`poly-ring` `=2.1.0`, `gfm` `=2.1.1`, Rust `1.98.1`, `V3` backend on both
hosts) and were not re-measured in the Issue `#20` session because
`external/flint-comp/Cargo.toml` still pins `fgf = "=4.3.2"`. Cells are
`Willow Cove/Golden Cove` median-of-five-round medians in microseconds:

| Comparison | Field | `polymat` (µs) | FLINT (µs) |
| --- | --- | ---: | ---: |
| Control, same body both arms | `Mersenne31` | 0.134/0.080 | 0.139/0.082 |
| `mul` 3x4x3 | `Mersenne31` | 10.01/4.75 | 11.58/5.08 |
| `det` 4x4 | `Mersenne31` | 3.13/1.49 | 8.77/4.02 |
| `rank` 4x6 | `Mersenne31` | 1.87/1.02 | 21.79/10.36 |
| `nullspace` 2x3 | `Mersenne31` | 4.62/2.44 | 2.27/1.06 |
| `evaluate` 3x4 | `Mersenne31` | 0.707/0.331 | 0.920/0.451 |

## Caveats & Measurement Details

- Every Basis and Control row comes from three same-session interleaved
  rounds (`base`/`cand` alternating order each round) under `setarch -R`,
  `RAYON_NUM_THREADS=1`, and isolated CPU pinning.
- Per-round spread checks stayed tight on all promoted changes; minor
  sub-microsecond alignment shifts appear in unchanged `left-kernel-shifted`
  and `weak_popov` clones (`reference` without clone/drop stayed flat).
- The `external/flint-comp` comparison requires updating its `fgf` pin before
  re-running against `polymat` `1.1.1`.

## Reproduction

Run the pinned FLINT comparison from the crate root with `ETALE_CORE`
set to the host's isolated CPU:

```sh
just bench flint-comp
```

The build requires system FLINT discoverable through pkg-config and fails
loudly when it is absent. The self suite runs through `basis`:

```sh
taskset -c "$ETALE_CORE" cargo bench --all-features --bench basis
```

Every reproduction record includes the source revision, resolved dependencies,
compiler, OS, CPU affinity, build flags, sample aggregation, and resolved
backends.
