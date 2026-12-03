The September campaign pairs Lunar Lake and Golden Cove. The December
campaign pairs the pre-fix and fixed Padé implementations on Lunar Lake.
The slab campaign pairs Tiger Lake and Golden Cove.
Units are in the headers; `-` denotes an unavailable measurement.

## Environment

| Host | CPU | OS | Rust | Pinned CPU |
| --- | --- | --- | --- | ---: |
| Lunar Lake | Intel Core Ultra 7 258V | Arch Linux, Linux 7.2.6 | 1.98.0 | 3 |
| Tiger Lake | Intel Core i5-1135G7 | Arch Linux, Linux 7.2.7 | 1.98.1 | 3, isolated |
| Golden Cove | Intel Core i7-12700K | CachyOS, Linux 7.2.6-1-cachyos | 1.98.1 | 8, isolated |

| Setting | Value |
| --- | --- |
| Crate | `polymat` working tree at `90da700`, same source on both hosts |
| Dependencies | `fgf` =1.2.1; `poly-ring` =1.0.0; Criterion =0.8.2 |
| Build | `--all-features`, thin LTO, one codegen unit, no custom `RUSTFLAGS` |
| Execution | `FEC_GOLDEN_CORE` process affinity, verified per process |
| Backend | Scalar field elements; no polynomial-matrix dispatch tiers |
| Self sampling | Criterion median of five per-run medians per host, rounded to whole nanoseconds |
| Comparison rounds | Five rounds per host; self suite and FLINT harness unit order shuffled per round |
| Harness sampling | Median of interleaved samples; each sample averages 32 repetitions |
| Control requirement | Opening control row compares the same body against itself and reads near 1.00x |
| Correctness | `just test` passed on both hosts before timing; every comparison arm validated before timing |

## Basis operations

The workloads live in `benches/basis.rs`. Input generation, shifts, and
orders are prepared outside timing. The measured calls include their own
allocations. The small Weak Popov and Popov fixtures include cloning and
destruction; the GS-shaped fixture excludes both. These are basis
workloads, not decoder throughput.

| Workload | Field | Campaign | Time pair (ns) | Second / first (paired range) |
| --- | --- | --- | --- | --- |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^8) | Sep | 334/367 | - |
| `approximant` 4x3 orders 4,3,5 | GF(2^8) | Sep | 11177/12337 | - |
| `popov` 3x4 shifts 0,3,6,9 | GF(2^8) | Sep | 1107/1223 | - |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^16) | Sep | 2946/2917 | - |
| `approximant` 4x3 orders 4,3,5 | GF(2^16) | Sep | 19968/20574 | - |
| `popov` 3x4 shifts 0,3,6,9 | GF(2^16) | Sep | 5466/5348 | - |
| `membership-unreduced` 3x4 shifts 0,3,6,9 | GF(2^8) | Sep | 977/1032 | - |
| `left-kernel-shifted` 3x4 shifts 0,1,2 | GF(2^8) | Sep | 539/564 | - |
| `pade-complete` order 4 denominator bound 1 | GF(2^8) | Sep | 1192/1328 | - |
| `membership-unreduced` 3x4 shifts 0,3,6,9 | GF(2^16) | Sep | 6876/6774 | - |
| `left-kernel-shifted` 3x4 shifts 0,1,2 | GF(2^16) | Sep | 757/764 | - |
| `pade-complete` order 4 denominator bound 1 | GF(2^16) | Sep | 1279/1421 | - |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^8) | Dec | 381/382 | 1.003 (0.993–1.023) |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^16) | Dec | 3434/3430 | 0.999 (0.998–1.011) |
| `approximant` 4x3 orders 4,3,5 | GF(2^8) | Dec | 13332/13270 | 0.998 (0.984–1.007) |
| `approximant` 4x3 orders 4,3,5 | GF(2^16) | Dec | 24112/24186 | 1.001 (0.997–1.027) |
| `interpolation` 3x4 multiplicities 4,3,4 | GF(2^8) | Dec | 6943/7044 | 1.018 (1.001–1.020) |
| `interpolation` 3x4 multiplicities 4,3,4 | GF(2^16) | Dec | 12580/12608 | 1.000 (0.981–1.027) |
| `pade-complete` order 4 denominator bound 1 | GF(2^8) | Dec | 1348/1331 | 0.977 (0.971–0.991) |
| `pade-complete` order 4 denominator bound 1 | GF(2^16) | Dec | 1437/1408 | 0.979 (0.962–1.007) |
| `simultaneous-pade` 3 series order 16 denominator bound 4 | GF(2^8) | Dec | 29350/29228 | 0.997 (0.996–1.004) |
| `simultaneous-pade` 3 series order 16 denominator bound 4 | GF(2^16) | Dec | 36672/36686 | 0.995 (0.995–1.005) |
| `gs-module` 4x4 n32 m2 ell3 shifts 0,10,20,30 | GF(2^8) | Dec | 20668/20781 | 1.005 (1.005–1.016) |
| `gs-module` 4x4 n32 m2 ell3 shifts 0,10,20,30 | GF(2^16) | Dec | 28985/28871 | 0.998 (0.993–1.008) |
| `weak_popov` 3x4 shifts 0,3,6,9 | GF(2^16) | Owned scan | 7217/5957 | 0.825 (0.822–0.846) |
| `gs-module` 4x4 n32 m2 ell3 shifts 0,10,20,30 | GF(2^16) | Owned scan | 63753/49415 | 0.775 (0.749–0.803) |

- December host: Intel Core Ultra 7 258V, Arch Linux 7.3.6-arch1-2,
  Rust 1.99.1, affinity verified on CPU 3.
- Both December builds use the same `basis` target, Cargo bench profile,
  `--all-features`, and no custom `RUSTFLAGS`. The registry resolves
  `fgf` 4.2.0, `poly-ring` 2.0.0, `gfm` 2.1.0, and Criterion 0.8.2.
  `fgf::backend_for` reports `V3GfniCrypto` for both field presentations;
  individual short polynomial operations can use the scalar path.
  `poly-ring` runs without its `fft` feature.
- Source provenance: working tree based on `90da700`, with the registry
  migration in both arms. The `src/interpolation.rs` SHA-256 prefixes are
  `8df922ba67c3` before and `08afc9cc4ca3` after the
  [Padé fix](https://github.com/nanithefkuc/polymat/issues/1);
  `benches/basis.rs` is `08e5a94221d7` in both arms.
- Build and save each executable separately with
  `FEC_GOLDEN_CORE=3 just _bench-run basis --list`. Run each executable
  under `taskset -c 3` with `--bench <workload>/ --quick --noplot`.
  Filter each workload separately, alternating arm order by round
  (pre-fix/fixed, fixed/pre-fix, pre-fix/fixed). The table uses the median
  of three Criterion point estimates per arm and the median and range
  of paired fixed/pre-fix ratios. Weak Popov is the unchanged control.
- The [owned scan](https://github.com/nanithefkuc/polymat/issues/2) campaign
  uses the December host and dependency pins, with both arms pinned to CPU
  0 and scalar row-reduction scheduling. Both arms include the Padé fix.
  SHA-256 prefixes before/after: `src/reduction.rs` `0f25bc0b`/`62ad01c6`,
  `src/matrix.rs` `22aad1a8`/`ce40b05e`; `benches/basis.rs` remains
  `08e5a942`. Sampling and aggregation use the same paired protocol.
- The simultaneous fixture checks both degree bounds and every congruence
  before timing. The GS-shaped fixture starts from an owned, sparse
  triangular module with vanishing degree 32 and received degree 31.
  Matrix cloning and setup are outside its timed body; it measures neither
  slab execution nor decoding.
- Profiles use the `profiling` build with frame pointers and flat
  userspace `perf record -e cycles:u -F 999 --no-inherit` samples of
  the individual Criterion `--profile-time 2` runs. Attribution and
  reproduction are tracked in [fgf #175](https://github.com/nanithefkuc/fgf/issues/175),
  [poly-ring #15](https://github.com/nanithefkuc/poly-ring/issues/15),
  and [polymat #2](https://github.com/nanithefkuc/polymat/issues/2) and
  [#3](https://github.com/nanithefkuc/polymat/issues/3).

## Row-slab and residual-window campaign

The slab campaign pairs the contiguous whole-span row slab and the
active-column residual window against the portable baseline reduction and
approximant on Tiger Lake and Golden Cove. Slab arms marked one-shot allocate
a fresh workspace inside the timed call; warm arms reuse a workspace prepared
outside timing. The residual-window arm replaces the portable approximant
scan with the active-column residual window over the same fixture. Time cells
are baseline / candidate; ratio cells are the paired candidate / baseline
ratio.

| Workload | Field | Arm | Tiger Lake baseline / candidate (µs) | Tiger Lake candidate / baseline | Golden Cove baseline / candidate (µs) | Golden Cove candidate / baseline |
| --- | --- | --- | --- | --- | --- | --- |
| `weak_popov` 3x4 | GF(2^8) | whole-span one-shot | 3.224/3.243 | 1.006 (1.004–1.012) | 1.648/1.664 | 1.010 (1.009–1.012) |
| `gs-module` 4x4 n32 ell3 | GF(2^8) | whole-span one-shot | 27.43/20.87 | 0.763 (0.756–0.763) | 13.63/10.88 | 0.798 (0.795–0.807) |
| `gs-module` 4x4 n32 ell3 | GF(2^8) | whole-span warm | 27.43/20.34 | 0.741 (0.736–0.744) | 13.63/10.69 | 0.786 (0.781–0.788) |
| `tracked` 4x4 deg16 | GF(2^8) | whole-span one-shot | 9.507/8.452 | 0.891 (0.885–0.894) | 4.795/4.397 | 0.917 (0.914–0.922) |
| `tracked` 4x4 deg16 | GF(2^8) | whole-span warm | 9.507/7.933 | 0.835 (0.824–0.843) | 4.795/4.143 | 0.862 (0.861–0.876) |
| `weak_popov` 3x4 | GF(2^16) | whole-span one-shot | 7.945/4.138 | 0.521 (0.519–0.528) | 3.831/2.213 | 0.580 (0.570–0.580) |
| `gs-module` 4x4 n32 ell3 | GF(2^16) | whole-span one-shot | 39.23/29.51 | 0.752 (0.748–0.753) | 20.91/15.92 | 0.760 (0.755–0.770) |
| `gs-module` 4x4 n32 ell3 | GF(2^16) | whole-span warm | 39.23/29.08 | 0.740 (0.737–0.748) | 20.91/15.65 | 0.750 (0.740–0.757) |
| `gs-module` n128 ell3 | GF(2^16) | whole-span warm | 181.8/143.5 | 0.789 (0.781–0.798) | 97.82/79.18 | 0.809 (0.803–0.812) |
| `padding-stress` n128 | GF(2^16) | whole-span warm | 26.61/27.64 | 1.036 (1.034–1.058) | 13.87/15.29 | 1.097 (1.087–1.111) |
| `skewed-middle` 4x5 | GF(2^16) | whole-span warm | 5.055/3.284 | 0.650 (0.647–0.652) | 2.505/1.707 | 0.681 (0.679–0.691) |
| `tracked` 4x4 deg16 | GF(2^16) | whole-span one-shot | 32.42/17.12 | 0.526 (0.524–0.530) | 16.22/9.124 | 0.562 (0.557–0.567) |
| `tracked` 4x4 deg16 | GF(2^16) | whole-span warm | 32.42/16.65 | 0.513 (0.509–0.517) | 16.22/8.840 | 0.547 (0.543–0.549) |
| `prime` 4x4 deg16 | `Mersenne31` | whole-span warm | 39.52/37.20 | 0.941 (0.940–0.946) | 20.64/20.06 | 0.972 (0.971–0.975) |
| `tracked` 4x4 deg16 | `Mersenne31` | whole-span one-shot | 48.67/43.72 | 0.897 (0.896–0.901) | 24.89/23.49 | 0.944 (0.942–0.946) |
| `tracked` 4x4 deg16 | `Mersenne31` | whole-span warm | 48.67/42.95 | 0.882 (0.881–0.887) | 24.89/23.10 | 0.928 (0.927–0.929) |
| `approximant` 4x3 orders 16,16,16 | GF(2^8) | residual window | 90.53/32.58 | 0.360 (0.359–0.362) | 46.64/16.52 | 0.353 (0.351–0.357) |
| `approximant` 4x3 orders 64,64,64 | GF(2^8) | residual window | 563.2/85.31 | 0.150 (0.142–0.158) | 298.8/40.36 | 0.135 (0.135–0.141) |
| `approximant` 4x3 orders 16,16,16 | GF(2^16) | residual window | 265.8/71.92 | 0.271 (0.266–0.274) | 124.8/33.55 | 0.270 (0.267–0.273) |
| `approximant` 4x3 orders 64,64,64 | GF(2^16) | residual window | 1040/112.2 | 0.108 (0.108–0.109) | 534.3/58.37 | 0.110 (0.108–0.113) |
| `approximant` 4x3 orders 16,16,16 | `Mersenne31` | residual window | 154.8/61.22 | 0.395 (0.391–0.398) | 72.87/30.34 | 0.416 (0.411–0.420) |
| `approximant` 4x3 orders 64,64,64 | `Mersenne31` | residual window | 830.7/184.6 | 0.222 (0.221–0.227) | 407.2/94.47 | 0.232 (0.228–0.232) |

- Both hosts run three paired rounds per arm with `--quick --noplot`. Each
  time cell is the median of the three Criterion point estimates; each ratio
  cell is the median of the three paired candidate/baseline ratios with its
  min–max range.
- Opening control `basis/gf8/weak_popov/3x4` point estimates: Tiger Lake
  520/508/507 ns, Golden Cove 282/288/287 ns.
- The baseline arm is the pre-promotion per-entry reduction and truncated-product
  approximant path; the candidate arms are the whole-span slab and
  residual-window implementations built from the same working tree based on
  `90da700` on both hosts (post-promotion SHA-256 prefixes: `src/slab.rs`
  `579ac654`, `src/approximant.rs` `809b50ac`, `benches/basis.rs` `7f423f26`).
- Resolved dependencies are `fgf` 4.2.0, `poly-ring` 2.0.0, `gfm` 2.1.0, and
  Criterion 0.8.2; the build is `--all-features` with no custom `RUSTFLAGS`.
- Shifts, orders, and fixture construction stay outside timing. The small
  Weak Popov fixture includes cloning and destruction, as in the basis table;
  the GS-shaped and tracked fixtures exclude both.
- A paired five-round FLINT 3.6.0 comparison on Tiger Lake (isolated CPU 3)
  and Golden Cove (isolated CPU 8), `Mersenne31` over modulus 2147483647,
  runs the promoted public API set (whole-span row slab and residual-window
  approximant). Cells are `Tiger Lake/Golden Cove` median-of-five-round
  medians per arm:

| Comparison | Field | `polymat` (µs) | FLINT (µs) |
| --- | --- | --- | --- |
| Control, same body both arms | `Mersenne31` | 0.132/0.079 | 0.140/0.086 |
| `mul` 3x4x3 | `Mersenne31` | 9.92/4.65 | 11.59/5.09 |
| `det` 4x4 | `Mersenne31` | 14.06/7.22 | 8.86/4.04 |
| `rank` 4x6 | `Mersenne31` | 1.77/0.965 | 21.93/10.38 |
| `nullspace` 2x3 | `Mersenne31` | 13.82/7.21 | 2.28/1.06 |
| `evaluate` 3x4 | `Mersenne31` | 0.619/0.299 | 0.920/0.452 |

## Competitors

The harness at `external/flint-comp` compares polynomial-matrix operations
against FLINT on matched prime-field inputs. FLINT is LGPL-licensed and
participates only in this dev-only comparison. The harness discovers the
system library through pkg-config; FLINT is never vendored into the crate or
its build and is not a runtime dependency of `polymat`.

The protocol runs five shuffled rounds interleaving the self suite with the
harness; unit order is shuffled within every round. Each harness invocation
opens with the control row specified in the settings table, and every arm is
validated before timing. The comparison interleaves implementations within a
process. Layout conversion and fixture construction stay outside timing;
allocations performed by the public operation remain part of that operation.

FLINT 3.6.0; cells are median-of-five-round medians per arm. The control row
compares the same `polymat` body against itself, so its FLINT cell is the
second `polymat` arm:

| Comparison | Field | `polymat` (µs) | FLINT (µs) |
| --- | --- | --- | --- |
| Control, same body both arms | `Mersenne31` | 0.059/0.082 | 0.060/0.083 |
| `mul` 3x4x3 | `Mersenne31` | 3.20/3.56 | 5.23/4.87 |
| `det` 4x4 | `Mersenne31` | 5.34/5.40 | 4.17/3.89 |
| `rank` 4x6 | `Mersenne31` | 0.568/0.605 | 10.58/9.93 |
| `nullspace` 2x3 | `Mersenne31` | 4.94/4.99 | 1.10/1.03 |
| `evaluate` 3x4 | `Mersenne31` | 0.186/0.166 | 0.465/0.430 |

## Reproduction

The recipe runs from the crate root with `FEC_GOLDEN_CORE` set to the host's
pinned CPU in the environment table:

```sh
FEC_GOLDEN_CORE=<cpu> just bench-flint-comp
```

The build requires system FLINT discoverable through pkg-config and fails
loudly when the library is absent rather than dropping the comparison arm.
The self suite is also available through the `basis` target:

```sh
FEC_GOLDEN_CORE=<cpu> just bench-save basis
FEC_GOLDEN_CORE=<cpu> just bench basis
```

The reproduction record includes the source revision, resolved dependencies,
compiler, OS, affinity, build flags, sample aggregation, and realized round
order. The self baseline is retained as recorded; it is not relabelled as a
paired-host or interleaved comparison.
