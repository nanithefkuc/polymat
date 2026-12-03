# Crate-specific values for the shared `justfile`, which is vendored verbatim
# from the ecosystem's canonical copy and must not be edited here. Recipes
# unique to polymat belong in this file and are documented in `AGENTS.md`.

CRATE := 'polymat'
MSRV := '1.93'

# Polynomial operations reach `fgf`'s packed SIMD kernels through `poly-ring`
# (and future direct `fgf::ops` paths), so the reducer dispatches with the
# fields it reduces. `v4x` is omitted because `polymat` does not forward
# `simd512`.
TIERS := 'v3_gfni_crypto v3 v2 scalar'

# `cargo miri test` argument sets. Empty because the crate forbids unsafe code.
MIRI := ''

# Every source line executes on ordinary CI hosts.
COV_IGNORE := ''

# Higher SIMD tiers executed under Intel SDE in hosted CI coverage shards so
# hosted coverage does not depend on runner CPU generation.
COV_EMULATED_TIERS := 'v3_gfni_crypto'

# Strict tier verification: enforces that each tier in `TIERS` actually
# resolves (rather than silently falling back) on packed-span fixtures.
[group('test')]
test-tiers-strict:
    #!/usr/bin/env bash
    set -euo pipefail
    for tier in {{TIERS}}; do
        echo "== strict tier ${tier}"
        SIMD_BACKEND="${tier}" POLYMAT_REQUIRE_TIER="${tier}" \
            cargo test --test tiers --all-features
    done

# Run one coverage shard (`native` or a tier in `COV_EMULATED_TIERS`) and write
# its `.profraw` files and build-identity record into `coverage-<shard>/`.
[group('cover')]
[positional-arguments]
cover-shard SHARD:
    #!/usr/bin/env bash
    set -euo pipefail
    shard=$1
    emulated=({{COV_EMULATED_TIERS}})
    if [[ "${shard}" != native ]]; then
        valid=
        for tier in "${emulated[@]}"; do
            [[ "${shard}" == "${tier}" ]] && valid=1
        done
        if [[ -z "${valid}" ]]; then
            printf 'cover-shard: unknown shard %s\n' "${shard}" >&2
            exit 2
        fi
    fi
    export CARGO_LLVM_COV_TARGET_DIR="${PWD}/target/llvm-cov-target"
    export CARGO_PROFILE_TEST_OPT_LEVEL=0
    run=(cargo llvm-cov nextest --locked --remap-path-prefix --no-report --no-tests=fail)
    forced() {
        echo "── SIMD_BACKEND=${1} (tier-execution enforced)"
        SIMD_BACKEND="${1}" POLYMAT_REQUIRE_TIER="${1}" "${run[@]}" --all-features
    }
    cargo llvm-cov clean --workspace
    if [[ "${shard}" == native ]]; then
        "${run[@]}" --all-features
        for tier in {{TIERS}}; do
            skip=
            for entry in "${emulated[@]}"; do
                [[ "${tier}" == "${entry}" ]] && skip=1
            done
            [[ -n "${skip}" ]] || forced "${tier}"
        done
        "${run[@]}" --no-default-features
    else
        forced "${shard}"
    fi
    out="coverage-${shard}"
    rm -rf "${out}"
    mkdir -p "${out}"
    cp "${CARGO_LLVM_COV_TARGET_DIR}"/*.profraw "${out}"/
    just _cover-identity "${shard}" > "${out}/identity"

# Identity record checked by `cover-merge` to guarantee every shard came from
# the same git tree, rustc, cargo-llvm-cov, cargo-nextest, and RUSTFLAGS.
[private]
[positional-arguments]
_cover-identity SHARD:
    #!/usr/bin/env bash
    set -euo pipefail
    dirty=$(git status --porcelain --untracked-files=no)
    if [[ -n "${dirty}" ]]; then
        printf 'cover-identity: refusing to record an identity for uncommitted tracked changes\n' >&2
        exit 1
    fi
    tree=$(git rev-parse 'HEAD^{tree}')
    printf 'shard %s\ntree %s\n' "$1" "${tree}"
    rustc -vV
    cargo llvm-cov --version
    cargo nextest --version | sed -n 1p
    printf 'rustflags %s\n' "${RUSTFLAGS:-}"

# Merge the shard profraw files into one instrumented workspace and enforce the
# `COV_MIN` line coverage gate across every shard.
[group('cover')]
cover-merge:
    #!/usr/bin/env bash
    set -euo pipefail
    export CARGO_PROFILE_TEST_OPT_LEVEL=0
    export CARGO_LLVM_COV_TARGET_DIR="${PWD}/target/llvm-cov-target"
    want=(native {{COV_EMULATED_TIERS}})
    expected=$(printf 'coverage-%s\n' "${want[@]}" | sort)
    present=$(find . -maxdepth 1 -type d -name 'coverage-*' -printf '%f\n' | sort)
    if [[ "${present}" != "${expected}" ]]; then
        printf 'cover-merge: expected shard directories:\n%s\nfound:\n%s\n' \
            "${expected}" "${present:-<none>}" >&2
        exit 1
    fi
    for shard in "${want[@]}"; do
        dir="coverage-${shard}"
        if ! just _cover-identity "${shard}" | diff -u "${dir}/identity" -; then
            printf 'cover-merge: identity mismatch for shard %s\n' "${shard}" >&2
            exit 1
        fi
        found=
        for file in "${dir}"/*.profraw; do
            if [[ -f "${file}" && -s "${file}" ]]; then
                found=1
            fi
        done
        if [[ -z "${found}" ]]; then
            printf 'cover-merge: shard %s carries no non-empty .profraw file\n' "${shard}" >&2
            exit 1
        fi
    done
    build=(cargo llvm-cov nextest --locked --remap-path-prefix --no-report --no-tests=pass -E 'none()')
    cargo llvm-cov clean --workspace
    "${build[@]}" --all-features
    "${build[@]}" --no-default-features
    for shard in "${want[@]}"; do
        dir="coverage-${shard}"
        for file in "${dir}"/*.profraw; do
            if [[ -f "${file}" && -s "${file}" ]]; then
                cp "${file}" "${CARGO_LLVM_COV_TARGET_DIR}/${shard}-$(basename "${file}")"
            fi
        done
    done
    ignore=({{ if COV_IGNORE == "" { "" } else { "--ignore-filename-regex " + COV_IGNORE } }})
    cargo llvm-cov report --remap-path-prefix --summary-only "${ignore[@]}"
    cargo llvm-cov report --remap-path-prefix --fail-under-lines {{COV_MIN}} "${ignore[@]}"

# Competitor comparison against FLINT. `external/flint-comp/` links the
# system FLINT (pkg-config `flint`) through `flint3-sys`; it fails loudly
# when the toolchain is absent rather than dropping the arm. Each of five
# rounds shuffles its units — the self suite, then the harness — so no
# unit systematically owns the warm or cold position.
[group('bench')]
bench-flint-comp:
    #!/usr/bin/env bash
    set -euo pipefail
    pkg-config --modversion flint >/dev/null || {
        echo "flint not found through pkg-config; install FLINT 3.x" >&2
        exit 1
    }
    cargo build --release --manifest-path external/flint-comp/Cargo.toml
    pin=()
    if [[ -n "${FEC_GOLDEN_CORE:-}" ]]; then
        pin=(taskset -c "${FEC_GOLDEN_CORE}")
        echo "pinned to core ${FEC_GOLDEN_CORE}"
    else
        echo "warning: FEC_GOLDEN_CORE unset; the run is not core-pinned" >&2
    fi
    for run in 1 2 3 4 5; do
        echo "== round ${run}"
        printf '%s\n' self flint | shuf | while read -r unit; do
            echo "-- round ${run} unit ${unit}"
            case "${unit}" in
                self)
                    just _bench-run basis
                    ;;
                flint)
                    "${pin[@]}" external/flint-comp/target/release/polymat-bench-flint
                    ;;
            esac
        done
    done
