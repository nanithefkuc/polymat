# Standalone `polymat` tooling. Run `just --list` for the public surface.
# Heavy multi-step logic lives in `scripts/`; normal `cargo` commands are fine
# for fast inner-loop work.

set shell := ["bash", "-uc"]

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @scripts/checks.sh doctor

# Run tests on the host's best backend, `just test tiers`, or `just test tiers-strict`.
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    source scripts/common.sh
    if [[ "${1:-}" == "tiers" ]]; then
        shift
        cargo test --all-features "$@"
        for tier in ${TIERS}; do
            echo "── SIMD_BACKEND=${tier}"
            SIMD_BACKEND="${tier}" cargo test --all-features "$@"
        done
    elif [[ "${1:-}" == "tiers-strict" ]]; then
        shift
        for tier in ${TIERS}; do
            echo "== strict tier ${tier}"
            SIMD_BACKEND="${tier}" POLYMAT_REQUIRE_TIER="${tier}" \
                cargo test --test tiers --all-features "$@"
        done
    else
        cargo test --all-features "$@"
    fi

# Run the PR validation gate (`all`), or one check (lint, doc, deps, features, miri, coverage, msrv, cross, ...).
validate CHECK="all" *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate deps
            just validate doc
            cargo test
            cargo test --doc --no-default-features
            cargo test --doc --all-features
            just validate coverage
            echo "polymat: validated"
            ;;
        lint)
            cargo fmt --all --check
            cargo clippy --all-targets --all-features -- -D warnings
            cargo clippy --all-targets -- -D warnings
            cargo clippy --all-targets --no-default-features -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
            ;;
        doc-stable)
            RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
            ;;
        deps)
            scripts/checks.sh deps
            ;;
        features)
            cargo test --no-default-features
            cargo test
            cargo test --all-features
            ;;
        miri)
            scripts/checks.sh miri
            ;;
        coverage)
            scripts/coverage.sh run
            ;;
        coverage-html)
            scripts/coverage.sh html
            ;;
        msrv)
            scripts/checks.sh msrv
            ;;
        cross)
            cargo build --target aarch64-unknown-linux-gnu --no-default-features
            cargo build --target wasm32-wasip1 --no-default-features
            ;;
        package)
            scripts/checks.sh package
            ;;
        publish-dry)
            scripts/checks.sh publish --dry-run
            ;;
        release)
            just validate all
            just validate miri
            just validate features
            just validate msrv
            just validate cross
            just validate doc-stable
            just validate package
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint doc doc-stable deps features miri coverage coverage-html msrv cross package publish-dry release\n' >&2
            exit 2
            ;;
    esac

# Run crate benchmarks (run `just bench help` for modes; use under `etale-bench`).
bench MODE="help" *ARGS:
    @scripts/bench.sh "{{MODE}}" {{ARGS}}

# ── Private CI helpers (hidden from `just --list`) ───────────────────────────

[private]
_cover-shard SHARD:
    @scripts/coverage.sh shard "{{SHARD}}"

[private]
_cover-merge:
    @scripts/coverage.sh merge
