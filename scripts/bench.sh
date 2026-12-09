#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

mode="${1:-help}"
shift || true

case "${mode}" in
    help|-h|--help)
        cat <<'EOF'
Usage: just bench <mode> [args...]

Modes:
  save [name] [args...]       Save a Criterion baseline (`before`) for a bench target
  compare [name] [args...]    Compare against the saved Criterion baseline (`before`)
  flint-comp                  Interleaved 5-round self vs system-FLINT comparison

Bench targets: `basis`. Benchmarks must run under etale-bench on a compute node,
pinned to ETALE_CORE, and never across sessions. See BENCHMARKS.md.
EOF
        ;;
    save|compare)
        core=$(resolve_bench_core)
        name="${1:-}"
        shift || true
        select=()
        [[ -n "${name}" ]] && select=(--bench "${name}")
        flag=$([[ "${mode}" == save ]] && echo "--save-baseline" || echo "--baseline")
        echo "pinned to core ${core}"
        exec taskset -c "${core}" cargo bench --all-features "${select[@]}" -- "${flag}" before "$@"
        ;;
    flint-comp)
        core=$(resolve_bench_core)
        pkg-config --modversion flint >/dev/null || {
            echo "flint not found through pkg-config; install FLINT 3.x" >&2
            exit 1
        }
        cargo build --release --manifest-path external/flint-comp/Cargo.toml
        echo "pinned to core ${core}"
        for run in 1 2 3 4 5; do
            echo "== round ${run}"
            printf '%s\n' self flint | shuf | while read -r unit; do
                echo "-- round ${run} unit ${unit}"
                case "${unit}" in
                    self)
                        taskset -c "${core}" cargo bench --all-features --bench basis
                        ;;
                    flint)
                        taskset -c "${core}" external/flint-comp/target/release/polymat-bench-flint
                        ;;
                esac
            done
        done
        ;;
    *)
        printf 'bench.sh: unknown mode "%s" (run `just bench help`)\n' "${mode}" >&2
        exit 2
        ;;
esac
