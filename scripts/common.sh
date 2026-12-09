#!/usr/bin/env bash
# Shared configuration constants for the polymat tooling scripts.

CRATE="polymat"
MSRV="1.93"

# Backend tiers exercised per process, strongest first.
case "$(uname -m)" in
    x86_64 | i686 | i386) TIERS="v3_gfni_crypto v3 v2 scalar" ;;
    *) TIERS="scalar" ;;
esac

# Minimum line coverage, enforced in CI.
COV_MIN="95"

# Runtime dependency allowlist (U5).
EXTERNAL="archmage rayon"
ECOSYSTEM="simdispatch fgf butterfly-fft poly-ring polymat gfm structmat fgraph softmetric lattica ratematch order-domain funcfield linear-code key-equation-engine gs-engine fengrao-engine reliability-engine bp-engine lattice-engine sc-engine ag-codes contort multiplicity alternant reed-muller streaming-rs mix-dpc ccrlnc raptor-q ldpc polar latticode gldlc"

# Coverage: every line counts; no exclusions.
COV_IGNORE=""
COV_EMULATED_TIERS="v3_gfni_crypto"

# This crate owns no library unsafe (#![forbid(unsafe_code)]); no Miri targets.
MIRI=""

resolve_bench_core() {
    local core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
    if [[ -z "${core}" ]]; then
        echo "error: ETALE_CORE is not set (run benchmarks under etale-bench on a compute node)" >&2
        return 1
    fi
    export ETALE_CORE="${core}"
    export FEC_GOLDEN_CORE="${core}"
    printf '%s\n' "${core}"
}
