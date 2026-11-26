#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
INPUT=${1:?Usage: bash scripts/run_hac_comparison.sh results/mc_full}
shift
exec "$PYTHON" -m experiments.hac_comparison "$INPUT" --output "${OUTPUT:-${INPUT}/hac_comparison}" --bandwidths "${BANDWIDTHS:-0,2,4,6,8,10,15,20,30,40,50,75,100}" --kernels "${KERNELS:-bartlett,parzen,qs,flat-top,truncated}" "$@"
