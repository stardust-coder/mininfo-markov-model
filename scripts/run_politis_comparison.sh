#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
INPUT=${1:?Usage: bash scripts/run_politis_comparison.sh results/mc_full}
shift
exec "$PYTHON" -m experiments.compare_politis "$INPUT" --output "${OUTPUT:-${INPUT}/politis_comparison}" "$@"
