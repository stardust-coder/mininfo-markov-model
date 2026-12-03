#!/usr/bin/env bash
set -euo pipefail
DATA=${DATA:-data.npy}
if [[ $# -gt 0 && $1 != -* ]]; then DATA=$1; shift; fi
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
cd "$(dirname "$0")/.."
source scripts/common.sh
HARMONICS=(--target-multiplier "${TARGET_MULTIPLIER:-1}" --source-multiplier "${SOURCE_MULTIPLIER:-1}")
if [[ ${PAC_PHASE_DIFFERENCE:-0} == 1 ]]; then HARMONICS+=(--pac-phase-difference); fi
exec "$PYTHON" -m experiments.sparse_plic --data "$DATA" --features "${FEATURES:-var}" --order "${ORDER:-1}" --output "${OUTPUT:-results/sparse}" "${SPARSE[@]}" "${HARMONICS[@]}" "$@"
