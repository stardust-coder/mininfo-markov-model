#!/usr/bin/env bash
set -euo pipefail
DATA=${1:?Usage: bash scripts/run_pac_experimental.sh data.npy [options]}
shift
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
cd "$(dirname "$0")/.."
MIMM_COMMON_ONLY=1 source scripts/common.sh
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} PYTHONUNBUFFERED=1
exec "${PYTHON:-python}" -m experimental.pac.run --data "$DATA" --model "${MODEL:-2}" --device "${DEVICE:-cuda:0}" --output "${OUTPUT:-results/pac_experimental}" --design-mode "${DESIGN_MODE:-cached}" --chunk-size "${CHUNK_SIZE:-8192}" --path-solver "${PATH_SOLVER:-prox-newton}" "${TUNING[@]}" --save-figures "$@"
