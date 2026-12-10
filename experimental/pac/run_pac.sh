#!/usr/bin/env bash
set -euo pipefail
DATA=${1:?Usage: bash experimental/pac/run_pac.sh data.npy [options]}
shift
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} PYTHONUNBUFFERED=1
exec "${PYTHON:-python}" -m experimental.pac.run --data "$DATA" --model "${MODEL:-2}" --device "${DEVICE:-cuda:0}" --output "${OUTPUT:-results/pac_experimental}" --n-alphas "${N_ALPHAS:-81}" --alpha-min-ratio "${ALPHA_MIN_RATIO:-1e-8}" --relative-tol "${RELATIVE_TOL:-1e-3}" --tol "${TOL:-1e-6}" --design-mode "${DESIGN_MODE:-cached}" --chunk-size "${CHUNK_SIZE:-8192}" --path-solver "${PATH_SOLVER:-prox-newton}" --save-figures "$@"
