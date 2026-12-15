#!/usr/bin/env bash
set -euo pipefail
DATA=${DATA:-data.npy}
if [[ $# -gt 0 && $1 != -* ]]; then DATA=$1; shift; fi
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
cd "$(dirname "$0")/.."
HARMONICS=(--target-multiplier "${TARGET_MULTIPLIER:-1}" --source-multiplier "${SOURCE_MULTIPLIER:-1}")
if [[ ${PAC_PHASE_DIFFERENCE:-0} == 1 ]]; then HARMONICS+=(--pac-phase-difference); fi
case ${ESTIMATOR:-sparse} in
 sparse)
  source scripts/common.sh
  exec "$PYTHON" -m experiments.sparse_plic --data "$DATA" --features "${FEATURES:-var}" --order "${ORDER:-1}" --output "${OUTPUT:-results/sparse}" "${SPARSE[@]}" "${HARMONICS[@]}" "$@" ;;
 dense)
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
  exec "${PYTHON:-python}" -m experiments.sparse_plic --estimator dense --data "$DATA" --features "${FEATURES:-var}" --order "${ORDER:-1}" --output "${OUTPUT:-results/dense}" --device "${DEVICE:-${DEVICES:-cpu}}" --design-mode "${DESIGN_MODE:-cached}" --chunk-size "${CHUNK_SIZE:-8192}" --l2 "${L2:-1e-5}" --max-iter "${MAX_ITER:-5000}" --tol "${TOL:-1e-6}" "${HARMONICS[@]}" "$@" ;;
 *) echo 'ESTIMATOR must be dense or sparse' >&2; exit 2 ;;
esac
