#!/usr/bin/env bash
set -euo pipefail
DATA=${1:?Usage: METHOD=tort_mi bash scripts/run_pac_baseline.sh data.npy}
shift
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
cd "$(dirname "$0")/.."
METHOD=${METHOD:?Specify tort_mi or glm_cfc}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
EXTRA=()
if [[ ${SAVE_FIGURES:-1} == 0 ]]; then EXTRA+=(--no-figures); fi
exec "${PYTHON:-python}" -m benchmarks.pac.run --data "$DATA" --method "$METHOD" --output "${OUTPUT:-results/pac_baseline/$METHOD}" --correction "${CORRECTION:-bh}" --n-surrogates "${N_SURROGATES:-999}" --bins "${BINS:-18}" --knots "${KNOTS:-10}" --seed "${SEED:-0}" --significance "${SIGNIFICANCE:-0.05}" "${EXTRA[@]}" "$@"
