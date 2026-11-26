#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
flags=()
if [[ ${DIRECTED:-0} == 1 ]]; then flags+=(--directed); fi
exec "$PYTHON" -m experiments.kuramoto_sparse --nodes "${NODES:-5}" --seed "${SEED:-42}" --T "${T:-15}" --dt "${DT:-0.01}" --base-k "${BASE_K:-0.4}" --edge-probability "${EDGE_PROBABILITY:-0.2}" --noise-kappa "${NOISE_KAPPA:-300}" --burn-in "${BURN_IN:-0}" --stride "${STRIDE:-1}" --output "${OUTPUT:-results/kuramoto}" "${flags[@]}" -- "${SPARSE[@]}" "$@"
