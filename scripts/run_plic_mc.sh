#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
flags=()
if [[ ${QUICK:-0} == 1 ]]; then flags+=(--quick); fi
exec "$PYTHON" -m experiments.reproduce_plic --backend torch --devices "$DEVICES" --n "${N_STEPS:-1000}" --outer "${OUTER:-100}" --inner "${INNER:-500}" --grid "${GRID:-512}" --inner-mode "${INNER_MODE:-shared}" --seed "${SEED:-42}" --row-chunk "${ROW_CHUNK:-32768}" --theta-batch "${THETA_BATCH:-128}" --save-level "${SAVE_LEVEL:-full}" --save-figures --save-log --checkpoint-every "${CHECKPOINT_EVERY:-10}" --output "${OUTPUT:-results/plic_mc}" "${flags[@]}" "$@"
