#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
ROOT=${OUTPUT:-results/plic_asymptotic}
for n in ${SAMPLE_SIZES:-100 250 500 1000 2000 4000}; do
    echo "[asymptotic] n=$n"
    QUICK=0 N_STEPS="$n" OUTER="${OUTER:-1000}" INNER="${INNER:-500}" SAVE_LEVEL=full OUTPUT="$ROOT/n_$n" bash scripts/run_plic_mc.sh "$@"
done
exec "$PYTHON" -m experiments.plic_asymptotic "$ROOT" --sizes ${SAMPLE_SIZES:-100 250 500 1000 2000 4000}
