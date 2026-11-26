#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
exec "$PYTHON" -m experiments.phase_chain_sparse --n-steps "${N_STEPS:-1500}" --seed "${SEED:-42}" --kappa-noise "${KAPPA_NOISE:-8}" --noisy-fraction "${NOISY_FRACTION:-0}" --burn-in "${BURN_IN:-100}" --output "${OUTPUT:-results/phase_chain}" -- "${SPARSE[@]}" "$@"
