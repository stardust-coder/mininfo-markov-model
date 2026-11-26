#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then echo "Usage: bash scripts/run_sparse.sh DATA.npy [sparse options]" >&2; exit 2; fi
DATA=$1; shift
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
cd "$(dirname "$0")/.."
source scripts/common.sh
exec "$PYTHON" -m experiments.sparse_plic --data "$DATA" --features "${FEATURES:-var}" --order "${ORDER:-1}" --output "${OUTPUT:-results/sparse}" "${SPARSE[@]}" "$@"
