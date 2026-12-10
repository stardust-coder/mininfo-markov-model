#!/usr/bin/env bash
set -euo pipefail
DATA=${1:?Usage: bash experimental/pac/run_ridge_sweep.sh data.npy}
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
cd "$(dirname "$0")/../.."
ROOT=${OUTPUT:-results/pac_ridge_sweep}
read -ra devices <<< "${DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3}"
read -ra ridges <<< "${RIDGES:-1e-3 1e-4 1e-5 1e-6 1e-7 1e-8 1e-9 0}"
mkdir -p "$ROOT"
for ((i=0;i<${#ridges[@]};i+=${#devices[@]})); do
    for ((j=0;j<${#devices[@]} && i+j<${#ridges[@]};j++)); do
        r=${ridges[i+j]}; dev=${devices[j]}; out="$ROOT/ridge=$r"
        (
            if MODEL=2 DEVICE="$dev" OUTPUT="$out" bash experimental/pac/run_pac.sh "$DATA" --l2 "$r" --refit-ridge "$r"; then echo selection_ok; else echo selection_failed; fi
            if "${PYTHON:-python}" -m experimental.pac.information "$out" --device "$dev"; then echo information_ok; else echo information_failed; fi
        ) > "$ROOT/ridge=$r.log" 2>&1 &
    done
    wait
done
