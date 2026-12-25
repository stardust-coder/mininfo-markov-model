#!/usr/bin/env bash
set -euo pipefail
DATA=${1:?Usage: bash scripts/run_ppc_baseline.sh data.npy}
[[ $DATA = /* ]] || DATA="$PWD/$DATA"
if [[ -n ${TEST_DATA:-} && $TEST_DATA != /* ]]; then TEST_DATA="$PWD/$TEST_DATA"; fi
cd "$(dirname "$0")/.."
MIMM_COMMON_ONLY=1 source scripts/common.sh
METHOD=${METHOD:?Specify METHOD explicitly (e.g. artg_dense or artg_sparse)}
case "$METHOD" in artg_*) DEFAULT_DEVICES=cuda:0,cuda:1,cuda:2,cuda:3; DEFAULT_L2=0;; *) DEFAULT_DEVICES=cpu; DEFAULT_L2=1e-5;; esac
if [[ -n ${DEVICES:-} && -n ${DEVICE:-} ]]; then echo "Specify DEVICES or DEVICE, not both" >&2; exit 2; fi
if [[ -n ${GROUP_WEIGHTS:-} && -n ${GROUP_WEIGHT:-} && $GROUP_WEIGHTS != "$GROUP_WEIGHT" ]]; then echo "Conflicting GROUP_WEIGHTS and GROUP_WEIGHT" >&2; exit 2; fi
OUTPUT=${OUTPUT:-results/ppc_benchmark/$METHOD}
EXTRA=()
if [[ ${SAVE_FIGURES:-1} == 0 ]]; then EXTRA+=(--no-figures); fi
if [[ -n ${ARTG_FORM:-} ]]; then EXTRA+=(--artg-form "$ARTG_FORM"); fi
if [[ $METHOD == artg_sparse ]]; then
    EXTRA+=(--artg-criterion "${ARTG_CRITERION:-aic}")
    if [[ -n ${ARTG_HAC_LAG:-} ]]; then EXTRA+=(--artg-hac-lag "$ARTG_HAC_LAG"); fi
fi
if [[ -n ${ARTG_THRESHOLD:-} ]]; then EXTRA+=(--artg-threshold "$ARTG_THRESHOLD"); fi
if [[ -n ${TEST_DATA:-} ]]; then EXTRA+=(--test-data "$TEST_DATA"); fi
if [[ -n ${TE_THRESHOLD:-} ]]; then EXTRA+=(--te-threshold "$TE_THRESHOLD"); fi
if [[ -n ${TE_GAP:-} ]]; then EXTRA+=(--te-gap "$TE_GAP"); fi
"${PYTHON:-python}" -u -m benchmarks.ppc.run --data "$DATA" --output "$OUTPUT" --method "$METHOD" --order "${ORDER:-1}" --l2 "${L2:-$DEFAULT_L2}" --refit-ridge "${REFIT_RIDGE:-0}" --refit-tol "${REFIT_TOL:-1e-7}" --max-iter "${MAX_ITER:-5000}" --refit-max-iter "${REFIT_MAX_ITER:-2000}" --correction "${CORRECTION:-bh}" --n-surrogates "${N_SURROGATES:-999}" --bins "${BINS:-8}" --seed "${SEED:-0}" --significance "${SIGNIFICANCE:-0.05}" --devices "${DEVICES:-${DEVICE:-$DEFAULT_DEVICES}}" --group-mode "${GROUP_MODE:-edge}" --weights "${GROUP_WEIGHTS:-${GROUP_WEIGHT:-unit}}" --artg-solver "${ARTG_SOLVER:-newton}" --te-train-fraction "${TE_TRAIN_FRACTION:-.7}" --te-draws "${TE_DRAWS:-128}" --te-cov-ridge "${TE_COV_RIDGE:-0}" "${TUNING[@]}" "${EXTRA[@]}"
