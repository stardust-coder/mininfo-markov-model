#!/usr/bin/env bash

set -euo pipefail

DATA_DIR=../data/Sedation-RestingState
PATIENT=2
PATIENT_ID=$(printf "%02d" "$PATIENT")

STATES=(000 003 006 014)
STRIDES=(10)

ARTG_THRESHOLD=0.5
TE_THRESHOLD=0.01

METHODS=(
    plv
    pli
    fourier_var
    phase_dynamics
    artg_dense
    artg_sparse
    artg_dense_te
    mimm
)

RUN_ID=$(date '+%Y%m%d_%H%M%S')

TOTAL=$((${#METHODS[@]} * ${#STATES[@]} * ${#STRIDES[@]}))
COUNT=0
START_ALL=$SECONDS

# ==================================================
# 1. Data generation
# ==================================================

for STRIDE in "${STRIDES[@]}"; do

    DATA_ROOT="data/eeg_ppc_alpha/patient${PATIENT_ID}/stride${STRIDE}"

    for STATE in "${STATES[@]}"; do

        echo "===== Generating: STATE=$STATE STRIDE=$STRIDE ====="

        python examples/human_eeg/make_eeg.py \
            --data-dir "$DATA_DIR" \
            --patient "$PATIENT" \
            --state "$STATE" \
            --dim 5 \
            --mode phase-phase \
            --phase-band 8 15 \
            --stride "$STRIDE" \
            --output "${DATA_ROOT}/${STATE}/data.npy"

    done
done

# ==================================================
# 2. Experiments
# ==================================================

for STRIDE in "${STRIDES[@]}"; do

    DATA_ROOT="data/eeg_ppc_alpha/patient${PATIENT_ID}/stride${STRIDE}"
    RESULT_ROOT="results/ppc_alpha/patient${PATIENT_ID}/stride${STRIDE}"
    LOG_ROOT="logs/ppc_alpha/patient${PATIENT_ID}/stride${STRIDE}/${RUN_ID}"

    for M in "${METHODS[@]}"; do
        for STATE in "${STATES[@]}"; do

            COUNT=$((COUNT + 1))
            START=$SECONDS

            DATA="${DATA_ROOT}/${STATE}/data.npy"
            OUT="${RESULT_ROOT}/${M}/${STATE}"
            LOG="${LOG_ROOT}/${M}/${STATE}.log"

            mkdir -p "$(dirname "$LOG")"

            echo ""
            echo "========================================"
            echo "[$COUNT/$TOTAL] METHOD=$M STATE=$STATE STRIDE=$STRIDE"
            echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
            echo "========================================"

            case "$M" in

                mimm)
                    FEATURES=phase-difference \
                    OUTPUT="$OUT" \
                    PYTHONUNBUFFERED=1 \
                    bash scripts/run_sparse.sh "$DATA" \
                        2>&1 | tee "$LOG"
                    ;;

                artg_dense)
                    env -u TE_THRESHOLD \
                        METHOD="$M" \
                        ARTG_THRESHOLD="$ARTG_THRESHOLD" \
                        OUTPUT="$OUT" \
                        PYTHONUNBUFFERED=1 \
                        bash benchmarks/ppc/run_ppc.sh "$DATA" \
                        2>&1 | tee "$LOG"
                    ;;

                artg_dense_te|artg_sparse_te)
                    env -u ARTG_THRESHOLD \
                        METHOD="$M" \
                        TE_THRESHOLD="$TE_THRESHOLD" \
                        OUTPUT="$OUT" \
                        PYTHONUNBUFFERED=1 \
                        bash benchmarks/ppc/run_ppc.sh "$DATA" \
                        2>&1 | tee "$LOG"
                    ;;

                *)
                    env -u ARTG_THRESHOLD -u TE_THRESHOLD \
                        METHOD="$M" \
                        OUTPUT="$OUT" \
                        PYTHONUNBUFFERED=1 \
                        bash benchmarks/ppc/run_ppc.sh "$DATA" \
                        2>&1 | tee "$LOG"
                    ;;

            esac

            echo "----------------------------------------"
            echo "Completed: METHOD=$M STATE=$STATE STRIDE=$STRIDE"
            echo "Elapsed: $((SECONDS - START)) seconds"
            echo "Total elapsed: $((SECONDS - START_ALL)) seconds"
            echo "----------------------------------------"

        done
    done
done

# ==================================================
# 3. Comparison
# ==================================================

for STRIDE in "${STRIDES[@]}"; do

    RESULT_ROOT="results/ppc_alpha/patient${PATIENT_ID}/stride${STRIDE}"

    for STATE in "${STATES[@]}"; do

        echo "===== Comparing: STATE=$STATE STRIDE=$STRIDE ====="

        python -m benchmarks.ppc.compare \
            --models \
                "MIMM=${RESULT_ROOT}/mimm/${STATE}" \
                "AR-TG-Dense=${RESULT_ROOT}/artg_dense/${STATE}" \
                "AR-TG-Sparse=${RESULT_ROOT}/artg_sparse/${STATE}" \
                "AR-TG-Dense-TE=${RESULT_ROOT}/artg_dense_te/${STATE}" \
                "Fourier-VAR=${RESULT_ROOT}/fourier_var/${STATE}" \
                "Phase-Dynamics=${RESULT_ROOT}/phase_dynamics/${STATE}" \
                "PLV=${RESULT_ROOT}/plv/${STATE}" \
                "PLI=${RESULT_ROOT}/pli/${STATE}" \
            --output "${RESULT_ROOT}/comparison/${STATE}"

    done
done

echo ""
echo "========================================"
echo "All experiments and comparisons completed."
echo "Total experiments: $TOTAL"
echo "Total elapsed: $((SECONDS - START_ALL)) seconds"
echo "========================================"