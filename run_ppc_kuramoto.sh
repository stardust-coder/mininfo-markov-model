#!/usr/bin/env bash

set -euo pipefail

KS=(0.4 0.9 1 2 3)
STRIDES=(1 10)

N_SAMPLES=2000
DT=0.01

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

TOTAL=$((${#KS[@]} * ${#STRIDES[@]} * ${#METHODS[@]}))
COUNT=0
START_ALL=$SECONDS

# ==================================================
# 1. Data generation
# ==================================================

for K in "${KS[@]}"; do
    for STRIDE in "${STRIDES[@]}"; do

        T=$(awk -v n="$N_SAMPLES" -v dt="$DT" -v s="$STRIDE" \
            'BEGIN {print n * dt * s}')

        DATA_ROOT="data/kuramoto_ppc/K${K}/stride${STRIDE}"
        mkdir -p "$DATA_ROOT"

        echo ""
        echo "===== Generating data: K=$K STRIDE=$STRIDE T=$T ====="

        python examples/kuramoto/make_kuramoto.py \
            --nodes 5 \
            --base-k "$K" \
            --seed 42 \
            --directed \
            --T "$T" \
            --dt "$DT" \
            --stride "$STRIDE" \
            --edge-probability 0.2 \
            --noise-kappa 300 \
            --output "${DATA_ROOT}/data.npy"

    done
done

# ==================================================
# 2. Experiments
# ==================================================

for K in "${KS[@]}"; do
    for STRIDE in "${STRIDES[@]}"; do

        DATA="data/kuramoto_ppc/K${K}/stride${STRIDE}/data.npy"
        RESULT_ROOT="results/kuramoto_ppc/K${K}/stride${STRIDE}"
        LOG_ROOT="logs/kuramoto_ppc/K${K}/stride${STRIDE}"

        mkdir -p "$RESULT_ROOT/figures" "$LOG_ROOT"
        DATA_ROOT=$(dirname "$DATA")
        cp "$DATA_ROOT/figures/true_graph.png" \
        "$RESULT_ROOT/figures/true_graph.png"
        cp "$DATA_ROOT/figures/K_true.png" \
        "$RESULT_ROOT/figures/K_true.png"

        for M in "${METHODS[@]}"; do

            COUNT=$((COUNT + 1))
            START=$SECONDS

            OUT="${RESULT_ROOT}/${M}"
            LOG="${LOG_ROOT}/${M}.log"

            echo ""
            echo "========================================"
            echo "[$COUNT/$TOTAL] K=$K STRIDE=$STRIDE METHOD=$M"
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
            echo "Completed: K=$K STRIDE=$STRIDE METHOD=$M"
            echo "Elapsed: $((SECONDS - START)) seconds"
            echo "Total elapsed: $((SECONDS - START_ALL)) seconds"
            echo "----------------------------------------"

        done
    done
done

# ==================================================
# 3. Comparison
# ==================================================

for K in "${KS[@]}"; do
    for STRIDE in "${STRIDES[@]}"; do

        DATA_ROOT="data/kuramoto_ppc/K${K}/stride${STRIDE}"
        RESULT_ROOT="results/kuramoto_ppc/K${K}/stride${STRIDE}"

        echo ""
        echo "===== Comparing: K=$K STRIDE=$STRIDE ====="

        python -m benchmarks.ppc.compare \
            --models \
                "MIMM=${RESULT_ROOT}/mimm" \
                "AR-TG-Dense=${RESULT_ROOT}/artg_dense" \
                "AR-TG-Sparse=${RESULT_ROOT}/artg_sparse" \
                "AR-TG-Dense-TE=${RESULT_ROOT}/artg_dense_te" \
                "Fourier-VAR=${RESULT_ROOT}/fourier_var" \
                "Phase-Dynamics=${RESULT_ROOT}/phase_dynamics" \
                "PLV=${RESULT_ROOT}/plv" \
                "PLI=${RESULT_ROOT}/pli" \
            --truth "${DATA_ROOT}/true_graph.npy" \
            --output "${RESULT_ROOT}/comparison"

    done
done

echo ""
echo "========================================"
echo "All experiments and comparisons completed."
echo "Total experiments: $TOTAL"
echo "Total elapsed: $((SECONDS - START_ALL)) seconds"
echo "========================================"