#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=../data/Sedation-RestingState

PATIENTS=(3 5 6 7 8 9 10 13 14 18 20 22 23 24 25 26 27 28 29)
TRIALS=(0 1 2 3 4 5)
MODELS=(1 2 3 4 5)

declare -A PATIENT_STATES=(
    [2]="000 003 006 014"
    [3]="003 008 021 026"
    [5]="004 009 022 027"
    [6]="003 008 013 026"
    [7]="003 008 021 027"
    [8]="004 010 015 028"
    [9]="003 008 021 026"
    [10]="005 010 015 028"
    [13]="003 008 013 026"
    [14]="007 011 016 031"
    [18]="003 009 014 027"
    [20]="004 009 022 027"
    [22]="004 009 014 015"
    [23]="003 008 022 027"
    [24]="003 010 015 028"
    [25]="003 008 021 026"
    [26]="003 008 013 026"
    [27]="001 010 023 028"
    [28]="004 011 016 029"
    [29]="005 010 023 028"
)

for PATIENT in "${PATIENTS[@]}"; do

    PATIENT_ID=$(printf "%02d" "$PATIENT")
    read -r -a STATES <<< "${PATIENT_STATES[$PATIENT]}"

    for TRIAL in "${TRIALS[@]}"; do

        TRIAL_ID=$(printf "%02d" "$TRIAL")

        DATA_ROOT=data/eeg_pac_sA/patient${PATIENT_ID}/trial${TRIAL_ID}
        RESULT_ROOT=results/pac_sA/patient${PATIENT_ID}/trial${TRIAL_ID}

        echo "===== Patient ${PATIENT_ID}, Trial ${TRIAL_ID} ====="

        # Generate phase-amplitude data
        for STATE in "${STATES[@]}"; do
            mkdir -p "${DATA_ROOT}/${STATE}"

            python examples/human_eeg/make_eeg.py \
                --data-dir "$DATA_DIR" \
                --patient "$PATIENT" \
                --state "$STATE" \
                --trial "$TRIAL" \
                --dim 5 \
                --mode phase-amplitude \
                --phase-band 0.5 1.5 \
                --amplitude-band 8 15 \
                --normalization fixed \
                --amplitude-scale 1e-6 \
                --edge-seconds 2 \
                --output "${DATA_ROOT}/${STATE}/data.npy"
        done

        # Fit models using four GPUs
        for M in "${MODELS[@]}"; do
            echo "===== Patient ${PATIENT_ID}, Trial ${TRIAL_ID}, Model ${M} ====="

            PIDS=()

            for G in 0 1 2 3; do
                STATE=${STATES[$G]}

                MODEL=$M \
                DEVICE=cuda:$G \
                OUTPUT="${RESULT_ROOT}/model${M}/${STATE}" \
                bash experimental/pac/run_pac.sh \
                    "${DATA_ROOT}/${STATE}/data.npy" &

                PIDS+=("$!")
            done

            FAILED=0

            for PID in "${PIDS[@]}"; do
                wait "$PID" || FAILED=1
            done

            if (( FAILED )); then
                echo "Failed: Patient ${PATIENT_ID}, Trial ${TRIAL_ID}, Model ${M}" >&2
                exit 1
            fi
        done
    done
done

echo "All experiments completed."