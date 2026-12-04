# python examples/human_eeg/make_eeg.py \
#     --data-dir ../data/Sedation-RestingState \
#     --patient 2 \
#     --state 000 \
#     --trial 0 \
#     --dim 19 \
#     --mode phase-phase \
#     --phase-band 8 13 \
#     --edge-seconds 2

set -e

DATA_DIR=../data/Sedation-RestingState
DATA_ROOT=data/eeg_pac/patient02/trial00

for STATE in 000 003 006 014; do
    python examples/human_eeg/make_eeg.py \
        --data-dir "$DATA_DIR" \
        --patient 2 \
        --state "$STATE" \
        --trial 0 \
        --dim 5 \
        --mode phase-amplitude \
        --phase-band 0.5 1.5 \
        --amplitude-band 8 15 \
        --normalization fixed \
        --amplitude-scale 1e-6 \
        --edge-seconds 2 \
        --output "${DATA_ROOT}/${STATE}/data.npy"
done