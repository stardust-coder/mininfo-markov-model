set -e
# python examples/human_eeg/make_eeg.py \
#     --data-dir ../data/Sedation-RestingState \
#     --patient 2 \
#     --state 000 \
#     --trial 0 \
#     --dim 19 \
#     --mode phase-phase \
#     --phase-band 8 13 \
#     --edge-seconds 2

DATA_DIR=../data/Sedation-RestingState
DATA_ROOT=data/eeg_pac_sA/patient02/trial00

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

# DATA_DIR=../data/Sedation-RestingState
# DATA_ROOT=data/eeg_pac_TG/patient02/trial00

# for STATE in 000 003 006 014; do
#     python examples/human_eeg/make_eeg.py \
#         --data-dir "$DATA_DIR" \
#         --patient 2 \
#         --state "$STATE" \
#         --trial 0 \
#         --dim 5 \
#         --mode phase-amplitude \
#         --phase-band 4 7 \
#         --amplitude-band 25 45 \
#         --normalization fixed \
#         --amplitude-scale 1e-6 \
#         --edge-seconds 2 \
#         --output "${DATA_ROOT}/${STATE}/data.npy"
# done

python - <<'PY'
import numpy as np

x = np.load("data/eeg_pac_sA/patient02/trial00/000/data.npy")
A = x[:, 5:]

print("Shape:", x.shape)
print("Mean:", A.mean(axis=0))
print("Std:", A.std(axis=0))
print("Max:", A.max(axis=0))
PY