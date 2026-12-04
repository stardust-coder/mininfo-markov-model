set -e

for D in 1; do
    for STATE in 000 003 006 014; do
        FEATURES=phase-amplitude \
        ORDER=$D \
        GROUP_MODE=edge-lag \
        OUTPUT=results/eeg_pac_raw/patient02/trial00/${STATE}/d${D} \
        bash scripts/run_sparse.sh \
            data/eeg_pac/patient02/trial00/${STATE}/data.npy
    done
done