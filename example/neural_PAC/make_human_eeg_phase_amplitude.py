from pathlib import Path
from neural_data import (
    load_human_eeg,
    human_channel_indices,
    extract_pac,
    save_pac,
)

dataset = load_human_eeg(
    patient_id=2,
    state_id="000",
    data_dir=Path("../data/Sedation-RestingState"),
)

result = extract_pac(
    dataset,
    phase_band=(4, 8),
    amplitude_band=(35, 80),
    channels=human_channel_indices(dataset, 19),
    trials=[0],
    normalization="mean",
)

save_pac(result, "pac_eeg")

print(result.phase.shape)
print(result.amplitude.shape)
print(result.matrix().shape)