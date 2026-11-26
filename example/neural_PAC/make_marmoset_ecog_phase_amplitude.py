from neural_data import (
    load_marmoset_ecog,
    extract_pac,
    save_pac,
)

dataset = load_marmoset_ecog(
    animal="Ji",
    session_index=1,
    channels=[1, 2, 3, 4, 5],
    samplerate=1000,
)

result = extract_pac(
    dataset,
    phase_band=(4, 8),
    amplitude_band=(60, 100),
    window=slice(2000, 6000),
    normalization="mean",
)

save_pac(result, "pac_ecog")