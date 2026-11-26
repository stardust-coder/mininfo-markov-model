from pathlib import Path
from neural_data import (
    load_marmoset_ecog,
    extract_event_pac,
    save_pac,
    _load_marmoset_event_samples,
)

dataset = load_marmoset_ecog(
    animal="Ji",
    session_index=1,
    channels=[1, 2, 3, 4, 5],
    samplerate=1000,
)

events = _load_marmoset_event_samples(
    Path(dataset.metadata["source"]) / "Event.mat",
    event_key="cntEvent",
    event_sample_column=5,
    event_time_unit="samples_matlab",
    samplerate=dataset.samplerate,
)

result = extract_event_pac(
    dataset,
    events,
    phase_band=(4, 8),
    amplitude_band=(60, 100),
    epoch_window=(-1.5, 1.5),
    normalization="mean",
)

save_pac(result, "pac_events")