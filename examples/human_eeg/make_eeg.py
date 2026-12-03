"""Prepare a single EEG epoch for phase-phase or phase-amplitude MIMM."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.common import save_data
from examples.neural_data import (
    load_human_eeg, human_channel_indices, extract_pac, hilbert_feature,
)


def extract_phase(dataset, band, channels, trial, edge_seconds):
    """Filter the intact epoch, then crop; return (time, channel) and metadata."""
    fs = dataset.samplerate
    names = [dataset.channel_names[i] for i in channels]
    bad = set(dataset.metadata.get('bad_channels', [])) & set(names)
    if bad:
        raise ValueError(f'Selected bad channels: {sorted(bad)}')
    x = np.asarray(dataset.data[trial, channels, :], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Expected finite data; clean artifacts/gaps first')
    if np.any(np.ptp(x, axis=-1) == 0):
        raise ValueError('Constant channel/trial')
    margin = int(np.ceil(edge_seconds * fs))
    stop = dataset.n_times - margin
    if stop <= margin:
        raise ValueError('Recording too short for requested edge exclusion')
    phase = hilbert_feature(x, band, 'phase', samplerate=fs, filter_order=4)
    meta = dict(
        dataset=dataset.name, source_metadata=dataset.metadata,
        channel_names=names, trials=[trial], samplerate=fs,
        phase_band=list(band),
        filter='Butterworth SOS forward-backward + FFT Hilbert',
        filter_order=4, edge_samples=margin, edge_seconds_actual=margin/fs,
        phase_unit='radian', layout='phase only', normalization='none',
        window_samples=[margin, stop],
    )
    return phase[:, margin:stop].T, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--patient', type=int, required=True)
    p.add_argument('--state', required=True)
    p.add_argument('--trial', type=int, required=True, help='Zero-based epoch index')
    p.add_argument('--dim', type=int, default=5, choices=[5, 19, 61, 91])
    p.add_argument('--mode', choices=['phase-phase', 'phase-amplitude'],
                   default='phase-amplitude')
    p.add_argument('--phase-band', type=float, nargs=2, default=(.5, 1.5))
    p.add_argument('--amplitude-band', type=float, nargs=2, default=(8, 15))
    p.add_argument('--edge-seconds', type=float, default=2)
    p.add_argument('--normalization', choices=['none', 'mean'], default='none')
    p.add_argument('--output', type=Path, default=Path('data.npy'))
    a = p.parse_args()

    bands = [a.phase_band]
    if a.mode == 'phase-amplitude':
        bands.append(a.amplitude_band)
    elif a.normalization != 'none':
        p.error('Amplitude normalization is only available in phase-amplitude mode')
    for lo, hi in bands:
        if not .5 <= lo < hi <= 45:
            p.error('Expected ordered bands within the distributed passband 0.5–45 Hz')
    if a.mode == 'phase-amplitude' and a.phase_band[1] >= a.amplitude_band[0]:
        p.error('Phase and amplitude bands must not overlap')
    if not np.isfinite(a.edge_seconds) or a.edge_seconds < 0:
        p.error('--edge-seconds must be finite and nonnegative')
    if a.trial < 0:
        p.error('--trial must be nonnegative')

    d = load_human_eeg(a.patient, a.state, data_dir=a.data_dir)
    if d.samplerate != 250:
        p.error('Expected 250 Hz EEG')
    if a.trial >= d.n_trials:
        p.error(f'--trial must be in [0, {d.n_trials - 1}]')
    try:
        channels = human_channel_indices(d, a.dim)
        if a.mode == 'phase-amplitude':
            r = extract_pac(d, a.phase_band, a.amplitude_band, channels=channels,
                            trials=[a.trial], edge_seconds=a.edge_seconds,
                            normalization=a.normalization)
            x, meta = r.matrix(), r.metadata
        else:
            x, meta = extract_phase(d, a.phase_band, channels, a.trial, a.edge_seconds)
        save_data(x, {**meta, 'features': a.mode, 'patient': a.patient,
                      'state_id': a.state}, output=a.output)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
