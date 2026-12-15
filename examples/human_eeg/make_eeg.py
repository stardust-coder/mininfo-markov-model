"""Prepare independently transformed EEG epochs for phase-phase or phase-amplitude MIMM."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.common import save_data
from examples.neural_data import (
    load_human_eeg, human_channel_indices, extract_pac, extract_phase,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--patient', type=int, required=True)
    p.add_argument('--state', required=True)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--trial', type=int, help='Single zero-based epoch index')
    selection.add_argument('--trials', type=int, nargs='+', help='Zero-based epoch indices (default: 0)')
    p.add_argument('--stride', type=int, default=1, help='Keep every stride-th sample after concatenating transformed epochs')
    p.add_argument('--dim', type=int, default=5, choices=[5, 19, 61, 91])
    p.add_argument('--mode', choices=['phase-phase', 'phase-amplitude'],
                   default='phase-amplitude')
    p.add_argument('--phase-band', type=float, nargs=2, default=(.5, 1.5))
    p.add_argument('--amplitude-band', type=float, nargs=2, default=(8, 15))
    p.add_argument('--edge-seconds', type=float, default=0)
    p.add_argument('--normalization', choices=['none', 'mean', 'fixed'], default='none')
    p.add_argument('--amplitude-scale', type=float, default=None,
                   help='Positive common amplitude divisor for fixed normalization')
    p.add_argument('--output', type=Path, default=Path('data.npy'))
    a = p.parse_args()

    if a.normalization == 'fixed':
        if a.amplitude_scale is None or not np.isfinite(a.amplitude_scale) or a.amplitude_scale <= 0:
            p.error('--normalization fixed requires a finite positive --amplitude-scale')
    elif a.amplitude_scale is not None:
        p.error('--amplitude-scale requires --normalization fixed')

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
    trials = [a.trial] if a.trial is not None else (a.trials if a.trials is not None else [0])
    if min(trials) < 0 or len(set(trials)) != len(trials):
        p.error('Trial indices must be nonnegative and unique')
    if a.stride < 1:
        p.error('--stride must be positive')

    d = load_human_eeg(a.patient, a.state, data_dir=a.data_dir)
    if d.samplerate != 250:
        p.error('Expected 250 Hz EEG')
    if max(trials) >= d.n_trials:
        p.error(f'Requested trial indices exceed available range [0, {d.n_trials - 1}]; specify --trials explicitly')
    try:
        channels = human_channel_indices(d, a.dim)
        if a.mode == 'phase-amplitude':
            r = extract_pac(d, a.phase_band, a.amplitude_band, channels=channels,
                            trials=trials, edge_seconds=a.edge_seconds,
                            normalization=a.normalization, amplitude_scale=a.amplitude_scale)
            epochs, meta = np.concatenate([r.phase, r.amplitude], axis=2), r.metadata
        else:
            phase, meta = extract_phase(d, a.phase_band, channels=channels,
                                        trials=trials, edge_seconds=a.edge_seconds)
            epochs = phase
        length = epochs.shape[1]
        # Keep one sampling grid across the concatenation, not one per epoch.
        offsets = [(i * length + a.stride - 1) // a.stride
                   for i in range(len(trials) + 1)]
        x = epochs.reshape(-1, epochs.shape[-1])[::a.stride]
        meta = {**meta, 'original_samplerate': d.samplerate,
                'samplerate': d.samplerate / a.stride, 'stride': a.stride,
                'trial_lengths': np.diff(offsets).tolist(),
                'trial_offsets': offsets,
                'trial_lengths_before_stride': [length] * len(trials),
                'stride_scope': 'concatenated',
                'concatenated_trials': True}
        if len(trials) > 1:
            print('WARNING: concatenated epochs are not one continuous time series; downstream temporal inference currently treats epoch boundaries as ordinary transitions.', file=sys.stderr)
        save_data(x, {**meta, 'features': a.mode, 'patient': a.patient,
                      'state_id': a.state}, output=a.output)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
