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
from examples.epoch_selection import selection, epoch_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--patient', type=int, required=True)
    p.add_argument('--state', required=True)
    p.add_argument('--start-epoch', type=int)
    p.add_argument('--n-epochs', type=epoch_count)
    p.add_argument('--epoch-indices', type=int, nargs='+')
    p.add_argument('--stride', type=int, default=1, help='Keep every stride-th sample within each independently transformed epoch')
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
    if a.stride < 1:
        p.error('--stride must be positive')

    d = load_human_eeg(a.patient, a.state, data_dir=a.data_dir)
    if d.samplerate != 250:
        p.error('Expected 250 Hz EEG')
    try:
        epoch_indices = selection(a.start_epoch, a.n_epochs, a.epoch_indices, available=d.n_epochs)
        channels = human_channel_indices(d, a.dim)
        if a.mode == 'phase-amplitude':
            r = extract_pac(d, a.phase_band, a.amplitude_band, channels=channels,
                            epoch_indices=epoch_indices, edge_seconds=a.edge_seconds,
                            normalization=a.normalization, amplitude_scale=a.amplitude_scale)
            epochs, meta = np.concatenate([r.phase, r.amplitude], axis=2), r.metadata
        else:
            phase, meta = extract_phase(d, a.phase_band, channels=channels,
                                        epoch_indices=epoch_indices, edge_seconds=a.edge_seconds)
            epochs = phase
        length = epochs.shape[1]
        # Preserve epoch boundaries, including the sampling grid.
        sampled = epochs[:, ::a.stride, :]
        x = sampled[0] if len(epoch_indices)==1 else sampled
        meta = {**meta, 'original_samplerate': d.samplerate,
                'samplerate': d.samplerate / a.stride, 'stride': a.stride,
                'n_epochs': len(epoch_indices), 'epoch_lengths': [sampled.shape[1]] * len(epoch_indices),
                'epoch_lengths_before_stride': [length] * len(epoch_indices),
                'epoch_layout': 'time,feature' if len(epoch_indices)==1 else 'epoch,time,feature',
                'stride_scope': 'within_epoch', 'concatenated_epochs': False}
        meta['epoch_indices'] = epoch_indices
        if 'epoch_selection' in d.metadata:
            meta['selected_source_epochs'] = [d.metadata['epoch_selection'][i] for i in epoch_indices]
        save_data(x, {**meta, 'features': a.mode, 'patient': a.patient,
                      'state_id': a.state}, output=a.output)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
