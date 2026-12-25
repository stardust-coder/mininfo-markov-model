"""Shared rectangular independent-series input convention.

A 2D array is a single series; a 3D array is (trial, time, feature).
No temporal calculation may flatten a 3D input before constructing lags.
"""
import json
from pathlib import Path
import warnings
import numpy as np


def series(x, min_length=1):
    x = np.asarray(x, dtype=float)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if (x.ndim not in (2, 3) or min(x.shape) < 1
            or x.shape[-2] < min_length or not np.isfinite(x).all()):
        raise ValueError('Expected finite (time, features) or (trial, time, features) data with sufficient samples in each trial')
    return x


def trials(x, min_length=1):
    x = series(x, min_length)
    return x[None, ...] if x.ndim == 2 else x


def load_series(path, allow_vector=False):
    path = Path(path)
    x = np.load(path, allow_pickle=False)
    if allow_vector and x.ndim == 1: x=x[:,None]
    # Old EEG files may be flattened with known epoch boundaries. Never
    # silently treat them as continuous, even if the metadata is stale.
    meta = path.with_name('data_info.json' if path.name == 'data.npy' else path.stem + '_info.json')
    if x.ndim == 2 and meta.is_file():
        info = json.loads(meta.read_text())
        if info.get('concatenated_trials') and len(info.get('trial_lengths', [])) > 1:
            raise ValueError('Legacy concatenated EEG epochs: regenerate with the multi-trial make_eeg.py before fitting')
    return series(x)


def lag_targets(x, order):
    return np.concatenate([r[order:] for r in trials(x, order+1)], axis=0)


def n_transitions(x, order):
    a = trials(x, order+1)
    return a.shape[0] * (a.shape[1] - order)


def ic_warning(x, name):
    count = len(trials(x))
    if count > 1:
        warnings.warn(f'{name}: N={count} independent trials; multi-trial information criterion is provisional and its mathematical justification is not established.', RuntimeWarning, stacklevel=2)


def metadata(x):
    a = trials(x)
    return dict(n_trials=int(a.shape[0]), trial_lengths=[int(a.shape[1])]*len(a),
                trial_layout='trial,time,feature' if len(a)>1 else 'time,feature')
