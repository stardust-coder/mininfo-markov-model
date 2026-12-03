from functools import partial
from numbers import Integral
import numpy as np


def _harmonic(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError('Phase multipliers must be positive integers')
    return int(value)


def ar_features(w):
    return w[0, 0] * w[1:, 0]


def var_features(w):
    return np.einsum('i,lj->lij', w[0], w[1:]).ravel()


def torus_features(w, target_multiplier=1, source_multiplier=1):
    """Layout: lag, target, source, cos/sin target, cos/sin source."""
    a = _harmonic(target_multiplier) * np.asarray(w)[0]
    b = _harmonic(source_multiplier) * np.asarray(w)[1:]
    u = np.stack((np.cos(a), np.sin(a)), axis=-1)
    v = np.stack((np.cos(b), np.sin(b)), axis=-1)
    return np.einsum('ia,ljb->lijab', u, v).ravel()


def phase_difference_features(w, target_multiplier=1, source_multiplier=1):
    """All lags in w; angle = m * current target - n * past source."""
    w = np.asarray(w)
    delta = _harmonic(target_multiplier) * w[0][None, :, None] - _harmonic(source_multiplier) * w[1:, None, :]
    return np.stack((np.cos(delta), np.sin(delta)), axis=-1).ravel()


def phase_amplitude_features(w, source_multiplier=1, *, target_multiplier=1, phase_difference=False):
    """Rows: [phase block, amplitude block]; all lags 1,...,len(w)-1.

    Default: A_i(t) times cos/sin(n*phi_j(t-lag)).
    Optional phase_difference: A_i(t) times cos/sin(m*phi_i(t)-n*phi_j(t-lag)).
    Layout: (lag, amplitude target, phase source, cos/sin).
    """
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[1] < 2 or w.shape[1] % 2:
        raise ValueError('Expected equal phase and amplitude blocks')
    m, n = _harmonic(target_multiplier), _harmonic(source_multiplier)
    if not phase_difference and m != 1:
        raise ValueError('target_multiplier requires phase_difference=True for PAC')
    p = w.shape[1] // 2
    phase = n * w[1:, :p]
    if phase_difference:
        delta = m * w[0, :p][None, :, None] - phase[:, None, :]
        trig = np.stack((np.cos(delta), np.sin(delta)), axis=-1)
    else:
        trig = np.stack((np.cos(phase), np.sin(phase)), axis=-1)[:, None, :, :]
    return (w[0, p:][None, :, None, None] * trig).ravel()


def _feature_spec(h):
    """Recognize built-ins and keyword-only functools.partial bindings.

    Other callables keep the generic design path. Validate bindings through
    the feature function itself before using a specialized kernel.
    """
    base, kw = h, {}
    if isinstance(h, partial) and not h.args:
        base, kw = h.func, h.keywords or {}
    if base in (torus_features, phase_difference_features, phase_amplitude_features):
        allowed = {'target_multiplier', 'source_multiplier'}
        if base is phase_amplitude_features:
            allowed.add('phase_difference')
        if not set(kw) <= allowed:
            return h, 1, 1, False
        m = _harmonic(kw.get('target_multiplier', 1))
        n = _harmonic(kw.get('source_multiplier', 1))
        diff = bool(kw.get('phase_difference', False))
        if base is phase_amplitude_features and not diff and m != 1:
            raise ValueError('target_multiplier requires phase_difference=True for PAC')
        return base, m, n, diff
    return h, 1, 1, False
