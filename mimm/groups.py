import numpy as np

def var_groups(p, order, mode='edge'):
    """Group labels aligned with var_features; edge groups span all lags; edge-lag groups select each lag/pair."""
    if p < 1 or order < 1:
        raise ValueError('p and order must be positive')
    if mode == 'edge':
        return np.tile(np.arange(p*p), order)
    if mode == 'edge-lag':
        return np.arange(order*p*p)
    if mode == 'lag':
        return np.repeat(np.arange(order), p*p)
    if mode == 'source':
        return np.tile(np.arange(p), order*p)
    if mode == 'target':
        return np.tile(np.repeat(np.arange(p), p), order)
    if mode == 'element':
        return np.arange(order*p*p)
    raise ValueError('Unknown grouping mode')


def _groups(k, groups, weights):
    labels = np.arange(k) if groups is None else np.asarray(groups)
    if labels.shape != (k,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('groups must contain one integer label per feature')
    ids = np.unique(labels)
    idx = [np.flatnonzero(labels == g) for g in ids]
    w = np.sqrt([len(i) for i in idx]) if weights is None else np.asarray(weights, float)
    if w.shape != (len(ids),) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('weights must be positive, in sorted group-label order')
    return ids, idx, w


def torus_groups(p, order, mode='edge'):
    if mode == 'element':
        return np.arange(4*order*p*p)
    return np.repeat(var_groups(p, order, mode), 4)


def phase_difference_groups(p, order, mode='edge'):
    if mode == 'element':
        return np.arange(2*order*p*p)
    return np.repeat(var_groups(p, order, mode), 2)


def phase_amplitude_groups(p, order=1, mode='edge'):
    """p is the number of phase (and amplitude) channels, not total columns."""
    return phase_difference_groups(p, order, mode)
