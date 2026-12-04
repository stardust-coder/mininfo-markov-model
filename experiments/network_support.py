"""Support mapping for sparse CLI edge and edge-lag grouping."""
import numpy as np


def lag_support(active_groups, dim, order, group_mode='edge'):
    """Free parameter blocks (lag, target, source), not tests of nonzero coefficients."""
    if dim < 1 or order < 1 or group_mode not in ('edge', 'edge-lag'):
        raise ValueError('Invalid network layout or group mode')
    size = dim * dim * (order if group_mode == 'edge-lag' else 1)
    ids = np.asarray(active_groups, dtype=int)
    if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= size):
        raise ValueError('Active group ID outside network layout')
    mask = np.zeros(size, dtype=bool)
    mask[ids] = True
    if group_mode == 'edge':
        return np.broadcast_to(mask.reshape(1, dim, dim), (order, dim, dim)).copy()
    return mask.reshape(order, dim, dim)


def support_counts(records, dim, order=1, group_mode='edge'):
    """Columns: channel pairs, cross-channel pairs, lag blocks, cross-channel lag blocks."""
    counts = np.full((len(records), 4), np.nan)
    for i, r in enumerate(records):
        if r['status'] == 'path_failed':
            continue
        lag = lag_support(r['active_groups'], dim, order, group_mode)
        adj = lag.any(axis=0)
        counts[i] = (adj.sum(), adj.sum()-np.trace(adj), lag.sum(),
                     lag.sum()-np.trace(lag, axis1=1, axis2=2).sum())
    return counts.T
