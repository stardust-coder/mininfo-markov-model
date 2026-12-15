"""Shared circular-shift inference. Max-stat tests the joint complete null."""
import numpy as np

CORRECTIONS = ('bh', 'by', 'holm', 'max-stat', 'none')


def adjust(p, eligible=None, correction='bh'):
    p = np.asarray(p, float)
    eligible = np.ones(p.shape, bool) if eligible is None else np.asarray(eligible, bool)
    ids = np.flatnonzero((eligible & np.isfinite(p)).ravel())
    ids = ids[np.argsort(p.ravel()[ids])]
    v = p.ravel()[ids]; m = int(eligible.sum())
    ranks = np.arange(1, len(ids)+1)
    if correction == 'holm':
        q = np.maximum.accumulate((m-ranks+1)*v)
    elif correction in ('bh','by'):
        factor = np.sum(1/np.arange(1,m+1)) if correction=='by' else 1
        q = np.minimum.accumulate((factor*m*v/ranks)[::-1])[::-1]
    elif correction == 'none':
        q = v
    else:
        raise ValueError('Unknown marginal correction: '+correction)
    out = np.full(p.shape, np.nan); out.ravel()[ids] = np.minimum(1,q)
    return out


def circular_shifts(n, count, seed):
    if n < 2 or count < 1:
        raise ValueError('Need at least two observations and one surrogate')
    return np.arange(1,n) if count >= n-1 else np.random.default_rng(seed).choice(np.arange(1,n),count,replace=False)


def rank_p(observed, null):
    return (1+np.count_nonzero(np.asarray(null)>=observed-1e-12))/(len(null)+1)


def joint_offsets(n, count, p, seed):
    # Independent uniform node shifts, including identity, sampled with replacement
    # from the joint group (not repeated sampling from a single pair's shift orbit).
    return np.random.default_rng(seed).integers(0,n,size=(count,p))


def max_adjust(weights, eligible, maxima):
    return np.array([rank_p(w,maxima) if ok and np.isfinite(w) else np.nan
                     for w,ok in zip(weights.ravel(),eligible.ravel())]).reshape(weights.shape)
