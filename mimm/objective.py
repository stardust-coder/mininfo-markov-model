import numpy as np
from scipy.special import expit
from .groups import _groups
from .ridge import ridge_vector

def _design(D):
    D = np.asarray(D, dtype=float)
    if D.ndim != 2 or min(D.shape) == 0 or not np.isfinite(D).all():
        raise ValueError('D must be a nonempty finite 2D matrix')
    return D


def _smooth(D, theta, l2=0.):
    l2 = ridge_vector(l2, len(theta))
    z = D @ theta
    return np.logaddexp(0., -z).mean() + np.dot(l2*theta,theta)/2, -D.T @ expit(-z)/len(D) + l2*theta


def _kkt(theta, grad, idx, thresholds):
    residual = []
    for i, a in zip(idx, thresholds):
        norm = np.linalg.norm(theta[i])
        residual.append(np.linalg.norm(grad[i]+a*theta[i]/norm) if norm else max(0., np.linalg.norm(grad[i])-a))
    return max(residual)


def lambda_max(D, groups=None, weights=None):
    """Smallest lambda for which zero is optimal (mean PLE convention)."""
    D = _design(D)
    _, idx, w = _groups(D.shape[1], groups, weights)
    g = -D.mean(axis=0)/2
    return max(np.linalg.norm(g[i])/a for i,a in zip(idx,w))




def group_penalty(theta, indices, thresholds):
    return sum(a*np.linalg.norm(theta[i]) for i,a in zip(indices,thresholds))


def group_prox(v, indices, thresholds):
    """Proximal map with thresholds already multiplied by step size."""
    out = v.copy()
    for i,a in zip(indices,thresholds):
        norm = np.linalg.norm(v[i])
        out[i] = 0. if norm <= a else v[i]*(1-a/norm)
    return out
