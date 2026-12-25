"""Takeuchi/composite-likelihood correction for conditional von Mises AR-TG."""
import numpy as np
from scipy.special import i0e, i1e


def hac(scores, lag, lengths=None):
    """Centered Bartlett long-run covariance, with denominator n at all lags."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    lengths = [n] if lengths is None else list(lengths)
    if not lengths or sum(lengths)!=n or min(lengths)<1:
        raise ValueError('Invalid score trial lengths')
    if not 0 <= lag < min(lengths):
        raise ValueError("HAC lag must be between 0 and n-1")
    s = scores - scores.mean(axis=0)
    J = s.T @ s / n
    blocks = np.split(s, np.cumsum(lengths)[:-1])
    for h in range(1, lag + 1):
        G = sum(b[h:].T @ b[:-h] for b in blocks) / n
        J += (1 - h / (lag + 1)) * (G + G.T)
    return (J + J.T) / 2


def effective_df(H, J):
    H = (H + H.T) / 2
    eig = np.linalg.eigvalsh(H)
    if not np.isfinite(eig).all() or eig[0] <= max(1e-12, 1e-10 * eig[-1]):
        raise np.linalg.LinAlgError("singular or ill-conditioned refit Hessian")
    value = float(np.trace(np.linalg.solve(H, J)))
    if not np.isfinite(value) or value < -1e-8:
        raise np.linalg.LinAlgError("invalid effective degrees of freedom")
    return max(0., value)


def target_derivatives(D, y, b):
    eta = D @ b
    k = np.linalg.norm(eta, axis=1)
    r = i1e(k) / i0e(k)
    safe = np.maximum(k, 1e-10)
    a = np.where(k < 1e-5, .5-k*k/16, r/safe)
    radial = np.where(k < 1e-5, .5-3*k*k/16, 1-a-r*r)
    u = eta / safe[:, None]
    V = a[:, None, None]*np.eye(2) + (radial-a)[:, None, None]*u[:,:,None]*u[:,None,:]
    H = np.einsum('nti,nts,nsj->ij', D, V, D, optimize=True) / len(y)
    scores = np.einsum('nti,nt->ni', D, y-eta*a[:,None])
    return H, scores


def make_correction(x, order, form, mode, lag=None):
    from .artg import design
    from experiments.trial_data import trials, lag_targets, ic_warning
    ic_warning(x, mode)
    D = design(x, order, form)
    target = lag_targets(x, order)
    y = np.stack([np.cos(target), np.sin(target)], -1)
    lengths = [len(r)-order for r in trials(x)]
    n = min(lengths)
    lag = (0 if mode == 'tic' else min(n-1, int(4*(n/100)**(2/9)))) if lag is None else lag
    if not 0 <= lag < n or (mode == 'tic' and lag != 0):
        raise ValueError('Invalid TIC/HAC lag')
    def correction(R, mask):
        # H is block diagonal by target; cross-target blocks of J do not
        # contribute to trace(H^-1 J), even with correlated innovations.
        total = 0.
        for j, active in enumerate(mask):
            H, s = target_derivatives(D[:,:,active], y[:,j], R[j,active])
            total += effective_df(H, hac(s, lag, lengths))
        return total
    return correction, lag
