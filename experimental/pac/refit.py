"""Damped Newton for the small smooth PAC submodels (original coordinates)."""
import numpy as np
import torch
from scipy.optimize import OptimizeResult
from mimm.ridge import ridge_vector


@torch.no_grad()
def fit_refit(D, *, l2, x0, max_iter=2000, tol=1e-7,
              record_history=False, progress=None):
    l2 = D.tensor(ridge_vector(l2,D.k))
    x = D.tensor(np.asarray(x0, dtype=float)).clone()
    if x.shape != (D.k,) or not torch.isfinite(x).all() or tol <= 0 or max_iter < 1:
        raise ValueError('Invalid Newton refit settings')
    f, g = D.smooth(x, l2)
    residual = lambda v: float(v.abs().max()) if v.numel() else 0.
    initial = residual(g)
    history, kh = [float(f)], [initial]
    nit = 0
    message = 'Newton iteration budget reached'
    while nit < max_iter and residual(g) > tol:
        H = x.new_zeros((D.k, D.k))
        for _, _, M in D.chunks():
            z = M @ x
            H += M.T @ ((torch.sigmoid(z)*torch.sigmoid(-z))[:, None]*M)
        H /= D.B
        H = (H + H.T)*.5
        H.diagonal().add_(l2)
        # Equilibrate the linear system only; do not change the objective.
        scale = torch.rsqrt(H.diagonal().clamp_min(1e-15))
        Q = H*scale[:, None]*scale[None, :]
        accepted = False
        for damping in (0., 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
            L, info = torch.linalg.cholesky_ex(Q + damping*torch.eye(D.k, device=x.device, dtype=x.dtype))
            if int(info):
                continue
            direction = -scale*torch.cholesky_solve((scale*g)[:, None], L).flatten()
            slope = float(g.dot(direction))
            if not np.isfinite(slope) or slope >= 0:
                continue
            for j in range(32):
                step = 2.**(-j)
                trial = x + step*direction
                tf, tg = D.smooth(trial, l2)
                noise = 8*np.finfo(float).eps*max(1., abs(float(f)))
                if torch.isfinite(tg).all() and np.isfinite(float(tf)) and (
                    float(tf) <= float(f) + 1e-4*step*slope or
                    (abs(float(tf)-float(f)) <= noise and residual(tg) < residual(g))):
                    x, f, g = trial, tf, tg
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            message = 'Newton line search failed'
            break
        nit += 1
        if record_history:
            history.append(float(f)); kh.append(residual(g))
    r = residual(g)
    if r <= tol:
        message = 'Original-coordinate KKT tolerance reached'
    return OptimizeResult(x=x.cpu().numpy(), fun=float(f), jac=g.cpu().numpy(), nit=nit,
        success=bool(r <= tol and np.isfinite(float(f))), kkt_residual=r, message=message,
        refit_solver='damped-newton', initial_kkt=initial,
        objective_history=np.asarray(history), kkt_history=np.asarray(kh))
