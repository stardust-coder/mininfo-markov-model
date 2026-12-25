"""Diagonal quadratic penalties on the mean exchange-loss scale."""
import numpy as np

PATH_SELF = 5e-3
PATH_OTHER = 5e-7
REFIT = 5e-5


def ridge_vector(value, k):
    a = np.asarray(value, dtype=float)
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Ridge must be finite and nonnegative")
    if a.ndim == 0:
        a = np.full(k, float(a))
    if a.shape != (k,) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('Ridge must be a finite nonnegative scalar or one coefficient per parameter')
    return a


def edge_ridge(dim, order, components, self_ridge=PATH_SELF, other_ridge=PATH_OTHER):
    """Feature order: lag, target, source, component(s)."""
    a = np.full((order, dim, dim, components), other_ridge, dtype=float)
    i = np.arange(dim)
    a[:, i, i, :] = self_ridge
    return ridge_vector(a.ravel(), a.size)


def ridge_defaults(n_series, self_ridge=None, other_ridge=None, refit_ridge=None):
    """Resolve omitted coefficients; explicit overrides remain authoritative."""
    defaults = (PATH_SELF, PATH_OTHER, REFIT) if n_series == 1 else (0., 0., 0.)
    return tuple(default if value is None else value for value, default in
                 zip((self_ridge, other_ridge, refit_ridge), defaults))


def design_refit_ridge(D, value=None):
    return ridge_vector(ridge_defaults(len(getattr(D, 'parts', (D,))), refit_ridge=value)[2], D.k)


def design_path_ridge(D):
    """Defaults for built-in edge designs (or explicitly declared edge layouts)."""
    from .features import _feature_spec, phase_amplitude_features
    if len(getattr(D, 'parts', (D,))) > 1:
        return np.zeros(D.k)
    first = D.parts[0] if hasattr(D, 'parts') else D
    if hasattr(first, 'parent'):
        raise ValueError('Pass explicit ridge coefficients for a restricted design')
    base, *_ = _feature_spec(first.h)
    dim = first.x.shape[1]
    if base is phase_amplitude_features:
        dim //= 2
    block = first.d * dim * dim
    if first.k % block:
        raise ValueError('Feature layout is not lag/target/source/component; pass explicit ridge coefficients')
    return edge_ridge(dim, first.d, first.k // block)
