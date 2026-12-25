import numpy as np
import pytest
from .artg_tic import hac, effective_df, target_derivatives


def test_hac_and_df():
    s = np.array([[1., 2.], [3., 0.], [2., 4.]])
    z = s-s.mean(0)
    G = z[1:].T @ z[:-1]/3
    np.testing.assert_allclose(hac(s, 1), z.T @ z/3 + .5*(G+G.T))
    H = np.array([[2., .3], [.3, 1.]])
    assert effective_df(H, H) == pytest.approx(2.)
    with pytest.raises(np.linalg.LinAlgError):
        effective_df(np.zeros((2,2)), H)


def test_derivatives():
    from .artg import objective
    rng = np.random.default_rng(1)
    D = rng.normal(size=(50,2,4))
    x = rng.uniform(-np.pi,np.pi,50)
    y = np.stack([np.cos(x),np.sin(x)],-1)
    b = rng.normal(size=4)
    H, s = target_derivatives(D,y,b)
    fun = objective(D,y)
    np.testing.assert_allclose(-s.mean(0),fun(b)[1],atol=1e-10)
    eps = 1e-5
    numeric = np.column_stack([(fun(b+eps*v)[1]-fun(b-eps*v)[1])/(2*eps) for v in np.eye(4)])
    np.testing.assert_allclose(H,numeric,atol=1e-8)
