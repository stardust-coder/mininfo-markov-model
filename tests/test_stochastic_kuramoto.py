import numpy as np
import pytest
from experiments.kuramoto_sparse import simulate


def increments(x):
    return (np.diff(x, axis=0) + np.pi) % (2*np.pi) - np.pi


@pytest.mark.parametrize('nodes', [5, 19])
def test_standard_shape_and_reproducibility(nodes):
    args = dict(N=nodes, seed=42, directed=True)
    x, K, omega, R = simulate(**args)
    assert x.shape == (25000, nodes)
    assert x[::10].shape == (2500, nodes)
    assert np.all((x >= 0) & (x < 2*np.pi))
    assert np.all(np.diag(K) == 0)
    assert np.allclose(K[K != 0], 5.0)
    np.testing.assert_allclose(R, abs(np.exp(1j*x).mean(axis=1)))
    for actual, expected in zip(simulate(**args), (x, K, omega, R)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('dt', [.01, .04])
def test_gaussian_diffusion_scaling(dt):
    x, K, omega, _ = simulate(5, T=400, dt=dt, edge_probability=0,
                               noise_sigma=.5, omega_mean=0, omega_sd=0)
    z = increments(x) / np.sqrt(dt)
    assert abs(z.mean()) < .01
    assert abs(z.var() - .25) < .01
    assert not K.any()
    assert not omega.any()


def test_deterministic_euler_step_and_orientation():
    dt = .01
    x, K, omega, _ = simulate(5, T=.1, dt=dt, directed=True,
                               edge_probability=.6, noise_sigma=0)
    assert not np.array_equal(K, K.T)
    drift = omega + np.sum(K[None,:,:] * np.sin(x[:-1,None,:] - x[:-1,:,None]), axis=2)
    np.testing.assert_allclose(increments(x), dt*drift, atol=1e-14)


@pytest.mark.parametrize('kwargs', [{'noise_sigma': -1}, {'omega_sd': -1}, {'dt': 0}, {'T': .035}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        simulate(5, **kwargs)


def test_burn_in_is_additional_and_preserves_graph():
    x, K, omega, R = simulate(5, T=.2, burn_in=10)
    full, K0, omega0, R0 = simulate(5, T=.3, burn_in=0)
    np.testing.assert_array_equal(x, full[10:])
    np.testing.assert_array_equal(R, R0[10:])
    np.testing.assert_array_equal(K, K0)
    np.testing.assert_array_equal(omega, omega0)
    with pytest.raises(ValueError):
        simulate(5, burn_in=-1)


def test_default_diffusion_amplitude():
    x, _, _, _ = simulate(5, T=400, dt=.01, edge_probability=0, omega_mean=0, omega_sd=0)
    z = increments(x) / np.sqrt(.01)
    assert abs(z.mean()) < .04
    assert abs(z.var() - 4.0) < .08


@pytest.mark.parametrize("nodes", [5, 19])
@pytest.mark.parametrize("rho", [None, .5])
def test_equicorrelated_increments(nodes, rho):
    dt = .01
    x, _, _, _ = simulate(nodes, T=400, dt=dt, edge_probability=0,
                          omega_mean=0, omega_sd=0, burn_in=0,
                          **({} if rho is None else {"noise_correlation": rho}))
    z = increments(x) / np.sqrt(dt)
    r = 0. if rho is None else rho
    expected = 4 * ((1-r) * np.eye(nodes) + r * np.ones((nodes, nodes)))
    np.testing.assert_allclose(np.cov(z, rowvar=False), expected, atol=.13, rtol=0)
    lag_cov = (z[1:] - z[1:].mean(0)).T @ (z[:-1] - z[:-1].mean(0)) / (len(z)-1)
    assert np.max(np.abs(lag_cov)) < .13
    coarse = increments(x[::10]) / np.sqrt(10*dt)
    # Wrapped coarse increments have a small aliasing error; allow sampling noise.
    np.testing.assert_allclose(np.cov(coarse, rowvar=False), expected, atol=.35, rtol=0)
