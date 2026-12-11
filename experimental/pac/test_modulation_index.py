import numpy as np
from .modulation_index import tort_mi, save_tort_mi, tort_mi_surrogates, holm_adjust


def test_mi_orientation_and_invariance(tmp_path):
    phase = -np.pi + (np.arange(18)+.5)*2*np.pi/18
    a,b = np.meshgrid(phase,phase)
    x = np.column_stack([a.ravel(),b.ravel(),1+.9*np.cos(b.ravel()),np.ones(a.size)])
    mi = tort_mi(x)
    assert mi[0,1] > .05
    np.testing.assert_allclose(mi[[0,1,1],[0,0,1]],0,atol=1e-14)
    rng=np.random.default_rng(1)
    y=x[rng.permutation(len(x))].copy(); y[:,2:]*=10
    np.testing.assert_allclose(tort_mi(y),mi,atol=1e-14)
    save_tort_mi(tmp_path,x)
    assert not (tmp_path/'figures/tort_mi.npy').exists()
    assert (tmp_path/'figures/tort_mi_adjacency.png').stat().st_size > 0
    assert (tmp_path/'figures/tort_mi.png').stat().st_size > 0


def test_missing_bins_and_zero_amplitude():
    assert np.isnan(tort_mi(np.column_stack([np.zeros(20),np.ones(20)]))).all()
    phase=-np.pi+(np.arange(18)+.5)*2*np.pi/18
    assert np.isnan(tort_mi(np.column_stack([phase,np.zeros(18)]))).all()


def test_surrogate_fft_matches_direct():
    rng = np.random.default_rng(19)
    n = 180
    x = np.column_stack([rng.permutation(np.tile(-np.pi+(np.arange(18)+.5)*2*np.pi/18,10)), rng.uniform(.1,2,n)])
    mi, raw, adjusted, adj = tort_mi_surrogates(x)
    vals = []
    for shift in range(1,n):
        y=x.copy(); y[:,1]=np.roll(x[:,1],shift)
        vals.append(tort_mi(y)[0,0])
    expected=(1+np.count_nonzero(np.array(vals)>=mi[0,0]-1e-12))/n
    np.testing.assert_allclose(raw, expected)
    np.testing.assert_allclose(raw, adjusted)


def test_surrogate_orientation_and_holm():
    rng=np.random.default_rng(21)
    n=1500
    a,b=rng.uniform(-np.pi,np.pi,(2,n))
    x=np.column_stack([a,b,1+.9*np.cos(b),np.ones(n)])
    mi,raw,adjusted,adj=tort_mi_surrogates(x)
    assert adj[0,1]==1 and raw[0,1]==1/n
    assert adj[1,0]==adj[1,1]==0
    np.testing.assert_allclose(holm_adjust([[.01,.04],[.03,np.nan]]),[[.04,.09],[.09,np.nan]])
    assert np.isnan(tort_mi_surrogates(np.column_stack([np.zeros(n),np.ones(n)]))[3]).all()
