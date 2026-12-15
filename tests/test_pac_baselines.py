import numpy as np
import pytest
from benchmarks.pac.baselines import cardinal_basis, marginal
from experimental.pac.modulation_index import tort_mi


def test_periodic_cardinal():
    x=np.linspace(-np.pi,np.pi,101)
    np.testing.assert_allclose(cardinal_basis(x),cardinal_basis(x+2*np.pi),atol=1e-13)
    np.testing.assert_allclose(cardinal_basis(x).sum(1),1)


@pytest.mark.parametrize('method',['tort_mi','glm_cfc'])
def test_coupling_and_scale(method):
    rng=np.random.default_rng(12)
    phase=rng.uniform(-np.pi,np.pi,(600,2))
    amp=np.column_stack((np.exp(.7*np.cos(2*phase[:,1])),np.ones(600)))
    x=np.column_stack((phase,amp))
    A,W,P,Q=marginal(x,method,n_surrogates=99,seed=8)
    assert A[0,1]==1 and W[0,1]>W[0,0]
    assert A[1,1]==0 and A[1,0]==0
    x[:,2:]*=1e-6
    np.testing.assert_allclose(marginal(x,method,n_surrogates=99,seed=8)[1],W,atol=1e-7)


def test_sampled_mi_matches_direct():
    rng=np.random.default_rng(1)
    x=np.column_stack((rng.uniform(-np.pi,np.pi,400),rng.uniform(.1,2,400)))
    _,W,P,_=marginal(x,'tort_mi',n_surrogates=17,seed=4)
    shifts=np.random.default_rng(4).choice(np.arange(1,len(x)),17,replace=False)
    vals=[tort_mi(np.column_stack((x[:,0],np.roll(x[:,1],s))))[0,0] for s in shifts]
    assert P[0,0]==(1+np.count_nonzero(np.array(vals)>=W[0,0]-1e-12))/18


def test_gamma_rejects_zero():
    with pytest.raises(ValueError,match='strictly positive'):
        marginal(np.zeros((30,2)),'glm_cfc')
