import numpy as np
import pytest
pytest.importorskip('mimm')
from mimm import phase_difference_features
from mimm.torch_backend import TorchDesign
from experiments.multitrial_mimm import make_trial_design


def test_within_trial_pairs_and_sum():
    x=np.random.default_rng(1).uniform(-np.pi,np.pi,(3,12,2))
    opts=dict(device='cpu',design_mode='matrix-free',chunk_size=7)
    D=make_trial_design(x,phase_difference_features,1,**opts)
    parts=[TorchDesign(r,phase_difference_features,1,**opts) for r in x]
    assert D.B==3*45 and D.N==30
    for i,j,M in D.chunks():
        assert ((i//10)==(j//10)).all()
    b=np.random.default_rng(8).normal(size=D.k)
    loss,g=D.smooth(b)
    np.testing.assert_allclose(float(loss),np.mean([float(p.smooth(b)[0]) for p in parts]))
    np.testing.assert_allclose(g.numpy(),np.mean([p.smooth(b)[1].numpy() for p in parts],axis=0),atol=1e-12)
    np.testing.assert_allclose(D.evaluate(b),sum(p.evaluate(b) for p in parts))
    cols=np.array([0,2,4]); S=D.restrict(cols)
    b0=np.zeros(D.k); b0[cols]=b[cols]
    np.testing.assert_allclose(S.evaluate(b[cols]),D.evaluate(b0))
    with pytest.raises(ValueError,match='Ridge'): D.fit(l2=-.01)
    ridge=np.linspace(.001,.01,D.k)
    f,g=D.smooth(b,ridge)
    np.testing.assert_allclose(float(f),float(loss)+.5*np.dot(ridge*b,b))
    with pytest.warns(RuntimeWarning,match='provisional'):
        result=S.plic(b[cols],bandwidth=1,compute_politis=False)
    assert result['trial_endpoint_counts'].tolist()==[10,10,10]
    assert np.isfinite(result['plic_nw'])
