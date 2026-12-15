import numpy as np
import pytest
import sys


def test_dense_cli(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from experiments.sparse_plic import main
    from mimm import MIMM, var_features
    x=np.random.default_rng(1).normal(size=(40,2))
    path=tmp_path/'data.npy'; np.save(path,x)
    out=tmp_path/'fit'
    monkeypatch.setattr(sys,'argv',['fit','--estimator','dense','--data',str(path),
                                  '--output',str(out),'--tol','1e-6'])
    main()
    ref=MIMM(var_features).fit(x,l2=1e-5,tol=1e-6)
    with np.load(out/'best_model.npz') as z:
        assert 'adjacency' not in z.files
        np.testing.assert_allclose(z['theta'].ravel(),ref.theta_,atol=1e-5)
