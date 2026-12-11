import numpy as np
import pytest
from .artg_te import histories, design, estimate, run


def test_design_and_zero_edge():
    rng=np.random.default_rng(10); x=rng.uniform(-np.pi,np.pi,(150,3)); z,y=histories(x,2)
    B=rng.normal(size=(3,2,13)); B[:,:,1:5]=0
    np.testing.assert_allclose(design(z)@B[0].ravel(), B[0,:,0]+z@B[0,:,1:].T)
    W,_,_=estimate(z,z,y,B,2,draws=16)
    np.testing.assert_allclose(W[:,0],0,atol=1e-12)


@pytest.mark.parametrize("form",["difference","full"])
def test_directed_te(form):
    rng=np.random.default_rng(12); x=rng.uniform(-np.pi,np.pi,(1200,2))
    for t in range(1,len(x)): x[t,1]=rng.vonmises(x[t-1,0],3)
    W,summary,_=run(x[:800],1,test=x[800:],draws=64,form=form)
    assert W[1,0]>.3 and W[1,0]>W[0,1]+.3
    assert summary['n_test_predictions']==399


@pytest.mark.parametrize("form",["difference","full"])
def test_sparse_prediction_packing_and_holdout(form):
    from .artg_te import fit_sparse
    from .artg import design as edge_design
    rng=np.random.default_rng(42)
    x=rng.uniform(-np.pi,np.pi,(500,3))
    for t in range(2,len(x)):
        x[t,1]=rng.vonmises(x[t-2,0],4)
    opts=dict(n_alphas=7,alpha_min_ratio=.01,relative_tol=0.)
    W,summary,extra=run(x[:350],2,test=x[350:],sparse=True,sparse_options=opts,draws=16,form=form)
    B=extra['natural_coefficients']; A=extra['prediction_adjacency']
    assert summary['prediction_fit']=='sparse' and summary['n_train']==350
    assert A[1,0] and W[1,0]>.1
    assert np.all(W[~A.astype(bool)]==0)
    z,y=histories(x[350:],2)
    packed=np.concatenate([B[:,:,0],B[:,:,1:].reshape(3,2,3,2,2).transpose(0,2,3,1,4).reshape(3,-1)],axis=1)
    for i in range(3):
        np.testing.assert_allclose(edge_design(x[350:],2,'full')@packed[i],B[i,:,0]+z@B[i,:,1:].T,atol=1e-12)
    # Changing evaluation data cannot change training support or coefficients.
    _,_,extra2=run(x[:350],2,test=x[350:][::-1],sparse=True,sparse_options=opts,draws=16,form=form)
    np.testing.assert_array_equal(A,extra2['prediction_adjacency'])
    np.testing.assert_allclose(B,extra2['natural_coefficients'])


@pytest.mark.parametrize("form",["difference","full"])
def test_natural_coefficient_conversion(form):
    from .artg_te import natural_coefficients, coefficient_count
    from .artg import design as edge_design
    rng=np.random.default_rng(99); p,d=3,2
    x=rng.uniform(-np.pi,np.pi,(40,p)); z,_=histories(x,d)
    packed=rng.normal(size=(p,2+p*d*coefficient_count(form)))
    B=natural_coefficients(packed,p,d,form)
    for i in range(p):
        np.testing.assert_allclose(edge_design(x,d,form)@packed[i],B[i,:,0]+z@B[i,:,1:].T,atol=1e-12)
