import numpy as np
from .artg import design,objective
from .artg_fast import objectives
from .dense import fit_dense
from .selection import select


def test_full_design_and_dense():
    rng=np.random.default_rng(15); x=rng.uniform(-np.pi,np.pi,(400,2))
    for t in range(1,len(x)): x[t,1]=rng.vonmises(x[t-1,0],3)
    D=design(x,2,'full'); b=rng.normal(size=18)
    past=np.stack([x[2-l:len(x)-l] for l in (1,2)],axis=2)
    F=np.stack([np.cos(past),np.sin(past)],axis=-1)
    np.testing.assert_allclose(D@b,b[:2]+np.einsum('tslk,slck->tc',F,b[2:].reshape(2,2,2,2)))
    for form,c in [('difference',2),('full',4)]:
        fs=objectives(x,1,'cpu',form); B,s=fit_dense(fs,2+2*c,len(x)-1,0,1e-7,100)
        assert s['n_parameters']==2*(2+2*c)
        assert s['aic']==-2*s['loglik']+2*s['n_parameters']
        W=np.linalg.norm(B[:,2:].reshape(2,2,c),axis=-1)
        assert W[1,0]>W[0,1]+1
        gs=[np.arange(2+j*c,2+(j+1)*c) for j in range(2)]
        _,_,rows,_,R,mask,best=select(fs,2,1,c,2,[gs]*2,len(x)-1,n_alphas=4,alpha_min_ratio=.01,relative_tol=0)
        assert mask[best,1,2:2+c].all()
        assert rows[best]['n_parameters']==mask[best].sum()
