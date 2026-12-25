"""Conditional von Mises autoregression; target/source/lag blocks."""
import numpy as np
from scipy.special import i0e, i1e


def design(x, order, form="difference"):
    from experiments.trial_data import series
    x=series(x,order+1)
    if x.ndim==3:
        return np.concatenate([design(r,order,form) for r in x],axis=0)
    n,p=x.shape
    past=np.stack([x[order-l:n-l] for l in range(1,order+1)],axis=2)
    # (time, source, lag, natural coordinate, coefficient)
    c,s=np.cos(past),np.sin(past)
    if form == 'difference':
        R=np.stack([np.stack([c,-s],-1),np.stack([s,c],-1)],-2)
        R=R.transpose(0,3,1,2,4).reshape(n-order,2,2*p*order)
    elif form == 'full':
        F=np.stack([c,s],-1)
        R=np.zeros((n-order,2,p,order,2,2))
        for k in range(2): R[:,k,:,:,k,:]=F
        R=R.reshape(n-order,2,4*p*order)
    else: raise ValueError('unknown AR-TG form')
    return np.concatenate([np.broadcast_to(np.eye(2),(n-order,2,2)),R],axis=2)


def objective(D, y):
    """Mean negative conditional log likelihood for a single target."""
    def fun(b):
        eta=D@b
        k=np.linalg.norm(eta,axis=1)
        # Stable even when concentration is large.
        logz=np.log(2*np.pi)+np.log(i0e(k))
        loss=np.mean(logz+k-np.sum(eta*y,axis=1))
        ratio=np.divide(i1e(k),i0e(k)*k,out=np.full_like(k,.5),where=k>1e-10)
        grad=np.einsum('nti,nt->i',D,eta*ratio[:,None]-y)/len(y)
        return float(loss),grad
    fun.is_artg=True
    return fun
