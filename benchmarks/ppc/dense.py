"""Unrestricted conditional AR-TG fit, independent of thresholding."""
import numpy as np
from .selection import refit


def fit_dense(funs,size,nobs,ridge,tol,max_iter):
    if ridge!=0: raise ValueError("AR-TG ridge is disabled")
    from .devices import target_map
    B=[]; residual=[]
    fits=target_map(funs,lambda i: refit(funs[i],np.zeros(size),np.ones(size,dtype=bool),ridge,tol,max_iter))
    for i,(b,e,ok) in enumerate(fits):
        if not ok or not np.isfinite(b).all():
            raise RuntimeError(f'Dense AR-TG target {i+1}: refit failed, KKT={e:g}')
        B.append(b); residual.append(float(e))
        print(f'[artg_dense] target {i+1}/{len(funs)} fitted, KKT={e:g}',flush=True)
    B=np.array(B); ll=-nobs*sum(f(b)[0] for f,b in zip(funs,B)); k=B.size
    if not np.isfinite(ll): raise RuntimeError('Nonfinite dense log likelihood')
    return B,dict(loglik=float(ll),n_parameters=int(k),kkt=residual,fit='mle' if ridge==0 else 'ridge',**{('aic' if ridge==0 else 'aic_ridge_approx'):float(-2*ll+2*k)})
