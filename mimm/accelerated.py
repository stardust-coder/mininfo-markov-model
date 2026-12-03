"""Chunked NumPy kernel for additive lag-wise bilinear features."""
import numpy as np


def bilinear_design(x,d,pairs,torus,chunk_size,target_multiplier=1,source_multiplier=1):
    a=target_multiplier*x if torus else x
    u=np.stack((np.cos(a),np.sin(a)),axis=-1) if torus else x[...,None]
    b=source_multiplier*x if torus else x
    v=np.stack((np.cos(b),np.sin(b)),axis=-1) if torus and target_multiplier!=source_multiplier else u
    n,p,c=u.shape
    D=np.empty((len(pairs),d,p,p,c,c))
    for start in range(0,len(pairs),chunk_size):
        i,j=pairs[start:start+chunk_size].T
        def swapped(t):
            return np.where(t==i,j,np.where(t==j,i,t))
        for lag in range(1,d+1):
            ts=np.stack((i,j,i+lag,j+lag),axis=1)
            block=np.zeros((len(i),p,p,c,c))
            for k,t in enumerate(ts.T):
                valid=~np.any(ts[:,:k]==t[:,None],axis=1)
                before=np.einsum('bia,bjc->bijac',u[t],v[t-lag])
                after=np.einsum('bia,bjc->bijac',u[swapped(t)],v[swapped(t-lag)])
                block+=(before-after)*valid[:,None,None,None,None]
            D[start:start+len(i),lag-1]=block
    return D.reshape(len(pairs),-1)
