"""Chunked NumPy kernel for additive lag-wise bilinear features."""
import numpy as np


def bilinear_design(x,d,pairs,torus,chunk_size):
    u=np.stack((np.cos(x),np.sin(x)),axis=-1) if torus else x[...,None]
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
                before=np.einsum('bia,bjc->bijac',u[t],u[t-lag])
                after=np.einsum('bia,bjc->bijac',u[swapped(t)],u[swapped(t-lag)])
                block+=(before-after)*valid[:,None,None,None,None]
            D[start:start+len(i),lag-1]=block
    return D.reshape(len(pairs),-1)
