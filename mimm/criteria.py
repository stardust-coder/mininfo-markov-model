"""Appendix PLIC: complete pair designs, float64, mean-loss convention."""
import numpy as np
from scipy.special import expit
from scipy.linalg import solve
from .hac import politis_hac


def plic(D, theta, pairs, n_endpoints, *, ridge=0., bandwidth=None, chunk_size=65536, compute_politis=True):
    D=np.asarray(D); theta=np.asarray(theta,float); pairs=np.asarray(pairs)
    B,k=D.shape; N=n_endpoints
    if N<2 or B!=N*(N-1)//2 or theta.shape!=(k,) or pairs.shape!=(B,2):
        raise ValueError('Complete pair design and matching theta required')
    if not np.issubdtype(pairs.dtype,np.integer) or np.any(pairs<0) or np.any(pairs>=N) or np.any(pairs[:,0]>=pairs[:,1]):
        raise ValueError('Pairs must be ordered local endpoint indices')
    i,j=pairs.T
    rank=i*(2*N-i-1)//2+j-i-1
    if not np.all(np.bincount(rank,minlength=B)==1): raise ValueError('Missing or duplicate pair')
    if not np.isfinite(ridge) or ridge<0 or chunk_size<1: raise ValueError('Invalid ridge/chunk size')
    J=np.zeros((k,k)); phi=np.zeros((N,k)); ll=0.
    for a in range(0,B,chunk_size):
        b=min(a+chunk_size,B); X=np.asarray(D[a:b],float); z=X@theta
        if not np.isfinite(z).all() or not np.isfinite(X).all(): raise ValueError('Nonfinite input')
        v=expit(-z); ll-=np.logaddexp(0,-z).sum()
        J+=X.T@((v*expit(z))[:,None]*X)
        scores=v[:,None]*X
        np.add.at(phi,i[a:b],scores); np.add.at(phi,j[a:b],scores)
    J/=B; phi/=N-1
    return _finish_plic(ll,J,phi,B,N,ridge,bandwidth,compute_politis=compute_politis)


def _finish_plic(ll,J,phi,B,N,ridge,bandwidth,*,compute_politis=True):
    k=J.shape[0]
    if not np.isfinite(ridge) or ridge<0: raise ValueError("Invalid ridge")
    q=max(1,min(int(np.floor(4*(N/100)**(2/9))),N-1)) if bandwidth is None else bandwidth
    if not isinstance(q,(int,np.integer)) or not 0<=q<N: raise ValueError('Invalid bandwidth')
    I=4*phi.T@phi/N
    psi=phi-phi.mean(0); NW=psi.T@psi/N
    for h in range(1,q+1):
        G=psi[h:].T@psi[:-h]/N; NW+=(1-h/(q+1))*(G+G.T)
    NW*=4
    A=J+ridge*np.eye(k)
    if k:
        if np.linalg.eigvalsh(A)[0]<=0: raise np.linalg.LinAlgError('Nonpositive sensitivity matrix')
        bi=B/N*np.trace(solve(A,I,assume_a='pos')); bn=B/N*np.trace(solve(A,NW,assume_a='pos'))
    else: bi=bn=0.
    result=dict(loglik=float(ll),bias_iid=float(bi),bias_nw=float(bn),plic_iid=float(-2*ll+2*bi),plic_nw=float(-2*ll+2*bn),J=J,I=I,I_NW=NW,phi=phi,bandwidth=q,condition_number=float(np.linalg.cond(A)) if k else 1.)

    if compute_politis:
        ft=politis_hac(phi)
        bp=float(B/N*np.trace(solve(A,ft['I_POLITIS'],assume_a='pos'))) if k else 0.
        result.update(ft,bias_politis=bp,plic_politis=float(-2*ll+2*bp))
    return result
