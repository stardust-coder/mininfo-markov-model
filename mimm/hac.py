"""Politis (2011) elementwise adaptive trapezoidal flat-top HAC, PSD version.

DOI: 10.1017/S0266466610000484. S is the kernel scale, not NW lag q.
Use the literal first quiet run rule in the paper (including lag zero).
"""
import numpy as np


def politis_hac(phi):
    """Return 4 times PSD long-run covariance and bandwidth diagnostics.

    Center the endpoint scores, use denominator N, c=.5, epsilon=.01
    (effective flat top .505), C0=2, K=ceil(max(5,sqrt(log10 N))).
    For short series reduce the required run to N; if no run is found use
    N-1 as its start and cap S at N. Zero variance coordinates get S=1.
    Both directional correlations are checked separately, then symmetrized.
    O(p^2) working storage; no lag-by-p-by-p tensor is allocated.
    """
    x=np.asarray(phi,dtype=float)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError('Require finite endpoint score matrix with N>=2')
    n,p=x.shape
    constant=np.ptp(x,axis=0)==0
    x=x-x.mean(axis=0); x[:,constant]=0.; g0=x.T@x/n
    scale=np.sqrt(np.maximum(np.diag(g0),0)); denom=scale[:,None]*scale[None,:]
    valid=denom>0
    threshold=2*np.sqrt(np.log10(n)/n)
    run_length=min(n,1+int(np.ceil(max(5,np.sqrt(np.log10(n))))))
    starts=np.full((p,p),-1,dtype=int); starts[~valid]=0
    run=np.zeros((p,p),dtype=int)
    for h in range(n):
        if np.all(starts>=0): break
        g=g0 if h==0 else x[h:].T@x[:-h]/n
        quiet=np.abs(g)<threshold*denom
        run=np.where(quiet,run+1,0)
        found=(starts<0)&(run>=run_length)
        starts[found]=h-run_length+1
    fallback=starts<0
    starts[fallback]=n-1
    symmetric=np.maximum(starts,starts.T)
    S=np.minimum(n,np.maximum(1,np.ceil(symmetric/.505).astype(int)))
    I=g0.copy()
    for h in range(1,int(S.max()) if p else 1):
        g=x[h:].T@x[:-h]/n
        I+=np.clip(2*(1-h/S),0,1)*(g+g.T)
    I=2*(I+I.T) # factor four and symmetrization
    eig,V=np.linalg.eigh(I)
    clipped=bool(p and eig[0]<0)
    Iplus=(V*np.maximum(eig,0))@V.T if clipped else I
    return dict(I_POLITIS=(Iplus+Iplus.T)/2,politis_bandwidth=S,
                politis_min_eigenvalue=float(eig[0]) if p else 0.,
                politis_psd_clipped=clipped,politis_fallback_count=int(fallback.sum()))
