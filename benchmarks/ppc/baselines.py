"""Phase-only marginal measures and conditional regression baselines."""
import numpy as np
from .artg import design, objective


def regression(x,order,method):
    n,p=x.shape
    if method=='artg':
        D=design(x,order); y=np.stack([np.cos(x[order:]),np.sin(x[order:])],-1)
        return [objective(D,y[:,j]) for j in range(p)],2,2,None
    past=np.stack([x[order-l:n-l] for l in range(1,order+1)],2)
    F=np.stack([np.cos(past),np.sin(past)],-1)
    funs=[]
    if method=='fourier_var':
        offset,components=2,4
        # two output coordinates per source/lag, coefficient order output then input
        R=np.zeros((n-order,2,p,order,2,2))
        for c in range(2): R[:,c,:,:,c,:]=F
        D=np.concatenate([np.broadcast_to(np.eye(2),(n-order,2,2)),R.reshape(n-order,2,-1)],2)
        y=np.stack([np.cos(x[order:]),np.sin(x[order:])],-1)
        pairs=[(D,y[:,j]) for j in range(p)]
    else:
        if order!=1: raise ValueError('phase_dynamics supports order 1 only')
        offset,components=1,2; pairs=[]
        for j in range(p):
            diff=x[:-1]-x[:-1,j,None]
            F=np.stack([np.cos(diff),np.sin(diff)],-1); F[:,j]=0
            D=np.column_stack([np.ones(n-1),F.reshape(n-1,-1)])[:,None,:]
            y=np.angle(np.exp(1j*(x[1:,j]-x[:-1,j])))[:,None]
            pairs.append((D,y))
    def make(D,y):
        def fun(b):
            e=D@b-y
            return float(np.sum(e*e)/(2*len(y))),np.einsum('nti,nt->i',D,e)/len(y)
        return fun
    funs=[make(D,y) for D,y in pairs]
    def likelihood(B,mask):
        ll=0.
        for (D,y),b in zip(pairs,B):
            e=D@b-y; m=e.size; var=np.sum(e*e)/m
            if var<=np.finfo(float).tiny: return -np.inf, int(mask.sum()+p)
            ll-=m/2*(np.log(2*np.pi*var)+1)
        return ll,int(mask.sum()+p)
    return funs,offset,components,likelihood


def _mi_cond(a,b,c,bins):
    h=np.bincount((a*bins+b)*bins+c,minlength=bins**3).reshape(bins,bins,bins).astype(float)
    h/=h.sum(); ac=h.sum(1); bc=h.sum(0); cc=h.sum((0,1)); i,j,k=np.nonzero(h)
    v=h[i,j,k]
    return max(0.,float(np.sum(v*np.log(v*cc[k]/(ac[i,k]*bc[j,k])))))


def holm(p,eligible):
    out=np.full_like(p,np.nan); ids=np.flatnonzero(eligible.ravel()); v=p.ravel(); ids=ids[np.argsort(v[ids])]
    out.ravel()[ids]=np.minimum(1,np.maximum.accumulate((len(ids)-np.arange(len(ids)))*v[ids])) if len(ids) else []
    return out


def marginal(x,method,*,order=1,n_surrogates=999,bins=8,seed=0,alpha=.05):
    n,p=x.shape; rng=np.random.default_rng(seed)
    if n_surrogates<1 or bins<2 or not 0<alpha<1: raise ValueError('invalid surrogate settings')
    if method=='phase_te' and order!=1: raise ValueError('phase_te uses lag 1')
    z=np.exp(1j*x); q=np.floor(((x+np.pi)%(2*np.pi))/(2*np.pi)*bins).astype(int).clip(0,bins-1)
    W=np.zeros((p,p)); P=np.full((p,p),np.nan); eligible=np.zeros((p,p),bool)
    def score(i,j,s):
        if method=='plv': return abs(np.mean(z[:,i]*np.roll(z[:,j],s).conj()))
        if method=='pli': return abs(np.mean(np.sign(np.imag(z[:,i]*np.roll(z[:,j],s).conj()))))
        return _mi_cond(q[1:,i],np.roll(q[:,j],s)[:-1],q[:-1,i],bins)
    shifts=np.arange(1,n) if n_surrogates>=n-1 else rng.choice(np.arange(1,n),n_surrogates,replace=False)
    for i in range(p):
        for j in range(p):
            if i==j or (method!='phase_te' and j>i): continue
            w=score(i,j,0); v=(1+sum(score(i,j,int(s))>=w-1e-12 for s in shifts))/(len(shifts)+1)
            W[i,j]=w; P[i,j]=v; eligible[i,j]=True
            if method!='phase_te': W[j,i]=w; P[j,i]=v
    Q=holm(P,eligible)
    if method!='phase_te': Q=np.where(eligible,Q,Q.T)
    A=(Q<=alpha).astype(int)
    return A,W,P,Q
