"""Phase-only marginal measures and conditional regression baselines."""
import numpy as np
from .artg import design, objective
from benchmarks.surrogates import adjust, circular_shifts, rank_p, joint_offsets, max_adjust, CORRECTIONS


def _regression_pairs(x,order,method):
    n,p=x.shape
    past=np.stack([x[order-l:n-l] for l in range(1,order+1)],2)
    F=np.stack([np.cos(past),np.sin(past)],-1)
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
    return pairs,offset,components


def regression(x,order,method):
    from experiments.trial_data import trials, lag_targets, ic_warning
    blocks=trials(x,order+1)
    p=blocks.shape[-1]
    if method=='artg':
        D=design(x,order); target=lag_targets(x,order)
        y=np.stack([np.cos(target),np.sin(target)],-1)
        return [objective(D,y[:,j]) for j in range(p)],2,2,None
    if method not in ('fourier_var','phase_dynamics'): raise ValueError('unknown regression method')
    per_trial=[_regression_pairs(r,order,method) for r in blocks]
    _,offset,components=per_trial[0]
    pairs=[(np.concatenate([r[0][j][0] for r in per_trial],axis=0),
            np.concatenate([r[0][j][1] for r in per_trial],axis=0)) for j in range(p)]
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
    return adjust(p, eligible, 'holm')

def marginal(x,method,*,order=1,n_surrogates=999,bins=8,seed=0,alpha=.05,correction='bh'):
    from experiments.trial_data import series
    x=series(x,2)
    if x.ndim==3:
        return marginal_trials(x,method,order=order,n_surrogates=n_surrogates,bins=bins,seed=seed,alpha=alpha,correction=correction)
    n,p=x.shape
    if correction not in CORRECTIONS: raise ValueError('invalid correction')
    if n_surrogates<1 or bins<2 or not 0<alpha<1: raise ValueError('invalid surrogate settings')
    if method=='phase_te' and order!=1: raise ValueError('phase_te uses lag 1')
    z=np.exp(1j*x); q=np.floor(((x+np.pi)%(2*np.pi))/(2*np.pi)*bins).astype(int).clip(0,bins-1)
    W=np.zeros((p,p)); P=np.full((p,p),np.nan); eligible=np.zeros((p,p),bool)
    def score(i,j,s):
        if method=='plv': return abs(np.mean(z[:,i]*np.roll(z[:,j],s).conj()))
        if method=='pli': return abs(np.mean(np.sign(np.imag(z[:,i]*np.roll(z[:,j],s).conj()))))
        return _mi_cond(q[1:,i],np.roll(q[:,j],s)[:-1],q[:-1,i],bins)
    shifts=circular_shifts(n,n_surrogates,seed)
    m = p*(p-1) if method=='phase_te' else p*(p-1)//2
    if correction=='holm' and m and 1/(len(shifts)+1) > alpha/m:
        import warnings
        warnings.warn(f'{method}: {len(shifts)} distinct shifts cannot reach the first Holm cutoff {alpha/m:g}; no edges can be significant', RuntimeWarning)
    offsets = joint_offsets(n,n_surrogates,p,seed) if correction=='max-stat' else None
    maxima = np.full(n_surrogates,-np.inf) if offsets is not None else None
    for i in range(p):
        for j in range(p):
            if i==j or (method!='phase_te' and j>i): continue
            w=score(i,j,0); cache={0:w}
            def cached(s):
                s=int(s)
                if s not in cache: cache[s]=score(i,j,s)
                return cache[s]
            v=rank_p(w,[cached(s) for s in shifts])
            if offsets is not None:
                relative=(offsets[:,j]-offsets[:,i])%n
                # TE uses noncircular endpoints: shifting target changes the omitted transition.
                if method=='phase_te':
                    null=[_mi_cond(np.roll(q[:,i],a)[1:],np.roll(q[:,j],b)[:-1],np.roll(q[:,i],a)[:-1],bins) for a,b in zip(offsets[:,i],offsets[:,j])]
                else:
                    null=[cached(s) for s in relative]
                maxima=np.maximum(maxima,null)
            W[i,j]=w; P[i,j]=v; eligible[i,j]=True
            if method!='phase_te': W[j,i]=w; P[j,i]=v
    Q=max_adjust(W,eligible,maxima) if offsets is not None else adjust(P,eligible,correction)
    if method!='phase_te': Q=np.where(eligible,Q,Q.T)
    A=(Q<=alpha).astype(int)
    return A,W,P,Q


def marginal_trials(x,method,*,order=1,n_surrogates=999,bins=8,seed=0,alpha=.05,correction='bh'):
    """Pool statistics, but draw each circular shift within its own trial."""
    if method not in ('plv','pli','phase_te') or correction not in CORRECTIONS:
        raise ValueError('invalid method or correction')
    if n_surrogates<1 or bins<2 or not 0<alpha<1 or (method=='phase_te' and order!=1):
        raise ValueError('invalid surrogate settings')
    r,n,p=x.shape
    rng=np.random.default_rng(seed)
    shifts=rng.integers(0,n,size=(n_surrogates,r))
    offsets=rng.integers(0,n,size=(n_surrogates,r,p)) if correction=='max-stat' else None
    z=np.exp(1j*x)
    q=np.floor(((x+np.pi)%(2*np.pi))/(2*np.pi)*bins).astype(int).clip(0,bins-1)
    W=np.zeros((p,p)); P=np.full((p,p),np.nan); eligible=np.zeros((p,p),bool)
    maxima=np.full(n_surrogates,-np.inf) if offsets is not None else None
    zero=np.zeros(r,dtype=int)
    def score(i,j,target_shift,source_shift):
        if method=='phase_te':
            a=np.stack([np.roll(v[:,i],int(s)) for v,s in zip(q,target_shift)])
            b=np.stack([np.roll(v[:,j],int(s)) for v,s in zip(q,source_shift)])
            return _mi_cond(a[:,1:].ravel(),b[:,:-1].ravel(),a[:,:-1].ravel(),bins)
        # Roll only the relative source; absolute circular shifts leave
        # contemporaneous within-trial sums unchanged.
        v=np.stack([z[k,:,i]*np.roll(z[k,:,j],int(s)).conj()
                    for k,s in enumerate(source_shift-target_shift)])
        return float(abs(np.mean(v if method=='plv' else np.sign(v.imag))))
    m=p*(p-1) if method=='phase_te' else p*(p-1)//2
    if correction=='holm' and m and 1/(n_surrogates+1)>alpha/m:
        import warnings
        warnings.warn(f'{method}: surrogate count cannot reach the first Holm cutoff; no edges can be significant', RuntimeWarning)
    for i in range(p):
        for j in range(p):
            if i==j or (method!='phase_te' and j>i): continue
            w=score(i,j,zero,zero)
            null=[score(i,j,zero,s) for s in shifts]
            W[i,j]=w; P[i,j]=rank_p(w,null); eligible[i,j]=True
            if offsets is not None:
                maxima=np.maximum(maxima,[score(i,j,s[:,i],s[:,j]) for s in offsets])
            if method!='phase_te': W[j,i]=w; P[j,i]=P[i,j]
    Q=max_adjust(W,eligible,maxima) if offsets is not None else adjust(P,eligible,correction)
    if method!='phase_te': Q=np.where(eligible,Q,Q.T)
    return (Q<=alpha).astype(int),W,P,Q
