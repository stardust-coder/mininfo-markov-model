"""Reference and local implementations of the SAME swap statistic."""
import numpy as np
from .features import var_features, torus_features, _feature_spec


def pair_indices(n, order, max_pairs=None, seed=0, endpoint='interior'):
    if endpoint not in ('interior','official'):
        raise ValueError('Unknown endpoint convention')
    m = n-2*order-(endpoint=='official')
    if m<2: raise ValueError('Need two eligible observations')
    if max_pairs is not None and (not isinstance(max_pairs,(int,np.integer)) or max_pairs<1):
        raise ValueError('Invalid max_pairs')
    if max_pairs is None or max_pairs>=m*(m-1)//2:
        return np.column_stack(np.triu_indices(m,1))+order
    rng=np.random.default_rng(seed)
    a=rng.integers(m,size=max_pairs); b=rng.integers(m-1,size=max_pairs)
    b+=b>=a
    return np.sort(np.column_stack((a,b)),axis=1)+order


def statistic(x,h,d,times):
    return np.sum([np.asarray(h(x[t-d:t+1][::-1]),float).reshape(-1) for t in times],axis=0)


def build_design(x,h,order,*,max_pairs=None,seed=0,backend='auto',pairs=None,endpoint='interior',chunk_size=256):
    x=np.asarray(x,float)
    if x.ndim==1: x=x[:,None]
    if x.ndim==3:
        if not len(x): raise ValueError('No trials')
        if len(x)==1:
            return build_design(x[0],h,order,max_pairs=max_pairs,seed=seed,backend=backend,pairs=pairs,endpoint=endpoint,chunk_size=chunk_size)
        if pairs is not None: raise ValueError('Explicit pairs must be specified separately per trial')
        # max_pairs, if requested, is a per-trial limit.
        return np.concatenate([build_design(r,h,order,max_pairs=max_pairs,seed=seed+i,backend=backend,endpoint=endpoint,chunk_size=chunk_size) for i,r in enumerate(x)],axis=0)
    if x.ndim!=2 or not x.shape[1] or not np.isfinite(x).all(): raise ValueError('Invalid data')
    if not isinstance(order,(int,np.integer)) or order<1: raise ValueError('Invalid order')
    if endpoint not in ('interior','official'): raise ValueError('Invalid endpoint')
    if not isinstance(chunk_size,(int,np.integer)) or chunk_size<1: raise ValueError('Invalid chunk size')
    d=order; n=len(x)
    pairs=pair_indices(n,d,max_pairs,seed,endpoint) if pairs is None else np.asarray(pairs)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or not len(pairs) or not np.issubdtype(pairs.dtype,np.integer) or np.any(pairs<d) or np.any(pairs>=n-d-(endpoint=='official')) or np.any(pairs[:,0]==pairs[:,1]): raise ValueError('Invalid pairs')
    base,m,n_multiplier,_=_feature_spec(h)
    if backend=='auto': backend='vectorized' if base in (var_features,torus_features) else 'local'
    if backend=='vectorized':
        if base not in (var_features,torus_features): raise ValueError('No specialized implementation for h')
        from .accelerated import bilinear_design
        D=bilinear_design(x,d,pairs,base is torus_features,chunk_size,m,n_multiplier)
    elif backend in ('reference','local'):
        cache=np.stack([np.asarray(h(x[t-d:t+1][::-1]),float).reshape(-1) for t in range(d,n)])
        D=np.empty((len(pairs),cache.shape[1])); z=x.copy()
        for b,(i,j) in enumerate(pairs):
            times=np.arange(d,n) if backend=='reference' else np.union1d(np.arange(i,i+d+1),np.arange(j,j+d+1))
            z[[i,j]]=z[[j,i]]
            D[b]=cache[times-d].sum(axis=0)-statistic(z,h,d,times)
            z[[i,j]]=z[[j,i]]
    else: raise ValueError('Unknown backend')
    if not np.isfinite(D).all(): raise ValueError('Nonfinite features')
    return D
