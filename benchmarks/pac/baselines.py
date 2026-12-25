"""Contemporaneous marginal PAC statistics (amplitude target, phase source)."""
import numpy as np
from scipy.optimize import minimize
from benchmarks.surrogates import adjust, circular_shifts, rank_p, joint_offsets, max_adjust, CORRECTIONS


def cardinal_basis(phase, knots=10):
    """Periodic cardinal cubic spline (Catmull–Rom, tension 0.5)."""
    u = (np.asarray(phase) % (2*np.pi))*knots/(2*np.pi)
    k = np.floor(u).astype(int)
    t = u-k
    w = np.stack((-0.5*t+t*t-0.5*t**3, 1-2.5*t*t+1.5*t**3,
                  0.5*t+2*t*t-1.5*t**3, -0.5*t*t+0.5*t**3), axis=1)
    X = np.zeros((len(u), knots))
    X[np.arange(len(u))[:, None], (k[:, None]+np.arange(-1,3)) % knots] = w
    return X


def gamma_score(X, y, grid):
    """Gamma log-link MLE, profiled up to the positive shape factor."""
    if np.any(y <= 0) or np.linalg.matrix_rank(X) < X.shape[1]:
        return np.nan
    y = y / y.max()
    y = y / y.mean()
    log_y = np.log(y)
    def objective(b):
        eta = X @ b
        with np.errstate(over='ignore'):
            ratio = np.exp(log_y-eta)
        if not np.isfinite(ratio).all():
            return np.inf, np.zeros_like(b)
        return np.mean(eta + ratio), X.T @ (1-ratio)/len(y)
    fit = minimize(objective, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B',
                   options={'gtol':1e-8, 'ftol':1e-14, 'maxiter':500})
    if not fit.success or np.max(np.abs(objective(fit.x)[1])) > 1e-6:
        raise RuntimeError('Gamma GLM did not converge')
    # Null mean is one after normalization; r is a fraction, not percent.
    return float(np.max(np.abs(np.expm1(grid @ fit.x))))


def marginal(x, method, *, n_surrogates=999, bins=18, knots=10, seed=0, alpha=.05, correction='bh'):
    from experiments.trial_data import series
    x = series(x,2)
    if x.ndim==3:
        return marginal_trials(x,method,n_surrogates=n_surrogates,bins=bins,knots=knots,seed=seed,alpha=alpha,correction=correction)
    if x.ndim != 2 or x.shape[1] < 2 or x.shape[1]%2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError('Expected finite (n, 2*p) phase/amplitude data, n>=2')
    if correction not in CORRECTIONS or method not in ('tort_mi','glm_cfc') or n_surrogates<1 or bins<2 or knots<4 or not 0<alpha<1:
        raise ValueError('Invalid PAC settings')
    n,p = len(x), x.shape[1]//2
    phase, amp = x[:,:p], x[:,p:]
    if np.any(amp<0) or (method=='glm_cfc' and np.any(amp<=0)):
        raise ValueError('Amplitude must be nonnegative (strictly positive for Gamma GLM)')
    shifts = circular_shifts(n,n_surrogates,seed)
    offsets = joint_offsets(n,n_surrogates,p,seed) if correction=='max-stat' else None
    maxima = np.full(n_surrogates,-np.inf) if offsets is not None else None
    if method=='tort_mi':
        from experimental.pac.modulation_index import tort_mi_surrogates
        result = tort_mi_surrogates(x,bins,alpha,shifts=shifts,return_null=offsets is not None)
        W,P = result[:2]
        if offsets is not None:
            for i,j in np.ndindex(W.shape):
                if np.isfinite(W[i,j]): maxima=np.maximum(maxima,result[4][i,j,offsets[:,i]])
        Q = max_adjust(W,np.ones(W.shape,bool),maxima) if offsets is not None else adjust(P,correction=correction)
        return np.where(np.isfinite(Q),(Q<=alpha).astype(float),np.nan),W,P,Q
    W = np.full((p,p), np.nan); P = W.copy()
    grid = cardinal_basis(np.linspace(-np.pi,np.pi,100), knots)
    for j in range(p):
        X = cardinal_basis(phase[:,j], knots)
        for i in range(p):
            def score(y):
                return gamma_score(X,y,grid)
            w = score(amp[:,i]); W[i,j] = w
            if not np.isfinite(w): continue
            cache={0:w}
            def cached(s):
                s=int(s)
                if s not in cache: cache[s]=score(np.roll(amp[:,i],s))
                return cache[s]
            null = np.array([cached(s) for s in shifts])
            if not np.isfinite(null).all():
                raise RuntimeError('Undefined surrogate statistic for a valid observed pair')
            P[i,j] = rank_p(w,null)
            if offsets is not None:
                joint=np.array([cached(s) for s in offsets[:,i]])
                if not np.isfinite(joint).all(): raise RuntimeError('Undefined joint surrogate')
                maxima=np.maximum(maxima,joint)
    Q = max_adjust(W,np.ones(W.shape,bool),maxima) if offsets is not None else adjust(P,correction=correction)
    A = np.where(np.isfinite(Q), (Q<=alpha).astype(float), np.nan)
    return A,W,P,Q


def marginal_trials(x, method, *, n_surrogates=999, bins=18, knots=10, seed=0, alpha=.05, correction='bh'):
    """Pool contemporaneous PAC statistics with independent trial shifts.

    The same shift for each amplitude target is used across all phase
    sources in each joint max-stat surrogate.
    """
    r,n,d=x.shape
    if d<2 or d%2 or correction not in CORRECTIONS or method not in ('tort_mi','glm_cfc') or n_surrogates<1 or bins<2 or knots<4 or not 0<alpha<1:
        raise ValueError('Invalid PAC settings')
    p=d//2; phase,amp=x[:,:,:p],x[:,:,p:]
    if np.any(amp<0) or (method=='glm_cfc' and np.any(amp<=0)):
        raise ValueError('Amplitude must be nonnegative (strictly positive for Gamma GLM)')
    rng=np.random.default_rng(seed)
    shifts=rng.integers(0,n,size=(n_surrogates,r))
    offsets=rng.integers(0,n,size=(n_surrogates,r,p)) if correction=='max-stat' else None
    maxima=np.full(n_surrogates,-np.inf) if offsets is not None else None
    zero=np.zeros(r,dtype=int)
    W=np.full((p,p),np.nan); P=W.copy()
    grid=cardinal_basis(np.linspace(-np.pi,np.pi,100),knots)
    for j in range(p):
        if method=='tort_mi':
            labels=np.floor(((phase[:,:,j]+np.pi)%(2*np.pi))/(2*np.pi)*bins).astype(int).clip(0,bins-1)
            counts=np.bincount(labels.ravel(),minlength=bins)
            if np.any(counts==0): continue
        else:
            X=cardinal_basis(phase[:,:,j].ravel(),knots)
        for i in range(p):
            a=amp[:,:,i]; scale=a.max()
            if scale==0: continue
            if method=='tort_mi':
                # FFT cross-correlation gives bin sums at every allowed
                # within-trial circular shift. Sum before forming Tort MI.
                indicator=labels[:,None,:]==np.arange(bins)[None,:,None]
                bin_fft=np.fft.rfft(indicator,axis=-1)
                amp_fft=np.fft.rfft(a/scale,axis=-1)
                sums=np.fft.irfft(bin_fft*amp_fft[:,None,:].conj(),n=n,axis=-1)
                def score(s):
                    # Correlation at s corresponds to np.roll(a,s).
                    means=np.maximum(sums[np.arange(r),:,s%n].sum(axis=0),0.)/counts
                    prob=means/means.sum(); nz=prob>0
                    return float(np.clip(np.sum(prob[nz]*np.log(prob[nz]*bins))/np.log(bins),0,1))
            else:
                def score(s):
                    y=np.concatenate([np.roll(v,int(t)) for v,t in zip(a,s)])
                    return gamma_score(X,y,grid)
            w=score(zero); W[i,j]=w
            if not np.isfinite(w): continue
            null=np.array([score(s) for s in shifts])
            if not np.isfinite(null).all(): raise RuntimeError('Undefined surrogate for a valid observed pair')
            P[i,j]=rank_p(w,null)
            if offsets is not None:
                joint=np.array([score(s[:,i]) for s in offsets])
                if not np.isfinite(joint).all(): raise RuntimeError('Undefined joint surrogate')
                maxima=np.maximum(maxima,joint)
    Q=max_adjust(W,np.ones(W.shape,bool),maxima) if offsets is not None else adjust(P,correction=correction)
    A=np.where(np.isfinite(Q),(Q<=alpha).astype(float),np.nan)
    return A,W,P,Q
