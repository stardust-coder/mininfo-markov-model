"""Shared group proximal path, support refits, information criteria."""
import numpy as np
from scipy.optimize import minimize


def refit(fun,b,mask,ridge,tol,max_iter):
    if hasattr(fun, "evaluate"):
        from .artg_fast import newton_refit
        return newton_refit(fun,b,mask,ridge,tol,max_iter)
    def restricted(v):
        z=np.zeros_like(b); z[mask]=v
        f,g=fun(z)
        return f+ridge*np.dot(v,v)/2,g[mask]+ridge*v
    res=minimize(restricted,b[mask],jac=True,method='L-BFGS-B',options={'maxiter':max_iter,'gtol':tol*.1,'ftol':1e-15,'maxls':50})
    z=np.zeros_like(b); z[mask]=res.x
    err=np.max(np.abs(restricted(res.x)[1]))
    return z,float(err),bool(np.isfinite(z).all() and err<=tol)


def group_indices(p,order,c,offset,mode):
    if mode == "edge": return [np.arange(offset+j*order*c,offset+(j+1)*order*c) for j in range(p)]
    if mode == "edge-lag": return [np.arange(offset+k*c,offset+(k+1)*c) for k in range(p*order)]
    raise ValueError("invalid group mode")

def group_weights(groups,mode):
    if mode == "unit": return np.ones(len(groups))
    if mode == "sqrt-size": return np.sqrt([len(ids) for ids in groups])
    raise ValueError("invalid group weights")

def prox(v,step,alpha,offset,groups,weights=None):
    z=v.copy()
    for ids,w in zip(groups,np.ones(len(groups)) if weights is None else weights):
        norm=np.linalg.norm(v[ids]); z[ids]=v[ids]*max(0.,1-step*alpha*w/max(norm,1e-300))
    return z


def kkt(b,g,alpha,offset,groups,weights=None):
    free=np.ones(len(b),dtype=bool)
    for ids in groups: free[ids]=False
    err=np.max(np.abs(g[free])) if free.any() else 0.
    for ids,w in zip(groups,np.ones(len(groups)) if weights is None else weights):
        v=b[ids]; norm=np.linalg.norm(v)
        e=np.linalg.norm(g[ids]+alpha*w*v/norm) if norm else max(0.,np.linalg.norm(g[ids])-alpha*w)
        err=max(err,e)
    return float(err)


def fit_path(fun,b,alpha,ridge,offset,groups,tol,max_iter,weights=None):
    if hasattr(fun, "evaluate"):
        from .artg_fast import newton_path
        return newton_path(fun,b,alpha,ridge,offset,groups,tol,max_iter,weights)
    def smooth(z):
        f,g=fun(z); return f+ridge*np.dot(z,z)/2,g+ridge*z
    z=b.copy(); t=1.; L=1.
    for it in range(1,max_iter+1):
        f,g=smooth(z)
        while True:
            new=prox(z-g/L,1/L,alpha,offset,groups,weights); delta=new-z
            fn,gn=smooth(new)
            if fn<=f+np.dot(g,delta)+L*np.dot(delta,delta)/2+1e-14: break
            L*=2
            if L>1e20: raise RuntimeError('line search failed')
        err=kkt(new,gn,alpha,offset,groups,weights)
        if err<=tol: return new,err,True,it
        tn=(1+np.sqrt(1+4*t*t))/2
        restart=np.dot(z-new,new-b)>0
        z=new+(t-1)/tn*(new-b)
        if restart: z=new.copy(); tn=1.
        b=new; t=tn
    return b,err,False,max_iter


def select(funs,p,order,components,offset,groups,nobs,*,n_alphas=81,alpha_min_ratio=1e-8,l2=0.,refit_ridge=0.,tol=1e-6,relative_tol=1e-3,refit_tol=1e-7,max_iter=5000,refit_max_iter=2000,criterion=None,progress=False,weight_mode="unit", complexity=None, score_name='aic'):
    if any(getattr(f,"is_artg",False) for f in funs) and (l2!=0 or refit_ridge!=0):
        raise ValueError("AR-TG ridge is disabled")
    from .devices import target_map
    if complexity is not None and refit_ridge != 0:
        raise ValueError('TIC requires unpenalized refit')
    complexity_cache = {}
    weights=[group_weights(gs,weight_mode) for gs in groups]
    size=offset+p*order*components
    base=[]
    for f,gs in zip(funs,groups):
        mask=np.ones(size,dtype=bool)
        for ids in gs: mask[ids]=False
        z,e,ok=refit(f,np.zeros(size),mask,l2,refit_tol,refit_max_iter)
        if not ok: raise RuntimeError(f'baseline failed: KKT={e:g}')
        base.append(z)
    amax=max((np.linalg.norm((f(b)[1]+l2*b)[ids])/w for f,b,gs,ws in zip(funs,base,groups,weights) for ids,w in zip(gs,ws)),default=0.)
    alphas=amax*np.geomspace(1,alpha_min_ratio,n_alphas)
    rows=[]; paths=[]; refits=[]; masks=[]; cache={}; best=None
    for index,a in enumerate(alphas):
        if progress: print(f"[path {index+1}/{len(alphas)}] alpha={a:.6g}",flush=True)
        threshold=max(1e-12,min(tol,relative_tol*a)) if relative_tol>0 and a>0 else tol
        fits=target_map(funs,lambda i: fit_path(funs[i],base[i],a,l2,offset,groups[i],threshold,max_iter,weights[i]))
        base=[v[0] for v in fits]; B=np.array(base)
        # Selected group blocks, plus any permanently free coefficients.
        mask=np.ones_like(B,dtype=bool)
        for j,gs in enumerate(groups):
            for ids in gs: mask[j,ids]=np.any(B[j,ids]!=0)
        support=mask[:,offset:].reshape(p,p,order,components).any(axis=(2,3))
        # Match MIMM group IDs: target/source for edge, lag/target/source for edge-lag.
        active=sorted((g%order)*p*p+i*p+g//order if len(gs)==p*order else i*p+g
                      for i,gs in enumerate(groups) for g,ids in enumerate(gs) if mask[i,ids].all())
        row=dict(index=index,alpha=float(a),status='path_failed',n_edges=int(support.sum()),n_cross_channel_edges=int(support.sum()-np.trace(support)),n_parameters=int(mask.sum()),active_groups=active,n_groups=len(active),n_active_groups=len(active),n_lag_edges=int(mask[:,offset:].reshape(p,p,order,components).any(axis=3).sum()),path_kkt=max(v[1] for v in fits),path_iterations=max(v[3] for v in fits),cache_hit=False)
        R=np.full_like(B,np.nan)
        if all(v[2] for v in fits):
            key=mask.tobytes(); row['cache_hit']=key in cache
            if key not in cache:
                rs=target_map(funs,lambda i: refit(funs[i],B[i],mask[i],refit_ridge,refit_tol,refit_max_iter))
                R=np.array([v[0] for v in rs]); ok=all(v[2] for v in rs); e=max(v[1] for v in rs)
                cache[key]=(R,ok,e)
            R,ok,e=cache[key]; row['refit_kkt']=e
            row['status']='ok' if ok else 'refit_failed'
            if ok:
                ll=-nobs*sum(f(v)[0] for f,v in zip(funs,R))
                k=int(mask.sum())
                if criterion is not None: ll,k=criterion(R,mask)
                score=-2*ll+2*k
                row['n_parameters']=k
                try:
                    if complexity is not None and key not in complexity_cache:
                        complexity_cache[key] = complexity(R, mask)
                    df = k if complexity is None else complexity_cache[key]
                    score = -2*ll+2*df
                    if np.isfinite(score):
                        row.update(loglik=float(ll),aic=float(-2*ll+2*k),effective_df=float(df),criterion_score=float(score))
                        row[score_name] = float(score)
                        if best is None or score<rows[best]['criterion_score']: best=index
                    else: row['status']='refit_failed'
                except np.linalg.LinAlgError:
                    row['status']='criterion_failed'
        if progress: print(f"  {row['status']} edges={row['n_edges']} iterations={row['path_iterations']} KKT={row['path_kkt']:.3g} {score_name.upper()}={row.get('criterion_score',float('nan')):.8g}",flush=True)
        rows.append(row); paths.append(B.copy()); refits.append(R.copy()); masks.append(mask.copy())
    if best is None: raise RuntimeError('No converged candidate')
    return alphas,amax,rows,np.array(paths),np.array(refits),np.array(masks),best
