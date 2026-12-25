"""Working-set proximal Newton for the original full-pair Group Lasso.

A quadratic model is solved approximately with a group-scaled proximal
iteration. No group is permanently screened; convergence is certified on
all original columns. The caller retains the monotone FISTA fallback.
"""
import numpy as np
import torch
from scipy.optimize import OptimizeResult


@torch.no_grad()
def fit_path(D, *, alpha, groups, weights, l2, x0, max_iter, tol,
             record_history=False, progress=None):
    from .ridge import ridge_vector
    l2 = ridge_vector(l2, D.k)
    opts=dict(alpha=alpha, groups=groups, weights=weights, l2=l2,
              tol=tol, record_history=record_history, progress=progress)
    # Avoid large dense curvature allocations or expensive matrix-free passes.
    if alpha <= 0 or D.k > 4096 or (D._dense is None and D.B*D.k**2 > 100_000_000):
        result=D.fit(x0=x0,max_iter=max_iter,**opts)
        result.path_solver='fista'; result.newton_iterations=0; result.newton_attempts=0; result.inner_iterations=0
        return result
    ids,label,w,norms=D._group_ops(groups,weights)
    a=alpha*w
    def kkt(x,g):
        n=norms(x); nz=n>0
        r=norms(g+(a/torch.where(nz,n,torch.ones_like(n))*nz)[label]*x)
        return float(torch.where(nz,r,torch.clamp(r-a,min=0)).max())
    def objective(x,f): return float(f+a.dot(norms(x)))
    # A short proximal phase establishes exact zero groups and a warm start.
    seed=D.fit(x0=x0,max_iter=min(20,max_iter),**opts)
    seed.path_solver='fista'; seed.newton_iterations=0; seed.newton_attempts=0; seed.inner_iterations=0
    if seed.success or seed.nit>=max_iter: return seed
    x=D.tensor(seed.x); f,g=D.smooth(x,l2); r=kkt(x,g)
    hist=list(seed.objective_history); kh=list(seed.kkt_history)
    nit=seed.nit; newton=0; attempts=0; inner_iterations=0; reason='Newton budget reached'
    # Keep the expensive Hessian passes bounded. Inner iterations operate
    # only on the small quadratic model, not the exchange-pair matrix.
    try:
        for _ in range(min(20,max_iter-nit)):
            attempts+=1
            active=(norms(x)>0)|(norms(g)>a)
            cols=torch.nonzero(active[label],as_tuple=True)[0]
            if not len(cols): break
            sub=D.restrict(cols.cpu().numpy())
            xx=x[cols]; gg=g[cols]
            _,lab,aw,nn=sub._group_ops(label[cols].cpu().numpy(),a[active].cpu().numpy())
            H=xx.new_zeros((len(cols),len(cols)))
            for _,_,M in sub.chunks():
                z=M@xx
                H+=M.T@((torch.sigmoid(z)*torch.sigmoid(-z))[:,None]*M)
            H/=D.B; H=(H+H.T)*.5; H.diagonal().add_(D.tensor(l2)[cols])
            # Group-constant coordinate scale preserves the exact group prox.
            diag=torch.zeros_like(aw).scatter_reduce_(0,lab,H.diagonal(),reduce='amax',include_self=True)
            scale=torch.rsqrt(torch.clamp(diag,min=1e-12))[lab]
            Q=H*scale[:,None]*scale[None,:]
            # A strictly positive model-only floor is not an objective ridge.
            Q.diagonal().add_(1e-8)
            L=max(float(Q.abs().sum(1).max()),1e-8)
            u0=xx/scale; b=gg*scale; penalty=aw*torch.zeros_like(aw).scatter_reduce_(0,lab,scale,reduce='amax',include_self=True)
            u=u0.clone(); y=u.clone(); momentum=1.
            for j in range(1200):
                inner_iterations+=1
                v=y-(b+Q@(y-u0))/L
                s=torch.clamp(1-penalty/(L*torch.clamp(nn(v),min=torch.finfo(v.dtype).tiny)),min=0)
                z=v*s[lab]
                if j%20==19:
                    qg=b+Q@(z-u0); nz=nn(z)>0
                    qr=nn(qg+(penalty/torch.where(nz,nn(z),torch.ones_like(penalty))*nz)[lab]*z)
                    if float(torch.where(nz,qr,torch.clamp(qr-penalty,min=0)).max()) <= max(tol*float(scale.min())*.1, min(.01,r*.1)*float(scale.min())):
                        u=z; break
                t=(1+np.sqrt(1+4*momentum**2))/2
                y=z+(momentum-1)/t*(z-u); u=z; momentum=t
            target=x.clone(); target[cols]=u*scale
            direction=target-x
            delta=float(g.dot(direction)+a.dot(norms(target)-norms(x)))
            if not np.isfinite(delta) or delta>=0:
                reason='No descent direction'; break
            old=objective(x,f); accepted=False
            for j in range(25):
                step=2.**(-j); trial=target if j==0 else x+step*direction
                tf,tg=D.smooth(trial,l2)
                value=objective(trial,tf)
                if np.isfinite(value) and value<=old+1e-4*step*delta+1e-14*max(1.,abs(old)):
                    accepted=True; break
            if not accepted:
                reason='Newton line search failed'; break
            x,f,g=trial,tf,tg; r=kkt(x,g); nit+=1; newton+=1
            hist.append(value); kh.append(r)
            sub=H=Q=M=None
            if progress: progress(nit,value,r)
            if r<=tol:
                return OptimizeResult(x=x.cpu().numpy(),fun=value,jac=g.cpu().numpy(),nit=nit,success=True,kkt_residual=r,message='Full-group KKT tolerance reached',active_groups=ids[(norms(x)>0).cpu().numpy()],objective_history=np.asarray(hist),kkt_history=np.asarray(kh),path_solver='prox-newton',newton_iterations=newton,newton_attempts=attempts,inner_iterations=inner_iterations)
    except (torch.OutOfMemoryError,MemoryError,np.linalg.LinAlgError) as exc:
        reason=type(exc).__name__
    # Drop large temporary tensors before invoking the fallback.
    sub=H=Q=M=None
    if D.device.type=='cuda' and 'Memory' in reason: torch.cuda.empty_cache()
    # No acceptance based only on the working-set residual or objective change.
    if nit<max_iter:
        result=D.fit(x0=x.cpu().numpy(),max_iter=max_iter-nit,**opts)
        result.nit+=nit
        result.objective_history=np.r_[hist,result.objective_history[1:]]
        result.kkt_history=np.r_[kh,result.kkt_history[1:]]
    else:
        result=OptimizeResult(x=x.cpu().numpy(),fun=objective(x,f),jac=g.cpu().numpy(),nit=nit,success=r<=tol,kkt_residual=r,message=reason,active_groups=ids[(norms(x)>0).cpu().numpy()],objective_history=np.asarray(hist),kkt_history=np.asarray(kh))
    result.path_solver='prox-newton+fista'; result.newton_iterations=newton; result.newton_attempts=attempts; result.inner_iterations=inner_iterations
    result.newton_message=reason
    return result
