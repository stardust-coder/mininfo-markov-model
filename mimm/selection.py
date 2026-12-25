"""Two-stage group selection and full-pair post-selection PLIC.

The operator protocol is TorchDesign (including CPU). No dense pair matrix is
needed. A support is refitted once, independently of the path warm starts.
"""
from dataclasses import dataclass
import numpy as np
from .groups import _groups
from .ridge import ridge_vector, design_path_ridge, design_refit_ridge


@dataclass
class SelectionResult:
    alphas: np.ndarray
    alpha_max: float
    theta_path: np.ndarray
    refit_path: np.ndarray
    records: list
    best_index: int
    criterion: str = "plic_nw"

    def _best(self):
        if self.best_index < 0: raise RuntimeError("No converged candidate with valid PLIC")
        return self.best_index

    @property
    def best_alpha(self): return float(self.alphas[self._best()])
    @property
    def best_plic(self): return self.records[self._best()][self.criterion]
    @property
    def theta(self): return self.theta_path[self._best()].copy()
    @property
    def theta_refit(self): return self.refit_path[self._best()].copy()


def select_plic(D, groups=None, weights=None, *, alphas=None, n_alphas=81,
                alpha_min_ratio=1e-8, l2=None, refit_ridge=None,
                bandwidth=None, max_iter=5000, tol=1e-6,
                refit_max_iter=2000, refit_tol=1e-7, warm_start=True,
                progress=None, hac="nw"):
    """Minimize the selected HAC PLIC over converged candidate supports, on all pairs.

    Diagonal ridge is supported. Exact group zeros define support, no posthoc threshold.
    Failed candidates are recorded and excluded; ties choose larger alpha.
    """
    l2=design_path_ridge(D) if l2 is None else ridge_vector(l2,D.k); refit_ridge=design_refit_ridge(D,refit_ridge)
    if hac not in ("nw","politis"): raise ValueError("Invalid HAC method")
    criterion="plic_"+hac
    if not np.isfinite([tol,refit_tol,alpha_min_ratio]).all() or min(tol,refit_tol)<=0 or min(max_iter,refit_max_iter,n_alphas)<1 or not 0<alpha_min_ratio<=1:
        raise ValueError('Invalid selection settings')
    if bandwidth is not None and (not isinstance(bandwidth,(int,np.integer)) or not 0<=bandwidth<min(getattr(D,"trial_endpoint_counts",(D.N,)))):
        raise ValueError('Invalid bandwidth')
    ids,idx,w=_groups(D.k,groups,weights)
    lm=D.lambda_max(groups,weights)
    if not np.isfinite(lm) or lm<0: raise ValueError('Invalid lambda_max')
    if alphas is None:
        alphas=lm*np.geomspace(1.,alpha_min_ratio,n_alphas) if lm else np.array([0.])
    alphas=np.asarray(alphas,float)
    if alphas.ndim!=1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas<0) or np.any(np.diff(alphas)>0):
        raise ValueError('alphas must be finite, nonnegative and descending')
    path=np.full((len(alphas),D.k),np.nan); refits=path.copy(); records=[]; cache={}; x0=None
    for i,alpha in enumerate(alphas):
        row=dict(index=i,alpha=float(alpha),status='path_failed',active_groups=[],n_parameters=0,cache_hit=False)
        try:
            fit=D.fit(alpha=float(alpha),groups=groups,weights=weights,l2=l2,x0=x0,max_iter=max_iter,tol=tol)
            path[i]=fit.x
            row.update(path_kkt=float(fit.kkt_residual),path_iterations=int(fit.nit))
            if not fit.success or not np.isfinite(fit.x).all():
                row['error']='Group Lasso did not converge'; x0=None
            else:
                x0=fit.x.copy() if warm_start else None
                active=[g for g,ix in enumerate(idx) if np.any(fit.x[ix]!=0)]
                key=tuple(active)
                cols=np.sort(np.concatenate([idx[g] for g in active])) if active else np.empty(0,dtype=int)
                row.update(active_groups=[int(ids[g]) for g in active],n_parameters=len(cols),cache_hit=key in cache,status='refit_failed')
                if key not in cache:
                    sub=D.restrict(cols)
                    try:
                        if len(cols):
                            rf=sub.fit(alpha=0.,l2=refit_ridge[cols],max_iter=refit_max_iter,tol=refit_tol)
                            t=rf.x; rinfo=dict(refit_kkt=float(rf.kkt_residual),refit_iterations=int(rf.nit))
                            if not rf.success or not np.isfinite(t).all(): raise RuntimeError('Refit did not converge: '+str(rinfo))
                        else:
                            t=np.empty(0); rinfo=dict(refit_kkt=0.,refit_iterations=0)
                        ic=sub.plic(t,ridge=refit_ridge[cols],bandwidth=bandwidth,compute_politis=hac=="politis")
                        summary={k:float(ic[k]) for k in ('loglik','bias_iid','bias_nw','plic_iid','plic_nw','bias_politis','plic_politis','condition_number') if k in ic}
                        if not np.isfinite(list(summary.values())).all(): raise ValueError('Nonfinite PLIC diagnostics')
                        cache[key]=(t.copy(),dict(status='ok',bandwidth=int(ic['bandwidth']),politis_computed=ic['politis_computed'],**(dict(politis_bandwidth_max=int(ic['politis_bandwidth'].max()) if len(cols) else 0,politis_psd_clipped=ic['politis_psd_clipped'],politis_fallback_count=ic['politis_fallback_count']) if hac=='politis' else {}),**rinfo,**summary))
                    except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                        cache[key]=(None,dict(status='refit_failed',error=str(exc)))
                t,info=cache[key]; row.update(info)
                if t is not None:
                    refits[i]=0.; refits[i,cols]=t
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
            row['error']=str(exc); x0=None
        records.append(row)
        if progress is not None: progress(row)
    valid=[i for i,r in enumerate(records) if r['status']=='ok']
    best=min(valid,key=lambda i:records[i][criterion]) if valid else -1
    return SelectionResult(alphas,lm,path,refits,records,best,criterion)
