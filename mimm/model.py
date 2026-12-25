import warnings
import numpy as np
from scipy.optimize import minimize
from .objective import _design, _smooth, _kkt, lambda_max
from .groups import _groups
from .ridge import ridge_vector
from .solver import solve_group_ple
from .design import build_design, statistic

class MIMM:
    def __init__(self,h,order=1):
        if not isinstance(order,(int,np.integer)) or order<1:
            raise ValueError('order must be a positive integer')
        self.h=h; self.order=order

    def _local(self,x,times):
        return statistic(x,self.h,self.order,times)

    def swap_features(self,x,max_pairs=None,seed=0,*,backend='auto',pairs=None,endpoint='interior',chunk_size=256):
        return build_design(x,self.h,self.order,max_pairs=max_pairs,seed=seed,backend=backend,pairs=pairs,endpoint=endpoint,chunk_size=chunk_size)

    def fit(self,x,max_pairs=None,seed=0,l2=0.,*,alpha=0.,groups=None,weights=None,max_iter=5000,tol=1e-7,backend="auto",pairs=None,endpoint="interior",chunk_size=256,device="cpu"):
        if backend=="matrix_free":
            if max_pairs is not None or pairs is not None or endpoint!="interior": raise ValueError("matrix_free requires complete interior pairs")
            from experiments.multitrial_mimm import make_trial_design
            if np.ndim(x)==1: x=np.asarray(x)[:,None]
            return self.fit_design(make_trial_design(x,self.h,self.order,device=device,chunk_size=chunk_size,design_mode="matrix-free"),alpha=alpha,groups=groups,weights=weights,l2=l2,max_iter=max_iter,tol=tol)
        return self.fit_design(self.swap_features(x,max_pairs,seed,backend=backend,pairs=pairs,endpoint=endpoint,chunk_size=chunk_size),alpha=alpha,groups=groups,weights=weights,l2=l2,max_iter=max_iter,tol=tol)

    def fit_design(self,D,*,alpha=0.,groups=None,weights=None,l2=0.,x0=None,max_iter=5000,tol=1e-7):
        if hasattr(D,"chunks") and hasattr(D,"fit"):
            result=D.fit(alpha=alpha,groups=groups,weights=weights,l2=l2,x0=x0,max_iter=max_iter,tol=tol)
            self.result_=result; self.theta_=result.x.copy(); self.active_groups_=result.active_groups
            self.lambda_max_=D.lambda_max(groups,weights)
            if not result.success: warnings.warn(str(result.message),RuntimeWarning,stacklevel=2)
            return self
        D=_design(D)
        l2 = ridge_vector(l2, D.shape[1])
        if not np.isfinite([alpha,tol]).all() or alpha<0 or tol<=0 or max_iter<1:
            raise ValueError('Invalid optimization parameters')
        ids,idx,w=_groups(D.shape[1],groups,weights)
        if alpha==0:
            initial=np.zeros(D.shape[1]) if x0 is None else np.asarray(x0,float)
            result=minimize(lambda v:_smooth(D,v,l2),initial,jac=True,method='L-BFGS-B',options={'gtol':tol,'ftol':1e-15,'maxiter':max_iter})
            result.kkt_residual=_kkt(result.x,result.jac,idx,alpha*w)
            result.active_groups=ids[[np.any(result.x[i]!=0) for i in idx]]
            result.success=bool(result.kkt_residual <= tol)
            if not result.success: result.message="KKT tolerance not reached"
        else:
            result=solve_group_ple(D,alpha,groups,weights,l2=l2,x0=x0,max_iter=max_iter,tol=tol)
        self.result_=result; self.theta_=result.x.copy(); self.active_groups_=result.active_groups
        self.lambda_max_=lambda_max(D,groups,weights)
        if not result.success: warnings.warn(str(result.message),RuntimeWarning,stacklevel=2)
        return self

    def fit_path(self,D,alphas,*,groups=None,weights=None,l2=0.,max_iter=5000,tol=1e-7):
        """Fit descending positive lambdas on the SAME swap design, warm starts.
        Returns list of OptimizeResult, each independently retaining its vector.
        """
        D=D if hasattr(D,"chunks") else _design(D); alphas=np.asarray(alphas,float)
        if alphas.ndim!=1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas<=0) or np.any(np.diff(alphas)>0):
            raise ValueError('alphas must be positive and descending')
        results=[]; x0=None
        for a in alphas:
            self.fit_design(D,alpha=a,groups=groups,weights=weights,l2=l2,x0=x0,max_iter=max_iter,tol=tol)
            self.result_.alpha=float(a); results.append(self.result_); x0=self.theta_
        return results
