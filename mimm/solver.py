import numpy as np
from scipy.optimize import OptimizeResult
from .objective import _design, _smooth, _kkt, group_penalty, group_prox
from .groups import _groups
from .ridge import ridge_vector

def solve_group_ple(D, alpha, groups=None, weights=None, *, l2=0., x0=None,
                    max_iter=5000, tol=1e-7):
    """Monotone restarted FISTA with backtracking and groupwise KKT stopping.
    Objective: mean softplus(-D@theta) + alpha*sum(w_g*norm(theta_g))
    + l2/2*norm(theta)^2. Groups are disjoint integer labels.
    """
    D = _design(D)
    l2 = ridge_vector(l2, D.shape[1])
    if not np.isfinite([alpha,tol]).all() or alpha<0 or tol<=0 or max_iter<1:
        raise ValueError('Invalid optimization parameters')
    k = D.shape[1]
    ids, idx, w = _groups(k, groups, weights)
    a = alpha*w
    x = np.zeros(k) if x0 is None else np.array(x0,float,copy=True)
    if x.shape != (k,) or not np.isfinite(x).all():
        raise ValueError('Invalid initial vector')
    def penalty(v):
        return group_penalty(v,idx,a)
    def prox(v,L):
        return group_prox(v,idx,a/L)
    # Initial curvature estimate; backtracking enforces the local majorizer.
    L = max(float(np.max(np.mean(D*D,axis=0))/4+np.max(l2)),1e-12)
    f,g = _smooth(D,x,l2)
    obj = f+penalty(x)
    history = [obj]
    y = x.copy(); momentum=1.; nit=0
    residual = _kkt(x,g,idx,a)
    while residual > tol and nit < max_iter:
        L = max(L/1.2,1e-12)
        for attempt in range(2):
            fy,gy = _smooth(D,y,l2)
            for _ in range(100):
                z = prox(y-gy/L,L)
                fz,gz = _smooth(D,z,l2)
                diff=z-y
                if fz <= fy+gy@diff+L/2*(diff@diff)+1e-14*max(1.,abs(fy)):
                    break
                L *= 2
            else:
                raise RuntimeError('Backtracking failed')
            oz=fz+penalty(z)
            if oz <= obj+1e-14*max(1.,abs(obj)):
                break
            y=x.copy(); momentum=1.
        else:
            # Numerical stagnation, never report convergence without KKT.
            break
        new_momentum=(1+np.sqrt(1+4*momentum**2))/2
        y=z+(momentum-1)/new_momentum*(z-x)
        x=z; momentum=new_momentum; obj=oz; g=gz
        history.append(obj); nit+=1
        residual=_kkt(x,g,idx,a)
    success=bool(residual <= tol)
    return OptimizeResult(x=x, fun=obj, jac=g, nit=nit, success=success,
        message='KKT tolerance reached' if success else 'Stopped before KKT tolerance',
        kkt_residual=residual, objective_history=np.array(history),
        active_groups=ids[[np.any(x[i]!=0) for i in idx]])


