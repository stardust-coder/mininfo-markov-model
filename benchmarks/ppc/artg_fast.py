"""Float64 AR-TG derivatives on CPU or CUDA; small Newton systems on CPU."""
import numpy as np
from scipy.special import i0e, i1e
from scipy.optimize import brentq
from .artg import design


class Objective:
    is_artg = True
    def __init__(self, D, y, device='cpu'):
        self.device = device
        self.D, self.y = D, y
        if device != 'cpu':
            import torch
            self.torch = torch
            self.D = torch.as_tensor(D, dtype=torch.float64, device=device)
            self.y = torch.as_tensor(y, dtype=torch.float64, device=device)

    def __call__(self, b):
        return self.evaluate(b, False)

    def evaluate(self, b, hessian=True):
        D, y = self.D, self.y
        if self.device == 'cpu':
            eta = D @ b
            k = np.linalg.norm(eta, axis=1)
            r = i1e(k)/i0e(k)
            safe = np.maximum(k, 1e-10)
            a = np.where(k < 1e-5, .5-k*k/16, r/safe)
            loss = np.mean(np.log(2*np.pi)+np.log(i0e(k))+k-np.sum(eta*y,axis=1))
            g = np.einsum('nti,nt->i', D, eta*a[:,None]-y)/len(y)
            if not hessian: return float(loss), g
            radial = np.where(k < 1e-5, .5-3*k*k/16, 1-a-r*r)
            u = eta/safe[:,None]
            H = a[:,None,None]*np.eye(2)+(radial-a)[:,None,None]*u[:,:,None]*u[:,None,:]
            return float(loss),g,np.einsum('nti,nts,nsj->ij',D,H,D,optimize=True)/len(y)
        t = self.torch
        with t.no_grad():
            eta = D @ t.as_tensor(b,dtype=t.float64,device=self.device)
            k = t.linalg.vector_norm(eta,dim=1)
            r = t.special.i1e(k)/t.special.i0e(k)
            safe = k.clamp_min(1e-10)
            a = t.where(k<1e-5,.5-k*k/16,r/safe)
            loss = (np.log(2*np.pi)+t.log(t.special.i0e(k))+k-(eta*y).sum(1)).mean()
            g = t.einsum('nti,nt->i',D,eta*a[:,None]-y)/len(y)
            if not hessian: return float(loss),g.cpu().numpy()
            radial = t.where(k<1e-5,.5-3*k*k/16,1-a-r*r)
            u = eta/safe[:,None]
            H = a[:,None,None]*t.eye(2,dtype=t.float64,device=self.device)+(radial-a)[:,None,None]*u[:,:,None]*u[:,None,:]
            h = (D.transpose(1,2) @ (H @ D)).mean(0)
            return float(loss),g.cpu().numpy(),h.cpu().numpy()


def objectives(x, order, device, form="difference"):
    from experiments.trial_data import lag_targets
    D=design(x,order,form)
    target=lag_targets(x,order)
    y=np.stack([np.cos(target),np.sin(target)],-1)
    from .devices import assigned_devices
    fs=[Objective(D,y[:,j],dev) for j,dev in enumerate(assigned_devices(device,x.shape[-1]))]
    shared={}
    for f in fs:
        if f.device in shared: f.D=shared[f.device]
        else: shared[f.device]=f.D
    return fs


def quadratic(b,g,H,groups,alpha,tol,weights=None):
    """Approximately minimize the local quadratic + group penalty by blocks."""
    free=np.ones(len(b),bool)
    for ids in groups: free[ids]=False
    blocks=[(np.flatnonzero(free),0.)] if free.any() else []
    blocks += [(ids,alpha*w) for ids,w in zip(groups,np.ones(len(groups)) if weights is None else weights)]
    eig=[np.linalg.eigh(H[np.ix_(ids,ids)]) for ids,_ in blocks]
    z=b.copy(); grad=g.copy()
    for _ in range(200):
        for (ids,pen),(v,U) in zip(blocks,eig):
            rhs=H[np.ix_(ids,ids)]@z[ids]-grad[ids]
            if np.linalg.norm(rhs)<=pen: new=np.zeros(len(ids))
            else:
                q=U.T@rhs
                if pen==0: new=U@(q/v)
                else:
                    def root(s): return np.linalg.norm(q*s/(v+s))-pen
                    hi=max(1.,float(v.max()))
                    while root(hi)<0: hi*=2
                    s=brentq(root,0.,hi,xtol=1e-15)
                    new=U@(q/(v+s))
            delta=new-z[ids]; z[ids]=new; grad+=H[:,ids]@delta
        from .selection import kkt
        if kkt(z,grad,alpha,0,groups,weights)<=tol: break
    return z


def newton_path(fun,b,alpha,ridge,offset,groups,tol,max_iter,weights=None):
    if ridge!=0: raise ValueError("AR-TG ridge is disabled")
    weights=np.ones(len(groups)) if weights is None else weights
    from .selection import kkt
    def penalty(z): return alpha*sum(w*np.linalg.norm(z[ids]) for ids,w in zip(groups,weights))
    for it in range(1,max_iter+1):
        f,g,H=fun.evaluate(b); f+=ridge*np.dot(b,b)/2; g+=ridge*b
        err=kkt(b,g,alpha,offset,groups,weights)
        if err<=tol: return b,err,True,it
        H=(H+H.T)/2+ridge*np.eye(len(b))
        H+=max(0.,1e-10-np.linalg.eigvalsh(H)[0])*np.eye(len(b))
        z=quadratic(b,g,H,groups,alpha,max(tol*.1,err*.05),weights)
        delta=z-b; change=np.dot(g,delta)+penalty(z)-penalty(b)
        if change>=0:
            from .selection import prox
            L=max(np.linalg.eigvalsh(H)[-1],1e-10)
            z=prox(b-g/L,1/L,alpha,offset,groups,weights); delta=z-b
            change=np.dot(g,delta)+penalty(z)-penalty(b)
        step=1.
        for _ in range(50):
            trial=z.copy() if step==1. else b+step*delta
            fn,_=fun(trial); fn+=ridge*np.dot(trial,trial)/2
            if fn+penalty(trial)<=f+penalty(b)+1e-4*step*change+1e-14: break
            step*=.5
        else: return b,err,False,it
        b=trial
    _,g=fun(b); err=kkt(b,g+ridge*b,alpha,offset,groups,weights)
    return b,err,err<=tol,max_iter


def newton_refit(fun,b,mask,ridge,tol,max_iter):
    class Restricted:
        def evaluate(self,v):
            z=np.zeros_like(b); z[mask]=v
            f,g,H=fun.evaluate(z)
            return f,g[mask],H[np.ix_(mask,mask)]
        def __call__(self,v):
            z=np.zeros_like(b); z[mask]=v
            f,g=fun(z); return f,g[mask]
    v,e,ok,_=newton_path(Restricted(),b[mask],0.,ridge,0,[],tol,max_iter)
    z=np.zeros_like(b); z[mask]=v
    return z,e,ok
