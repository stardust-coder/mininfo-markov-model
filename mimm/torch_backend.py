"""Full-pair PyTorch backend with memory-aware optional caching.

Built-in bilinear features run on device; arbitrary Python h runs locally on CPU.
All reductions are float64. CUDA scatter reductions may differ in last bits.
"""
import os
import time
import numpy as np
import torch
from scipy.optimize import minimize, OptimizeResult
from .features import ar_features, var_features, torus_features, phase_difference_features, phase_amplitude_features
from .groups import _groups
from .criteria import _finish_plic


class TorchDesign:
    def __init__(self, x, h, order=1, *, device='cpu', chunk_size=None, design_mode='auto', progress=False):
        x=np.array(x, dtype=np.float64, copy=True)
        if x.ndim==1: x=x[:,None]
        if x.ndim!=2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError('Invalid data')
        if not isinstance(order,(int,np.integer)) or order<1 or len(x)-2*order<2:
            raise ValueError('Invalid order or too few endpoints')
        if chunk_size is not None and (not isinstance(chunk_size,(int,np.integer)) or chunk_size<1):
            raise ValueError('Invalid chunk size')
        self.device=torch.device(device); self.progress=progress; self._dense=None; self._step=None
        self.d=order; self.N=len(x)-2*order; self.B=self.N*(self.N-1)//2
        self.h=h; self.x=x
        self.k=np.asarray(h(x[order::-1]),float).size
        if not self.k: raise ValueError('Empty feature vector')
        self.shape=(self.B,self.k)
        if design_mode not in ('auto','cached','cpu-cache','matrix-free'): raise ValueError('Invalid design mode')
        # Host budget also respects a cgroup limit, when available.
        try: host=int(os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'))
        except (ValueError,OSError,AttributeError): host=0
        try:
            with open('/sys/fs/cgroup/memory.max') as f: limit=f.read().strip()
            with open('/sys/fs/cgroup/memory.current') as f: used=int(f.read())
            if limit!='max': host=min(host,max(0,int(limit)-used))
        except (OSError,ValueError): pass
        # Divide host allowance across concurrently active worker processes.
        host_budget=min(host//(8*max(1,int(os.environ.get('MIMM_WORKERS','1')))), 4*1024**3)
        free=torch.cuda.mem_get_info(self.device)[0] if self.device.type=='cuda' else host
        budget=int(free*.25) if self.device.type=='cuda' else host_budget
        size=self.B*self.k*8
        self.design_mode=design_mode
        if design_mode=='auto':
            self.design_mode='cached' if size<=budget else ('cpu-cache' if self.device.type=='cuda' and size<=host_budget else 'matrix-free')
        self.chunk_size=int(chunk_size) if chunk_size is not None else max(1,min(self.B,262144 if self.device.type=='cuda' else 65536,max(1,int(min(free*.08,128*1024**2)/(8*max(1,self.k)*8)))))
        a=torch.arange(self.N,device=self.device,dtype=torch.int64)
        self.offset=a*(2*self.N-a-1)//2
        self.phase=h is phase_difference_features
        self.pac=h is phase_amplitude_features
        self.special=h in (var_features,torus_features,phase_difference_features,phase_amplitude_features) or (h is ar_features and x.shape[1]==1)
        if self.special:
            v=self.tensor(x)
            self.u=torch.stack((v.cos(),v.sin()),dim=-1) if h is torus_features else v[...,None]
            if self.pac:
                phase=v[:,:v.shape[1]//2]
                self.pac_trig=torch.stack((phase.cos(),phase.sin()),-1)
        else:
            self.cache=np.stack([np.asarray(h(x[t-order:t+1][::-1]),float).reshape(-1) for t in range(order,len(x))])
            if not np.isfinite(self.cache).all(): raise ValueError('Nonfinite feature')

        if self.progress: print(f'[{self.device}] design={self.design_mode}, shape={self.shape}, chunk={self.chunk_size}, matrix={size/2**20:.1f} MiB',flush=True)
        if self.design_mode!='matrix-free':
            target=self.device if self.design_mode=='cached' else torch.device('cpu')
            try:
                dense=torch.empty(self.shape,dtype=torch.float64,device=target)
                start=0; last=time.monotonic()
                for i,j in self.pairs():
                    D=self._features(i,j); dense[start:start+len(i)].copy_(D); start+=len(i)
                    if self.progress and (time.monotonic()-last>=5 or start==self.B):
                        print(f'[{self.device}] cache {start}/{self.B} pairs',flush=True); last=time.monotonic()
                self._dense=dense
            except (torch.OutOfMemoryError,MemoryError):
                if design_mode!='auto': raise
                self._dense=None; self.design_mode='matrix-free'
                if self.progress: print(f'[{self.device}] cache allocation failed; using matrix-free',flush=True)

    def tensor(self,v):
        return torch.as_tensor(v,dtype=torch.float64,device=self.device)

    def pairs(self):
        """Lexicographic local pairs, generated from ranks, O(N+chunk) storage."""
        for start in range(0,self.B,self.chunk_size):
            rank=torch.arange(start,min(start+self.chunk_size,self.B),device=self.device,dtype=torch.int64)
            i=torch.searchsorted(self.offset,rank,right=True)-1
            j=rank-self.offset[i]+i+1
            yield i,j

    def _features(self,i,j):
        i=i+self.d; j=j+self.d
        if self.phase:
            return self._phase_features(i,j)
        if self.pac:
            return self._pac_features(i,j)
        if self.special:
            u=self.u
            def swapped(t): return torch.where(t==i,j,torch.where(t==j,i,t))
            blocks=[]
            for lag in range(1,self.d+1):
                ts=(i,j,i+lag,j+lag)
                block=torch.zeros((len(i),u.shape[1],u.shape[1],u.shape[2],u.shape[2]),device=self.device,dtype=u.dtype)
                for a,t in enumerate(ts):
                    valid=torch.ones_like(t,dtype=torch.bool)
                    for previous in ts[:a]: valid &= t!=previous
                    before=torch.einsum('bia,bjc->bijac',u[t],u[t-lag])
                    after=torch.einsum('bia,bjc->bijac',u[swapped(t)],u[swapped(t-lag)])
                    block+=(before-after)*valid[:,None,None,None,None]
                blocks.append(block.reshape(len(i),-1))
            return torch.cat(blocks,dim=1)
        # Arbitrary h: only affected windows, never copy the entire series per pair.
        out=np.empty((len(i),self.k)); d=self.d
        for b,(a,c) in enumerate(zip(i.cpu().numpy(),j.cpu().numpy())):
            times=np.union1d(np.arange(a,a+d+1),np.arange(c,c+d+1))
            delta=self.cache[times-d].sum(0)
            for t in times:
                idx=np.arange(t,t-d-1,-1)
                idx=np.where(idx==a,c,np.where(idx==c,a,idx))
                delta-=np.asarray(self.h(self.x[idx]),float).reshape(-1)
            out[b]=delta
        if not np.isfinite(out).all(): raise ValueError('Nonfinite feature')
        return self.tensor(out)

    def _phase_features(self,i,j,columns=None):
        # i,j are absolute time indices here. Directly generate selected columns.
        u=self.u[...,0]; p=u.shape[1]
        def swap(t): return torch.where(t==i,j,torch.where(t==j,i,t))
        if columns is None:
            blocks=[]
            for lag in range(1,self.d+1):
                out=u.new_zeros((len(i),p,p,2)); times=(i,j,i+lag,j+lag)
                for q,t in enumerate(times):
                    valid=torch.ones_like(t,dtype=torch.bool)
                    for old in times[:q]: valid &= t!=old
                    a=u[t,:,None]-u[t-lag,None,:]
                    b=u[swap(t),:,None]-u[swap(t-lag),None,:]
                    out+=torch.stack((a.cos()-b.cos(),a.sin()-b.sin()),-1)*valid[:,None,None,None]
                blocks.append(out.reshape(len(i),-1))
            return torch.cat(blocks,dim=1)
        out=u.new_zeros((len(i),sum(len(block[1]) for block in columns)))
        for lag,loc,target,source,component in columns:
            block=u.new_zeros((len(i),len(loc))); times=(i,j,i+lag,j+lag)
            for q,t in enumerate(times):
                valid=torch.ones_like(t,dtype=torch.bool)
                for old in times[:q]: valid &= t!=old
                a=u[t[:,None],target]-u[(t-lag)[:,None],source]
                b=u[swap(t)[:,None],target]-u[swap(t-lag)[:,None],source]
                block+=torch.where(component==0,a.cos()-b.cos(),a.sin()-b.sin())*valid[:,None]
            out[:,loc]=block
        return out

    def _pac_features(self,i,j,columns=None):
        v=self.u[...,0]; p=v.shape[1]//2
        amp=v[:,p:]; trig=self.pac_trig
        def swap(t): return torch.where(t==i,j,torch.where(t==j,i,t))
        if columns is None:
            blocks=[]
            for lag in range(1,self.d+1):
                out=v.new_zeros((len(i),p,p,2)); times=(i,j,i+lag,j+lag)
                for q,t in enumerate(times):
                    valid=torch.ones_like(t,dtype=torch.bool)
                    for old in times[:q]: valid &= t!=old
                    a=amp[t,:,None,None]*trig[t-lag,None,:,:]
                    b=amp[swap(t),:,None,None]*trig[swap(t-lag),None,:,:]
                    out+=(a-b)*valid[:,None,None,None]
                blocks.append(out.reshape(len(i),-1))
            return torch.cat(blocks,dim=1)
        out=v.new_zeros((len(i),sum(len(block[1]) for block in columns)))
        for lag,loc,target,source,component in columns:
            block=v.new_zeros((len(i),len(loc))); times=(i,j,i+lag,j+lag)
            for q,t in enumerate(times):
                valid=torch.ones_like(t,dtype=torch.bool)
                for old in times[:q]: valid &= t!=old
                a=amp[t[:,None],target]*trig[(t-lag)[:,None],source,component]
                b=amp[swap(t)[:,None],target]*trig[swap(t-lag)[:,None],source,component]
                block+=(a-b)*valid[:,None]
            out[:,loc]=block
        return out

    def chunks(self):
        start=0
        for i,j in self.pairs():
            D=self._features(i,j) if self._dense is None else self._dense[start:start+len(i)].to(self.device)
            yield i,j,D
            start+=len(i)

    @torch.no_grad()
    def smooth(self,theta,l2=0.,gradient=True):
        t=self.tensor(theta); loss=t.new_zeros(()); g=torch.zeros_like(t)
        blocks=(self._dense,) if self._dense is not None and self._dense.device==self.device else (D for _,_,D in self.chunks())
        for D in blocks:
            z=D@t; loss+=torch.nn.functional.softplus(-z).sum()
            if gradient: g-=D.T@torch.sigmoid(-z)
        return loss/self.B+l2*t.dot(t)/2, g/self.B+l2*t if gradient else None

    @torch.no_grad()
    def evaluate(self,theta,theta_batch=32):
        t=self.tensor(theta)
        if t.ndim==1: t=t[None,:]
        if t.ndim!=2 or t.shape[1]!=self.k or theta_batch<1: raise ValueError('Invalid evaluation settings')
        out=t.new_zeros(len(t))
        # Generate each design chunk once, reuse for all theta batches.
        for _,_,D in self.chunks():
            for a in range(0,len(t),theta_batch):
                z=D@t[a:a+theta_batch].T
                out[a:a+theta_batch]-=torch.nn.functional.softplus(-z).sum(0)
        return out.cpu().numpy()

    @torch.no_grad()
    def plic(self,theta,*,ridge=0.,bandwidth=None):
        t=self.tensor(theta); J=t.new_zeros((self.k,self.k)); phi=t.new_zeros((self.N,self.k)); ll=t.new_zeros(())
        for i,j,D in self.chunks():
            z=D@t; v=torch.sigmoid(-z); ll-=torch.nn.functional.softplus(-z).sum()
            J+=D.T@((v*torch.sigmoid(z))[:,None]*D)
            scores=v[:,None]*D
            phi.index_add_(0,i,scores); phi.index_add_(0,j,scores)
        # Shared reference finalization (small k^2 and N*k arrays).
        return _finish_plic(float(ll),J.cpu().numpy()/self.B,phi.cpu().numpy()/(self.N-1),self.B,self.N,ridge,bandwidth)

    def _group_ops(self,groups,weights):
        ids,idx,w=_groups(self.k,groups,weights)
        label=np.empty(self.k,dtype=np.int64)
        for g,i in enumerate(idx): label[i]=g
        label=torch.as_tensor(label,device=self.device); w=self.tensor(w)
        def norms(v): return torch.sqrt(torch.zeros_like(w).scatter_add_(0,label,v.square()))
        return ids,label,w,norms

    def lambda_max(self,groups=None,weights=None):
        _,_,w,norms=self._group_ops(groups,weights)
        _,g=self.smooth(np.zeros(self.k))
        return float((norms(g)/w).max())

    @torch.no_grad()
    def fit(self,*,alpha=0.,groups=None,weights=None,l2=0.,x0=None,max_iter=5000,tol=1e-7,record_history=False,kkt_every=10,progress=None):
        if kkt_every<1: raise ValueError("kkt_every must be positive")
        if not np.isfinite([alpha,l2,tol]).all() or min(alpha,l2)<0 or tol<=0 or max_iter<1: raise ValueError('Invalid optimization settings')
        ids,label,w,norms=self._group_ops(groups,weights); a=alpha*w
        x=self.tensor(np.zeros(self.k) if x0 is None else x0).clone()
        if x.shape!=(self.k,) or not bool(torch.isfinite(x).all()): raise ValueError('Invalid initial vector')
        def residual(v,g):
            n=norms(v); nz=n>0
            safe=torch.where(nz,n,torch.ones_like(n))
            r=norms(g+(a/safe*nz)[label]*v)
            return float(torch.where(nz,r,torch.clamp(r-a,min=0)).max())
        def pen(v): return a.dot(norms(v))
        if alpha==0:
            # SciPy controls the small parameter vector; all expensive reductions on device.
            last=[None,None,None]
            def fun(v):
                f,g=self.smooth(v,l2)
                if record_history or progress: last[:]=[v.copy(),float(f),g]
                return float(f),g.cpu().numpy()
            history=[]; khistory=[]; last_report=time.monotonic(); count=0
            def callback(v):
                nonlocal last_report,count
                count+=1
                if progress and time.monotonic()-last_report>=5:
                    progress(count,float(last[1]) if last[1] is not None else float("nan"),float("nan")); last_report=time.monotonic()
                if not record_history: return
                if last[0] is not None and np.array_equal(v,last[0]):
                    f0,g0=last[1:]
                else: f0,g0=self.smooth(v,l2)
                history.append(float(f0)); khistory.append(residual(self.tensor(v),g0))
            if record_history: callback(x.cpu().numpy())
            res=minimize(fun,x.cpu().numpy(),callback=callback if record_history or progress else None,jac=True,method='L-BFGS-B',options={'gtol':tol/max(1,self.k**.5),'ftol':1e-15,'maxiter':max_iter})
            x=self.tensor(res.x); f,g=self.smooth(x,l2); r=residual(x,g); nit=res.nit
        else:
            L=self._step or 1.; y=x.clone(); momentum=1.; f,g=self.smooth(x,l2); obj=float(f+pen(x)); history=[obj]; nit=0; r=residual(x,g); khistory=[r]
            last_report=time.monotonic()
            while r>tol and nit<max_iter:
                L=max(L/1.2,1e-12)
                for attempt in range(2):
                    fy,gy=self.smooth(y,l2)
                    for _ in range(100):
                        v=y-gy/L; n=norms(v)
                        scale=torch.clamp(1-a/(L*torch.clamp(n,min=torch.finfo(v.dtype).tiny)),min=0)
                        z=v*scale[label]; diff=z-y
                        fz,_=self.smooth(z,l2,gradient=False)
                        if float(fz)<=float(fy+gy.dot(diff)+L/2*diff.dot(diff))+1e-14*max(1.,abs(float(fy))): break
                        L*=2
                    else: raise RuntimeError('Backtracking failed')
                    oz=float(fz+pen(z))
                    if oz<=obj+1e-14*max(1.,abs(obj)): break
                    y=x.clone(); momentum=1.
                else: break
                new=(1+np.sqrt(1+4*momentum**2))/2
                y=z+(momentum-1)/new*(z-x); x=z; momentum=new; obj=oz; nit+=1; history.append(obj)
                checked=nit%kkt_every==0 or nit==max_iter or float(torch.linalg.vector_norm(diff))<=tol/max(L,1.)
                if checked:
                    f,g=self.smooth(x,l2); r=residual(x,g)
                khistory.append(r if checked else np.nan)
                if progress and time.monotonic()-last_report>=5:
                    progress(nit,obj,r); last_report=time.monotonic()
            self._step=L
            # Always certify the final iterate, including a failed restart.
            f,g=self.smooth(x,l2); r=residual(x,g); khistory[-1]=r
        return OptimizeResult(x=x.cpu().numpy(),fun=float(f+pen(x)),jac=g.cpu().numpy(),nit=nit,success=r<=tol,kkt_residual=r,message='KKT tolerance reached' if r<=tol else 'KKT tolerance not reached',active_groups=ids[(norms(x)>0).cpu().numpy()],objective_history=np.array(history),kkt_history=np.array(khistory))

    def restrict(self, columns):
        """Return a full-pair operator on selected coefficient columns only."""
        return RestrictedTorchDesign(self, columns)


class RestrictedTorchDesign(TorchDesign):
    """Reuse pair enumeration and observations; allocate only selected columns
    for built-in bilinear features. Arbitrary h uses a full temporary chunk.
    """
    def __init__(self, parent, columns):
        cols = np.asarray(columns)
        if (cols.ndim != 1 or not np.issubdtype(cols.dtype, np.integer)
                or np.any(cols < 0) or np.any(cols >= parent.k)
                or len(np.unique(cols)) != len(cols)):
            raise ValueError('Invalid or duplicated column indices')
        self.parent = parent
        self._dense=None; self._step=None; self.progress=parent.progress; self.design_mode=parent.design_mode
        self.columns = cols.copy()
        self.device, self.chunk_size = parent.device, parent.chunk_size
        self.N, self.B, self.d = parent.N, parent.B, parent.d
        self.k = len(cols)
        self.shape = (self.B, self.k)
        self.indices = torch.as_tensor(self.columns, dtype=torch.long, device=self.device)
        self.blocks = []
        if parent._dense is not None:
            # Refit repeatedly on a smaller contiguous matrix, only if affordable.
            size=self.B*self.k*8
            free=torch.cuda.mem_get_info(self.device)[0] if self.device.type=='cuda' else 0
            if parent._dense.device==self.device and (self.device.type=='cpu' and size<=128*1024**2 or self.device.type=='cuda' and size<=free*.2):
                try: self._dense=parent._dense.index_select(1,self.indices)
                except (torch.OutOfMemoryError,MemoryError): pass
        if parent.phase or parent.pac:
            p=parent.x.shape[1]//2 if parent.pac else parent.x.shape[1]
            lag,target,source,component=np.unravel_index(cols,(self.d,p,p,2))
            for l in np.unique(lag):
                loc=np.flatnonzero(lag==l)
                self.blocks.append((int(l)+1,*[torch.as_tensor(v,dtype=torch.long,device=self.device) for v in (loc,target[loc],source[loc],component[loc])]))
        elif parent.special:
            p, c = parent.u.shape[1:]
            lag, target, source, a, b = np.unravel_index(cols, (self.d,p,p,c,c))
            for l in np.unique(lag):
                loc = np.flatnonzero(lag == l)
                self.blocks.append((int(l)+1, *[torch.as_tensor(v, dtype=torch.long, device=self.device)
                    for v in (loc,target[loc],source[loc],a[loc],b[loc])]))

    def pairs(self):
        yield from self.parent.pairs()

    def chunks(self):
        start=0
        for i,j in self.pairs():
            if self._dense is not None or self.parent._dense is not None:
                D=(self._dense[start:start+len(i)] if self._dense is not None else self.parent._dense[start:start+len(i)].index_select(1,self.indices.to(self.parent._dense.device))).to(self.device)
                start+=len(i)
                yield i,j,D
                continue
            if not self.k:
                yield i,j,torch.empty((len(i),0),dtype=torch.float64,device=self.device)
                continue
            if self.parent.pac:
                yield i,j,self.parent._pac_features(i+self.d,j+self.d,self.blocks)
                continue
            if self.parent.phase:
                yield i,j,self.parent._phase_features(i+self.d,j+self.d,self.blocks)
                continue
            if not self.parent.special:
                yield i,j,self.parent._features(i,j).index_select(1,self.indices)
                continue
            u=self.parent.u; a=i+self.d; b=j+self.d
            def swap(t): return torch.where(t==a,b,torch.where(t==b,a,t))
            out=u.new_zeros((len(i),self.k))
            for lag,loc,target,source,c1,c2 in self.blocks:
                block=u.new_zeros((len(i),len(loc)))
                times=(a,b,a+lag,b+lag)
                for q,t in enumerate(times):
                    valid=torch.ones_like(t,dtype=torch.bool)
                    for old in times[:q]: valid &= t!=old
                    v=u[t[:,None],target,c1]*u[(t-lag)[:,None],source,c2]
                    w=u[swap(t)[:,None],target,c1]*u[swap(t-lag)[:,None],source,c2]
                    block+=(v-w)*valid[:,None]
                out[:,loc]=block
            yield i,j,out

    def restrict(self, columns):
        cols=np.asarray(columns)
        if cols.ndim!=1 or not np.issubdtype(cols.dtype,np.integer) or np.any(cols<0) or np.any(cols>=self.k):
            raise ValueError('Invalid column indices')
        return RestrictedTorchDesign(self.parent,self.columns[cols])
