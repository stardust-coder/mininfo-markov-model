"""Pool within-trial exchange designs without making cross-trial pairs.

The smooth objective retains the existing mean-over-pairs scale: it is the
sum of trial exchange losses divided by the total count of within-trial
pairs. PLIC below is an explicitly provisional independent-block extension
of the existing single-series criterion, not a theoretical result.
"""
import time
import warnings
import numpy as np
import torch
from mimm.torch_backend import TorchDesign
from experiments.trial_data import series


class PooledTorchDesign(TorchDesign):
    """Operator protocol for independently constructed per-trial designs.

    All inherited optimization routines consume chunks, and hence exactly
    the sum of the within-series log likelihoods. Endpoint offsets below
    index score rows only; they never index a concatenated time series.
    """
    def __init__(self, parts):
        self.parts = tuple(parts)
        if not self.parts:
            raise ValueError('No trial designs')
        first = self.parts[0]
        self.device, self.k, self.d = first.device, first.k, first.d
        if any((p.device,p.k,p.d)!=(self.device,self.k,self.d) for p in self.parts):
            raise ValueError('Incompatible trial designs')
        self.trial_endpoint_counts = tuple(int(p.N) for p in self.parts)
        self.N = sum(self.trial_endpoint_counts)
        self.B = sum(p.B for p in self.parts)
        self.shape = (self.B,self.k)
        self.progress = first.progress
        self.chunk_size = first.chunk_size
        self.design_mode = 'multi-trial/' + '+'.join(sorted(set(p.design_mode for p in self.parts)))
        # Do not allocate a second pooled copy of the cached pair matrix.
        self._dense = None
        self._step = None
        for name in ('p','model'):
            if hasattr(first,name): setattr(self,name,getattr(first,name))

    def pairs(self):
        offset=0
        for part in self.parts:
            for i,j in part.pairs(): yield i+offset,j+offset
            offset+=part.N

    def chunks(self):
        offset=0
        for part in self.parts:
            for i,j,D in part.chunks(): yield i+offset,j+offset,D
            offset+=part.N

    def _group_ops(self, groups, weights):
        # Experimental PAC allows zero nuisance-group weights; preserve
        # its group policy rather than replacing it with ordinary MIMM's.
        return self.parts[0]._group_ops(groups,weights)

    def restrict(self, columns):
        return PooledTorchDesign([p.restrict(columns) for p in self.parts])

    @torch.no_grad()
    def plic(self, theta, *, ridge=0., bandwidth=None, compute_politis=True):
        warnings.warn('Multi-trial PLIC is provisional; mathematical justification is not established.', RuntimeWarning, stacklevel=2)
        start=time.perf_counter()
        t=self.tensor(theta); J=t.new_zeros((self.k,self.k)); ll=t.new_zeros(())
        blocks=[]
        for part in self.parts:
            score=t.new_zeros((part.N,self.k))
            for i,j,D in part.chunks():
                z=D@t; v=torch.sigmoid(-z)
                ll-=torch.nn.functional.softplus(-z).sum()
                J+=D.T@((v*torch.sigmoid(z))[:,None]*D)
                s=v[:,None]*D
                score.index_add_(0,i,s); score.index_add_(0,j,s)
            blocks.append((score/(part.N-1)).cpu().numpy())
        J=J.cpu().numpy()/self.B; ll=float(ll)
        pair_seconds=time.perf_counter()-start
        return provisional_plic(ll,J,blocks,ridge=ridge,bandwidth=bandwidth,compute_politis=compute_politis,pair_seconds=pair_seconds)


def provisional_plic(ll,J,blocks,*,ridge=0.,bandwidth=None,compute_politis=True,pair_seconds=0.):
    """Independent-block sensitivity/variability plug-in; no between-trial HAC.

    With m_r exchange endpoints and B_r=m_r(m_r-1)/2, the original
    single-trial score covariance approximation for the *sum* of pair
    scores is B_r**2/m_r * I_r. Sum these block covariances and use the
    pooled sensitivity (sum_r B_r J_r). This reduces to the old PLIC for
    a single block. The multi-trial use is intentionally only provisional.
    """
    from mimm.criteria import _finish_plic
    from mimm.hac import politis_hac
    lengths=[len(b) for b in blocks]; N=sum(lengths)
    B=sum(m*(m-1)//2 for m in lengths); k=J.shape[0]
    shortest=min(lengths)
    q=max(1,min(int(np.floor(4*(shortest/100)**(2/9))),shortest-1)) if bandwidth is None else bandwidth
    if not isinstance(q,(int,np.integer)) or not 0<=q<shortest:
        raise ValueError('HAC bandwidth must be less than the shortest trial endpoint count')
    start=time.perf_counter(); V=np.zeros((k,k)); NW=V.copy(); P=V.copy()
    politis=[]
    for phi,m in zip(blocks,lengths):
        # Incident score = (m-1) * phi. The lag-zero uncentered
        # covariance preserves the old iid convention; HAC is centered
        # separately within each independent trial.
        scale=(m-1)**2
        V+=scale*(phi.T@phi)
        s=phi-phi.mean(axis=0); g=s.T@s
        for h in range(1,q+1):
            cross=s[h:].T@s[:-h]
            g+=(1-h/(q+1))*(cross+cross.T)
        NW+=scale*g
    # _finish_plic uses B/N * tr(J^-1 I). This normalization gives
    # exactly tr((B J)^-1 V) for the summed log likelihood.
    factor=N/B**2
    phi=np.concatenate(blocks,axis=0)
    cov=(factor*V,factor*NW)
    hac_seconds=time.perf_counter()-start
    result=_finish_plic(ll,J,phi,B,N,ridge,q,compute_politis=False,covariances=cov)
    result['plic_hac_seconds']+=hac_seconds
    result['plic_pair_seconds']=pair_seconds
    result['trial_endpoint_counts']=np.asarray(lengths,dtype=int)
    result['nw_rank_upper_bound']=min(k,N-len(lengths))
    if compute_politis:
        start=time.perf_counter()
        for phi_r,m in zip(blocks,lengths):
            ft=politis_hac(phi_r); politis.append(ft)
            Br=m*(m-1)//2
            P+=Br**2/m*ft['I_POLITIS']
        I=factor*P
        bias=float(B/N*np.trace(np.linalg.solve(result["sensitivity"],I))) if k else 0.
        result.update(I_POLITIS=I, bias_politis=bias, plic_politis=float(-2*ll+2*bias),
                      politis_bandwidth=np.maximum.reduce([ft['politis_bandwidth'] for ft in politis]),
                      politis_min_eigenvalue=min(ft['politis_min_eigenvalue'] for ft in politis),
                      politis_psd_clipped=any(ft['politis_psd_clipped'] for ft in politis),
                      politis_fallback_count=sum(ft['politis_fallback_count'] for ft in politis),
                      politis_computed=True,
                      plic_politis_seconds=time.perf_counter()-start)
    return result


def make_trial_design(x, h, order, **kwargs):
    """Keep the exact existing single-trial operator; pool only for N>1."""
    if np.ndim(x)==1: x=np.asarray(x)[:,None]
    x=series(x,2*order+2)
    if x.ndim==2:
        return TorchDesign(x,h,order,**kwargs)
    return pool_factory(x,lambda r: TorchDesign(r,h,order,**kwargs))


def pool_factory(x, factory):
    x=series(x)
    if x.ndim==2: return factory(x)
    return PooledTorchDesign([factory(r) for r in x])
