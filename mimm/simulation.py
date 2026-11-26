"""Discrete quadrature approximation to the first-order full PPC kernel."""
import numpy as np
from scipy.special import logsumexp

class PPCSampler:
    def __init__(self, theta, grid_size=512, mu=0., kappa=1., tol=1e-13):
        theta=np.asarray(theta,float)
        if theta.shape!=(4,) or not np.isfinite(theta).all() or grid_size<8: raise ValueError('Invalid PPC parameters/grid')
        self.grid=-np.pi+(np.arange(grid_size)+.5)*2*np.pi/grid_size
        u=np.stack((np.cos(self.grid),np.sin(self.grid)),axis=1)
        # row=previous, column=current; theta layout target then source
        A=u@theta.reshape(2,2).T@u.T
        lr=kappa*np.cos(self.grid-mu); lr-=logsumexp(lr); self.r=np.exp(lr)
        b=np.zeros(grid_size)
        for _ in range(10000):
            a=lr-logsumexp(A+b[None,:],axis=1)
            b=lr-logsumexp(A+a[:,None],axis=0)
            J=np.exp(A+a[:,None]+b[None,:])
            if np.max(np.abs(J.sum(1)-self.r)/self.r)<tol: break
        else: raise RuntimeError('Sinkhorn did not converge')
        self.P=J/J.sum(1,keepdims=True)
        self.stationary_error=float(np.max(np.abs(self.r@self.P-self.r)))
        self.cdf=np.cumsum(self.P,axis=1); self.cdf[:,-1]=1.
    def sample(self,n,rng):
        idx=np.empty(n,dtype=int); idx[0]=rng.choice(len(self.grid),p=self.r)
        for t,v in enumerate(rng.random(n-1),1): idx[t]=np.searchsorted(self.cdf[idx[t-1]],v,side='right')
        return self.grid[idx]


def generate_5d_phase_timeseries_data(n_steps=1500, kappa_init=.2, offsets=None,
        kappa_noise=8., kappa_noisy=.5, noisy_fraction=.05, graph=None,
        seed=None, self_kappa=20., root_kappa=.2):
    """Five-node lag-one phase benchmark, matching the supplied update rules.

    Edges are (source, target), zero based. Root updates overwrite the initial
    self update; every child is overwritten too. Thus self_kappa does not
    govern any retained transition, but its draws are retained for fidelity.
    """
    graph, offsets = phase_benchmark_graph(graph, offsets)
    if n_steps < 1 or not 0 <= noisy_fraction <= 1 or any(
        not np.isfinite(k) or k < 0 for k in
        (kappa_init,kappa_noise,kappa_noisy,self_kappa,root_kappa)):
        raise ValueError('Invalid simulation settings')
    rng = np.random.default_rng(seed)
    X = np.empty((n_steps,5)); X[0] = rng.vonmises(0,kappa_init,5)
    parents = [[] for _ in range(5)]
    for (source,target), offset in zip(graph,offsets):
        parents[target].append((source,offset))
    wrap = lambda x: (x+np.pi) % (2*np.pi)-np.pi
    for t in range(n_steps-1):
        X[t+1] = wrap(X[t]+rng.vonmises(0,self_kappa,5))
        for i, incoming in enumerate(parents):
            if not incoming:
                X[t+1,i] = wrap(X[t,i]+rng.vonmises(0,root_kappa))
        for i,incoming in enumerate(parents):
            if not incoming: continue
            angles = [X[t,j]+offset+rng.vonmises(0,kappa_noisy if rng.random()<noisy_fraction else kappa_noise) for j,offset in incoming]
            X[t+1,i] = wrap(angles[0]) if len(angles)==1 else np.angle(np.mean(np.exp(1j*np.asarray(angles))))
    return X


def phase_benchmark_graph(graph=None, offsets=None):
    if graph is None: graph = [(0,1),(1,2),(2,3),(3,4)]
    graph = [tuple(e) for e in graph]
    if any(len(e)!=2 or any(not isinstance(i,(int,np.integer)) or not 0<=i<5 for i in e) for e in graph) or len(set(graph))!=len(graph):
        raise ValueError('Expected distinct zero-based edges on five nodes')
    if offsets is None: offsets = [np.pi/4,-np.pi/6,np.pi/3,-np.pi/8]
    offsets = np.asarray(offsets,dtype=float)
    if offsets.shape!=(len(graph),) or not np.isfinite(offsets).all():
        raise ValueError('Provide one finite offset per edge')
    return graph,offsets
