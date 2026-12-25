"""Simulate noisy Kuramoto data, run sparse PLIC, evaluate directed off-diagonal support.
Pass sparse_plic options after --. The simulation and fitted model are distinct.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


NOISE_CORRELATION = 0.0


def simulate(N, seed=42, directed=False, T=250., base_k=5., dt=.01,
             edge_probability=.2, noise_sigma=2.0, omega_mean=2*np.pi, omega_sd=1., burn_in=5000, noise_correlation=NOISE_CORRELATION):
    """Euler–Maruyama for dtheta = (omega + K sin(delta theta)) dt + sigma dW.

    Brownian components have pairwise correlation noise_correlation.
    K is the effective target-by-source coupling matrix, base_k per edge.
    T is retained physical duration after burn_in additional steps; noise_sigma is diffusion amplitude, not step SD.
    """
    if (N < 2 or not np.isfinite([T, base_k, dt, edge_probability, noise_sigma,
                                  omega_mean, omega_sd]).all()
            or not 0 <= edge_probability <= 1 or min(T, dt) <= 0
            or min(base_k, noise_sigma, omega_sd) < 0):
        raise ValueError('Invalid simulation settings')
    if not 0 <= noise_correlation <= 1:
        raise ValueError('noise_correlation must be in [0,1]')
    if not isinstance(burn_in, (int, np.integer)) or burn_in < 0:
        raise ValueError("burn_in must be a nonnegative integer")
    steps = int(round(T / dt))
    if steps < 4 or not np.isclose(steps * dt, T, rtol=1e-12, atol=1e-12):
        raise ValueError('T must be an integer number of time steps (at least four)')
    graph_seed, dynamics_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(dynamics_seed)
    graph_rng = np.random.default_rng(graph_seed)
    K = np.zeros((N, N))
    for i in range(N):
        for j in range(N) if directed else range(i+1, N):
            if i != j and graph_rng.random() < edge_probability:
                K[j, i] = base_k
                if not directed:
                    K[i, j] = base_k
    theta = rng.uniform(0, 2*np.pi, N)
    omega = rng.normal(omega_mean, omega_sd, N)
    X = np.empty((steps, N))
    R = np.empty(steps)
    noise_scale = noise_sigma * np.sqrt(dt)
    independent_scale = np.sqrt(1 - noise_correlation)
    common_scale = np.sqrt(noise_correlation)
    for t in range(-burn_in, steps):
        theta = np.mod(theta, 2*np.pi)
        if t >= 0:
            X[t] = theta
            R[t] = abs(np.exp(1j*theta).mean())
        coupling = np.sum(K * np.sin(theta[None, :] - theta[:, None]), axis=1)
        noise = independent_scale * rng.standard_normal(N) + common_scale * rng.standard_normal()
        theta = theta + dt * (omega + coupling) + noise_scale * noise
    return X, K, omega, R


def evaluate(K,adj):
    from experiments.kuramoto_metrics import metrics
    result = metrics(adj, K)
    result['true_edges'] = result.pop('n_true')
    result['estimated_edges'] = result.pop('n_selected')
    result.pop('hamming')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nodes',type=int,default=5); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--directed',action='store_true'); p.add_argument('--T',type=float,default=250.)
    p.add_argument('--dt',type=float,default=.01); p.add_argument('--base-k',type=float,default=5.)
    p.add_argument('--edge-probability',type=float,default=.2); p.add_argument('--noise-sigma',type=float,default=2.0)
    p.add_argument('--noise-correlation',type=float,default=NOISE_CORRELATION)
    p.add_argument('--omega-mean',type=float,default=2*np.pi); p.add_argument('--omega-sd',type=float,default=1.)
    p.add_argument('--burn-in',type=int,default=5000,help='Additional initial integration steps discarded before T')
    p.add_argument('--stride',type=int,default=10); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--simulate-only',action='store_true'); p.add_argument('sparse_args',nargs=argparse.REMAINDER)
    a=p.parse_args(); out=a.output
    extra=a.sparse_args[1:] if a.sparse_args[:1]==['--'] else a.sparse_args
    resume='--resume' in extra
    if any(v.split('=')[0] in ('--data','--output','--features','--order') for v in extra): p.error('data/output/features/order are fixed by this experiment')
    if not resume and out.exists() and any(out.iterdir()): p.error('Output directory must be empty')
    if a.burn_in<0 or a.stride<1: p.error('Invalid burn-in or stride')
    X,K,omega,R=simulate(a.nodes,a.seed,a.directed,a.T,a.base_k,a.dt,a.edge_probability,a.noise_sigma,a.omega_mean,a.omega_sd,burn_in=a.burn_in,noise_correlation=a.noise_correlation)
    data=X[::a.stride]
    if len(data)<4: p.error('Too few observations after burn-in/stride')
    out.mkdir(parents=True,exist_ok=True)
    config={k:v for k,v in vars(a).items() if k not in ('output','sparse_args')}; config.update(simulator='euler_maruyama',coupling_normalization='none',noise_correlation=a.noise_correlation,n=len(data),sampling_interval=a.dt*a.stride,feature='cos/sin(current target - lagged source)',order=1)
    if resume:
        if json.loads((out/'simulation_config.json').read_text())!=config or not np.array_equal(np.load(out/'phase_data.npy'),data) or not np.array_equal(np.load(out/'K_true.npy'),K): p.error('Simulation settings or data differ from original run')
    else:
        np.save(out/'phase_data.npy',data); np.save(out/'K_true.npy',K)
        np.savez_compressed(out/'simulation.npz',theta=X,omega=omega,R=R,time=np.arange(len(X))*a.dt,K=K)
        (out/'simulation_config.json').write_text(json.dumps(config,indent=2))
    if a.simulate_only: return
    subprocess.run([sys.executable,'-m','experiments.sparse_plic','--data',str(out/'phase_data.npy'),'--output',str(out/'fit'),'--features','phase-difference','--order','1',*extra],check=True)
    with np.load(out/'fit'/'best_model.npz') as fit:
        adj=fit['adjacency']; W=fit['weights']; Wr=fit['weights_refit']
    metrics=evaluate(K,adj); metrics['self_edges_selected']=int(np.trace(adj)); metrics['comparison']='off-diagonal directed edges; self-lags excluded'
    (out/'recovery.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
    if (out/'fit'/'path.csv').is_file():
        rows=[]
        with (out/'fit'/'path.csv').open() as f:
            for row in csv.DictReader(f):
                if row['status']!='ok': continue
                pred=np.zeros(K.size,dtype=bool); pred[np.asarray(json.loads(row['active_groups']),dtype=int)%K.size]=True
                rows.append(dict(index=row['index'],alpha=row['alpha'],plic=row['plic_nw'],**evaluate(K,pred.reshape(K.shape))))
        if rows:
            with (out/'recovery_path.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if '--save-figures' in extra:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained')
        for ax,(name,m) in zip(axs.flat,[('True adjacency',K!=0),('Estimated adjacency',adj),('Group Lasso weights',W),('Refitted weights',Wr)]):
            im=ax.imshow(m,vmin=0,**({'vmax':1} if 'adjacency' in name else {})); fig.colorbar(im,ax=ax); ax.set(xlabel='Source',ylabel='Target',title=name)
        ax=axs.flat[4]; ax.plot(np.arange(len(R))*a.dt,R); ax.set(xlabel='Time',ylabel='Order parameter R',title='Synchronization'); axs.flat[5].axis('off')
        fig.savefig(out/'simulation_summary.png',dpi=150); plt.close(fig)
        for name in ('true_adjacency','estimated_adjacency','estimated_weights','estimated_weights_refit','order_parameter'):
            (out/(name+'.png')).unlink(missing_ok=True)

if __name__=='__main__': main()
