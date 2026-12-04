"""Known five-node phase graph benchmark. Sparse options follow --."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from mimm.simulation import generate_5d_phase_timeseries_data, phase_benchmark_graph
from .kuramoto_sparse import evaluate


def truth(graph, offsets, kappa_noise, root_kappa, noisy_fraction):
    """Structural support and exact transition coefficients where available."""
    A = np.zeros((5,5),dtype=np.uint8)
    counts = np.zeros(5,dtype=int)
    for j,i in graph:
        A[i,j] = 1; counts[i]+=1
    for i in range(5):
        if counts[i]==0 and root_kappa>0: A[i,i]=1
    theta = None
    if noisy_fraction==0 and np.all(counts<=1):
        theta=np.zeros((5,5,2))
        for (j,i),offset in zip(graph,offsets): theta[i,j]=kappa_noise*np.array([np.cos(offset),np.sin(offset)])
        for i in range(5):
            if counts[i]==0: theta[i,i,0]=root_kappa
    # A zero concentration removes the dependence for single-parent transitions.
    return A,theta


def metrics(A,pred):
    out=evaluate(A,pred)
    out['exact_off_diagonal']=out['fp']==0 and out['fn']==0
    out['exact_including_self']=bool(np.array_equal(A!=0,pred!=0))
    out['selected_self_edges']=np.flatnonzero(np.diag(pred)).tolist()
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n-steps',type=int,default=1500)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--burn-in',type=int,default=100)
    p.add_argument('--kappa-init',type=float,default=.2)
    p.add_argument('--kappa-noise',type=float,default=8.)
    p.add_argument('--kappa-noisy',type=float,default=.5)
    p.add_argument('--noisy-fraction',type=float,default=.05)
    p.add_argument('--self-kappa',type=float,default=20.)
    p.add_argument('--root-kappa',type=float,default=.2)
    p.add_argument('--graph',type=json.loads,help='JSON list of [source,target] edges')
    p.add_argument('--offsets',type=json.loads,help='JSON list of offsets in radians')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--simulate-only',action='store_true')
    p.add_argument('sparse_args',nargs=argparse.REMAINDER)
    a=p.parse_args(); out=a.output
    extra=a.sparse_args[1:] if a.sparse_args[:1]==['--'] else a.sparse_args
    if any(v.split('=')[0] in ('--data','--output','--features','--order') for v in extra): p.error('data/output/features/order fixed by benchmark')
    if a.n_steps<4 or a.burn_in<0 or a.kappa_noise<=0 or (a.noisy_fraction==1 and a.kappa_noisy<=0): p.error('Invalid benchmark settings: require nonzero parent signal')
    graph,offsets=phase_benchmark_graph(a.graph,a.offsets)
    X=generate_5d_phase_timeseries_data(a.n_steps+a.burn_in,a.kappa_init,offsets,a.kappa_noise,a.kappa_noisy,a.noisy_fraction,graph,a.seed,a.self_kappa,a.root_kappa)[a.burn_in:]
    A,theta=truth(graph,offsets,a.kappa_noise,a.root_kappa,a.noisy_fraction)
    config={k:v for k,v in vars(a).items() if k not in ('output','sparse_args','simulate_only','graph','offsets')}
    config.update(graph=[list(e) for e in graph],offsets=offsets.tolist(),order=1,exact_transition_coefficients=theta is not None)
    resume='--resume' in extra
    if resume:
        if json.loads((out/'simulation_config.json').read_text())!=config or not np.array_equal(np.load(out/'phase_data.npy'),X): p.error('Simulation differs from original run')
    else:
        if out.exists() and any(out.iterdir()): p.error('Output must be empty')
        out.mkdir(parents=True,exist_ok=True)
        np.save(out/'phase_data.npy',X); np.save(out/'adjacency_true.npy',A)
        if theta is not None: np.save(out/'theta_true.npy',theta[None])
        (out/'simulation_config.json').write_text(json.dumps(config,indent=2))
    if a.simulate_only: return
    subprocess.run([sys.executable,'-m','experiments.sparse_plic','--data',str(out/'phase_data.npy'),'--output',str(out/'fit'),'--features','phase-difference','--order','1',*extra],check=True)
    with np.load(out/'fit'/'best_model.npz') as fit:
        adj=fit['adjacency']; W=fit['weights']; Wr=fit['weights_refit']; coef=fit['theta_refit']
    report=metrics(A,adj)
    if theta is not None:
        target=np.zeros_like(coef); target[0]=theta
        report['refit_rmse']=float(np.sqrt(np.mean((coef-target)**2)))
    rows=[]
    if (out/'fit'/'path.csv').exists():
        with (out/'fit'/'path.csv').open() as f:
            for row in csv.DictReader(f):
                if row['status']!='ok': continue
                pred=np.zeros(25,dtype=np.uint8); pred[np.asarray(json.loads(row['active_groups']),dtype=int)%25]=1
                rows.append(dict(index=int(row['index']),alpha=float(row['alpha']),plic=float(row['plic_nw']),**metrics(A,pred.reshape(5,5))))
        if rows:
            with (out/'recovery_path.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            report['any_exact_off_diagonal']=any(r['exact_off_diagonal'] for r in rows)
            report['best_path_f1']=max((r['f1'] for r in rows if r['f1'] is not None),default=None)
    (out/'recovery.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
    if '--save-figures' in extra:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from .reporting import alpha_axis
        fig,axs=plt.subplots(1,3 if rows else 2,figsize=(12 if rows else 8,4),layout='constrained')
        for ax,m,title in zip(axs[:2],[A,adj],['True support','PLIC-selected support']):
            ax.imshow(m,vmin=0,vmax=1); ax.set(title=title,xlabel='Source',ylabel='Target',xticks=range(5),yticks=range(5))
        if rows:
            summary=json.loads((out/'fit'/'summary.json').read_text())
            ax=axs[2]; x=alpha_axis(ax,[r['alpha'] for r in rows],summary['alpha_max']); ax.plot(x,[r['f1'] if r['f1'] is not None else np.nan for r in rows],marker='o'); ax.set(ylabel='Off-diagonal F1',title='Recovery path',ylim=(-.05,1.05))
            best=next((i for i,r in enumerate(rows) if r['index']==summary['best_index']),None)
            if best is not None: ax.axvline(x[best],linestyle='--',color='0.4')
        fig.savefig(out/'support_comparison.png',dpi=150); plt.close(fig)
        (out/'recovery_path.png').unlink(missing_ok=True)

if __name__=='__main__': main()
