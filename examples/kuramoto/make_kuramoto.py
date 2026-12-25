import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from examples.common import save_data
from experiments.kuramoto_sparse import simulate, NOISE_CORRELATION

def main():
    p=argparse.ArgumentParser(); p.add_argument('--nodes',type=int,default=5); p.add_argument('--seed',type=int,default=42); p.add_argument('--directed',action='store_true'); p.add_argument('--T',type=float,default=250); p.add_argument('--dt',type=float,default=.01); p.add_argument('--base-k',type=float,default=5.); p.add_argument('--edge-probability',type=float,default=.2); p.add_argument('--noise-sigma',type=float,default=2.0); p.add_argument('--omega-mean',type=float,default=2*np.pi); p.add_argument('--omega-sd',type=float,default=1.); p.add_argument('--burn-in',type=int,default=5000); p.add_argument('--stride',type=int,default=10); p.add_argument('--output',type=Path,default=Path('data.npy')); p.add_argument('--noise-correlation',type=float,default=NOISE_CORRELATION); a=p.parse_args()
    if a.burn_in<0 or a.stride<1: p.error('Invalid burn-in or stride')
    x,K,omega,_=simulate(a.nodes,a.seed,a.directed,a.T,a.base_k,a.dt,a.edge_probability,a.noise_sigma,a.omega_mean,a.omega_sd,burn_in=a.burn_in,noise_correlation=a.noise_correlation); x=x[::a.stride]
    if len(x)<4: p.error('Too few observations')
    # Use the same naming convention as save_data for nonstandard output names.
    prefix='' if a.output.name=='data.npy' else a.output.stem+'_'
    k_name=prefix+'K_true.npy'; omega_name=prefix+'omega_true.npy'
    save_data(x,dict(dataset='kuramoto',simulator='euler_maruyama',coupling_normalization='none',features='phase-difference',sampling_interval=a.dt*a.stride,channel_names=[str(i) for i in range(a.nodes)],K_true=k_name,omega_true=omega_name,matrix_orientation='target x source',**vars(a)),(K!=0).astype(int),a.output)
    np.save(a.output.parent/k_name,K)
    np.save(a.output.parent/omega_name,omega)
    save_truth_figures(a.output.parent/'figures',K,prefix)


def save_truth_figures(folder,K,prefix=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    ticks=np.arange(len(K)); labels=ticks+1
    for name,matrix,title,vmax in [('true_graph',K!=0,'True adjacency',1),('K_true',K,'True coupling matrix',float(K.max()) or 1.)]:
        fig,ax=plt.subplots(figsize=(5,4.5),layout='constrained')
        im=ax.imshow(matrix,vmin=0,vmax=vmax)
        ax.set(title=title,xlabel='Source',ylabel='Target',xticks=ticks,yticks=ticks,xticklabels=labels,yticklabels=labels)
        fig.colorbar(im,ax=ax)
        fig.savefig(folder/(prefix+name+'.png'),dpi=160); plt.close(fig)

if __name__=='__main__': main()
