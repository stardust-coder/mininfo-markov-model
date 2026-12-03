import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from examples.common import save_data
from experiments.kuramoto_sparse import simulate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--nodes',type=int,default=5); p.add_argument('--seed',type=int,default=42); p.add_argument('--directed',action='store_true'); p.add_argument('--T',type=float,default=150); p.add_argument('--dt',type=float,default=.01); p.add_argument('--base-k',type=float,default=3); p.add_argument('--edge-probability',type=float,default=.2); p.add_argument('--noise-kappa',type=float,default=300); p.add_argument('--burn-in',type=int,default=0); p.add_argument('--stride',type=int,default=10); p.add_argument('--output',type=Path,default=Path('data.npy')); a=p.parse_args()
    if a.burn_in<0 or a.stride<1: p.error('Invalid burn-in or stride')
    x,K,_,_=simulate(a.nodes,a.seed,a.directed,a.T,a.base_k,a.dt,a.edge_probability,a.noise_kappa); x=x[a.burn_in::a.stride]
    if len(x)<4: p.error('Too few observations')
    save_data(x,dict(dataset='kuramoto',features='phase-difference',sampling_interval=a.dt*a.stride,channel_names=[str(i) for i in range(a.nodes)],**vars(a)),(K!=0).astype(int),a.output)
if __name__=='__main__': main()
