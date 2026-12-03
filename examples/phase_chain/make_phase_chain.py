import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from examples.common import save_data
from mimm.simulation import generate_5d_phase_timeseries_data, phase_benchmark_graph
from experiments.phase_chain_sparse import truth

def main():
    p=argparse.ArgumentParser(); p.add_argument('--n-steps',type=int,default=1500); p.add_argument('--seed',type=int,default=42); p.add_argument('--burn-in',type=int,default=100); p.add_argument('--kappa-noise',type=float,default=8); p.add_argument('--noisy-fraction',type=float,default=0); p.add_argument('--output',type=Path,default=Path('data.npy')); a=p.parse_args()
    if a.n_steps<4 or a.burn_in<0: p.error('Invalid length or burn-in')
    graph,offsets=phase_benchmark_graph(None,None)
    x=generate_5d_phase_timeseries_data(a.n_steps+a.burn_in,.2,offsets,a.kappa_noise,.5,a.noisy_fraction,graph,a.seed,20,.2)[a.burn_in:]
    A,_=truth(graph,offsets,a.kappa_noise,.2,a.noisy_fraction)
    save_data(x,dict(dataset='phase_chain',features='phase-difference',channel_names=[str(i) for i in range(5)],**vars(a)),A,a.output)
if __name__=='__main__': main()
