"""Recompute exact Bartlett HAC/PLIC from saved full statistics; no original data needed."""
import argparse,csv
from pathlib import Path
import numpy as np
from mimm.criteria import _finish_plic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--statistics',type=Path,required=True,help='One NPZ file or directory of per-support/per-replicate NPZ files')
    p.add_argument('--bandwidths',default='0,2,4,6,10,15,20,30,50')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); qs=list(dict.fromkeys(map(int,args.bandwidths.split(','))))
    if not qs or min(qs)<0: p.error('Invalid bandwidths')
    paths=sorted(args.statistics.glob('*.npz')) if args.statistics.is_dir() else [args.statistics]
    if not paths: p.error('No saved statistics found')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['statistics_file','bandwidth','bias_nw','bias_iid','plic_nw','plic_iid']); w.writeheader()
        for path in paths:
            with np.load(path,allow_pickle=False) as z:
                n=int(z['N']); b=int(z['B']); ridge=z['ridge_diagonal'] if 'ridge_diagonal' in z else z['ridge']
                for q in qs:
                    if q>=n: continue
                    if 'trial_endpoint_counts' in z and len(z['trial_endpoint_counts'])>1:
                        from experiments.multitrial_mimm import provisional_plic
                        import warnings
                        warnings.warn('Multi-trial PLIC is provisional; mathematical justification is not established.',RuntimeWarning)
                        lengths=z['trial_endpoint_counts']
                        if q>=min(lengths): continue
                        blocks=np.split(z['phi'],np.cumsum(lengths)[:-1])
                        c=provisional_plic(float(z['loglik']),z['J'],blocks,ridge=ridge,bandwidth=q,compute_politis=False)
                    else:
                        c=_finish_plic(float(z['loglik']),z['J'],z['phi'],b,n,ridge,q,compute_politis=False)
                    w.writerow(dict(statistics_file=path.name,bandwidth=q,**{k:c[k] for k in ('bias_nw','bias_iid','plic_nw','plic_iid')}))
    print(args.output)

if __name__=='__main__': main()
