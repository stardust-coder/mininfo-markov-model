"""Compare sparse selection modes in fresh processes with identical CLI settings."""
import argparse,csv,json,subprocess,sys,time
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--devices',default='cpu,cpu')
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--modes',default='sequential,cold,block-warm,hybrid')
    args,extra=p.parse_known_args()
    if extra and extra[0]=='--': extra=extra[1:]
    modes=args.modes.split(',')
    if args.repeats<1 or any(m not in ('sequential','cold','block-warm','hybrid') for m in modes): p.error('Invalid modes/repeats')
    if any(v.split('=')[0] in ('--output','--devices','--device','--parallel-mode') for v in extra): p.error('Use benchmark options for output/devices/modes')
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()): p.error('Output directory must be empty')
    rows=[]
    for r in range(args.repeats):
        baseline=None
        for mode in modes:
            dest=args.output/f'{r:03d}_{mode}'
            cmd=[sys.executable,'-m','experiments.sparse_plic',*extra,'--output',str(dest),'--devices',args.devices,'--parallel-mode',mode]
            t=time.perf_counter(); subprocess.run(cmd,check=True); wall=time.perf_counter()-t
            timing=json.loads((dest/'timing.json').read_text()); summary=json.loads((dest/'summary.json').read_text())
            with np.load(dest/'best_model.npz') as z: best={k:z[k].copy() for k in z.files}
            with np.load(dest/'path.npz') as z: path={k:z[k].copy() for k in z.files}
            if baseline is None: baseline=(best,path)
            b,bp=baseline; common=path['valid'] & bp['valid']
            with (dest/'path.csv').open() as f: records=list(csv.DictReader(f))
            rows.append(dict(repeat=r,mode=mode,wall_seconds=wall,**{k:v for k,v in timing.items() if k not in ('mode','devices')},devices=','.join(timing['devices']),best_alpha=summary['best_alpha'],best_plic=summary['best_plic'],valid=summary['n_valid'],max_path_kkt=max((float(v['path_kkt']) for v in records if v.get('path_kkt')),default=float('nan')),same_best_support=bool(np.array_equal(best['adjacency'],b['adjacency'])),same_valid_mask=bool(np.array_equal(path['valid'],bp['valid'])),max_common_plic_delta=float(np.max(np.abs(path['plic_nw'][common]-bp['plic_nw'][common]))) if common.any() else None,best_refit_max_delta=float(np.max(np.abs(best['theta_refit']-b['theta_refit'])))))
            with (args.output/'benchmark.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__': main()
