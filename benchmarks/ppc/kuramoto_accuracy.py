"""Accuracy-only Kuramoto replication: temporary fits, permanent metric CSVs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time

import numpy as np

METHODS = ('plv', 'pli', 'fourier_var', 'phase_dynamics', 'artg_dense',
           'artg_sparse', 'artg_dense_te', 'mimm')
SPARSE = {'mimm', 'fourier_var', 'phase_dynamics', 'artg_sparse'}
DENSE = {'artg_dense', 'artg_dense_te'}
METRICS = ('precision', 'recall', 'f1', 'hamming', 'specificity')


def metrics(A, truth, skeleton=False):
    A, truth = np.asarray(A, bool), np.asarray(truth, bool)
    if A.shape != truth.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError('Invalid adjacency shape')
    if skeleton:
        A, truth = A | A.T, truth | truth.T
        mask = np.triu(np.ones(A.shape, bool), 1)
    else:
        mask = ~np.eye(len(A), dtype=bool)
    a, t = A[mask], truth[mask]
    tp, fp, fn, tn = map(int, ((a&t).sum(), (a&~t).sum(), (~a&t).sum(), (~a&~t).sum()))
    ratio = lambda x, y: x/y if y else 0.
    return dict(precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn), hamming=fp+fn,
                specificity=ratio(tn,tn+fp), tp=tp, fp=fp, fn=fn, tn=tn,
                n_true=tp+fn, n_selected=tp+fp)


def evaluate(out, method, truth):
    from experiments.network_support import lag_support
    with np.load(out/'best_model.npz', allow_pickle=False) as z:
        A = z['adjacency'].copy()
        W = z['weights'].copy() if method in DENSE else None
    if not np.isin(A,[0,1]).all():
        raise ValueError('Nonbinary selected adjacency')
    result = {}
    directed = method not in ('plv','pli')
    modes = ('directed','skeleton') if directed else ('skeleton',)
    for mode in modes:
        result.update({f'{mode}_{k}':v for k,v in metrics(A,truth,mode=='skeleton').items()})
    candidates = []
    if method in SPARSE:
        with (out/'path.csv').open(newline='') as f:
            records = list(csv.DictReader(f))
        cfg = json.loads((out/'config.json').read_text())
        order, group_mode = int(cfg.get('order',1)), cfg.get('group_mode','edge')
        with np.load(out/'path.npz',allow_pickle=False) as z:
            valid = z['valid'].astype(bool)
            if len(valid)!=len(records) or not np.array_equal(valid,[r['status']=='ok' for r in records]):
                raise ValueError('Path status mismatch')
            lag_path = z['adjacency_lag_path'] if method!='mimm' else None
            if lag_path is not None and lag_path.shape!=(len(records),order,len(A),len(A)):
                raise ValueError('Path support shape mismatch')
            for i,r in enumerate(records):
                if not valid[i]: continue
                lag = lag_support(json.loads(r['active_groups']),len(A),order,group_mode) if lag_path is None else lag_path[i]
                candidates.append((i,float(r['alpha']),lag.any(axis=0)))
        result.update(n_candidates=len(records),n_valid_candidates=int(valid.sum()),oracle_kind='lambda')
    elif method in DENSE:
        if W.shape!=A.shape or not np.isfinite(W).all():
            raise ValueError('Invalid dense weights')
        # At strict >, zero and every distinct positive off-diagonal weight
        # enumerate every distinct support accessible with a nonnegative cutoff.
        off = ~np.eye(len(W),dtype=bool)
        cuts = np.unique(np.r_[0., W[off & (W>0)]])
        candidates = [(i,float(t),W>t) for i,t in enumerate(cuts)]
        result.update(n_candidates=len(candidates),n_valid_candidates=len(candidates),oracle_kind='threshold')
    # PLV/PLI are evaluated by their prespecified Holm test only.
    for mode in modes:
        if candidates:
            # On ties choose the earlier path index (larger lambda), or larger threshold.
            i,v,f = max(((i,v,metrics(b,truth,mode=='skeleton')['f1']) for i,v,b in candidates),
                        key=lambda r:(r[2],r[1]))
            result.update({f'{mode}_oracle_f1':f,f'{mode}_oracle_index':i,
                           f'{mode}_oracle_value':v,
                           f'{mode}_oracle_gap':f-result[f'{mode}_f1']})
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def summarize(rows, methods, n_expected):
    summary=[]
    for m in methods:
        all_rows=[r for r in rows if r['method']==m]
        good=[r for r in all_rows if r['status']=='ok']
        row=dict(method=m,n_expected=n_expected,n_attempted=len(all_rows),n_ok=len(good),n_failed=len(all_rows)-len(good))
        for mode in ('directed','skeleton'):
            for metric in (*METRICS,'oracle_f1','oracle_gap'):
                key=f'{mode}_{metric}'
                v=np.array([r[key] for r in good if key in r],float)
                row[key+'_mean']=float(v.mean()) if len(v) else None
                row[key+'_sd']=float(v.std(ddof=1)) if len(v)>1 else None
                row[key+'_count']=len(v)
        summary.append(row)
    return summary


def write_config(path, cfg):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(cfg, indent=2) + '\n')
    tmp.replace(path)


def print_summary(summary):
    def fmt(row, key):
        m, sd = row[key+'_mean'], row[key+'_sd']
        return 'N/A' if m is None else f'{m:.4f} ± {sd:.4f}' if sd is not None else f'{m:.4f}'
    print(f"{'method':<20} {'OK':>7} {'Directed F1':>18} {'Oracle directed':>18} {'Skeleton F1':>18} {'Oracle skeleton':>18}")
    for row in summary:
        print(f"{row['method']:<20} {str(row['n_ok'])+'/'+str(row['n_expected']):>7} " +
              ' '.join(f'{fmt(row, k):>18}' for k in ('directed_f1','directed_oracle_f1','skeleton_f1','skeleton_oracle_f1')))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('results/kuramoto_accuracy'))
    ap.add_argument('--n-seeds',type=int,default=30)
    ap.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    ap.add_argument('--artg-threshold',type=float,default=.5)
    ap.add_argument('--te-threshold',type=float,default=.01)
    a=ap.parse_args()
    if a.n_seeds<1 or len(set(a.methods))!=len(a.methods) or not np.isfinite([a.artg_threshold,a.te_threshold]).all() or min(a.artg_threshold,a.te_threshold)<0:
        ap.error('Invalid settings')
    root=Path(__file__).resolve().parents[2]
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): ap.error('Output directory must be empty; choose a new directory')
    from experiments.kuramoto_sparse import simulate
    cfg=dict(K=.9,stride=10,n_samples=2000,dt=.01,T=200.,nodes=5,directed=True,
             edge_probability=.2,noise_kappa=300.,seeds=list(range(a.n_seeds)),methods=a.methods,
             artg_threshold=a.artg_threshold,te_threshold=a.te_threshold,
             oracle='valid lambda supports or all distinct nonnegative off-diagonal cutoff supports',
             zero_division=0,sd_ddof=1,method_configs={})
    write_config(out/'config.json',cfg)
    rows=[]; seen=set(); total=a.n_seeds*len(a.methods)
    for seed in range(a.n_seeds):
        x,K,_,_=simulate(5,seed,True,200.,2,.01,.2,300.)
        truth=K!=0; x=x[::10]
        if x.shape!=(2000,5): raise ValueError(f'Unexpected data shape: {x.shape}')
        key=truth.tobytes()
        if key in seen: raise ValueError(f'Seed {seed} duplicates a previous graph; results so far are preserved')
        seen.add(key)
        with tempfile.TemporaryDirectory(prefix='kuramoto_accuracy_') as tmp:
            tmp=Path(tmp); data=tmp/'data.npy'; np.save(data,x)
            for method in a.methods:
                start=time.monotonic()
                print(f'[{len(rows)+1}/{total}] seed={seed} method={method}',flush=True)
                fit=tmp/method
                env=os.environ.copy()
                for k in ('ARTG_THRESHOLD','TE_THRESHOLD','TEST_DATA','TE_GAP','ARTG_FORM','DEVICE','DEVICES','GROUP_MODE','GROUP_WEIGHTS','GROUP_WEIGHT','ORDER','FEATURES','PAC_PHASE_DIFFERENCE','TARGET_MULTIPLIER','SOURCE_MULTIPLIER','SEED'):
                    env.pop(k,None)
                env.update(PYTHON=sys.executable,OUTPUT=str(fit),SAVE_FIGURES='0',SAVE_LEVEL='standard',CHECKPOINT_EVERY='0',ORDER='1',PYTHONUNBUFFERED='1')
                # Use the package GPU defaults unless explicitly overridden by this experiment.
                devices=os.environ.get('DEVICES')
                if devices and (method=='mimm' or method.startswith('artg_')): env['DEVICES']=devices
                if method=='mimm':
                    env['FEATURES']='phase-difference'; script='scripts/run_sparse.sh'
                else:
                    env.update(METHOD=method,ARTG_FORM='difference'); script='benchmarks/ppc/run_ppc.sh'
                    if method=='artg_dense': env['ARTG_THRESHOLD']=str(a.artg_threshold)
                    if method=='artg_dense_te': env['TE_THRESHOLD']=str(a.te_threshold)
                row=dict(seed=seed,method=method,graph_id=hashlib.sha256(key).hexdigest(),n_true_directed=int((truth&~np.eye(len(K),dtype=bool)).sum()))
                try:
                    subprocess.run(['bash',script,str(data)],cwd=root,env=env,check=True)
                    row.update(evaluate(fit,method,truth))
                    if method not in cfg['method_configs']:
                        actual=json.loads((fit/'config.json').read_text())
                        for k in ('data','output','data_sha256','test_data','test_data_sha256'):
                            actual.pop(k,None)
                        cfg['method_configs'][method]=actual
                        write_config(out/'config.json',cfg)
                    row['status']='ok'
                except (subprocess.CalledProcessError,OSError,ValueError,KeyError) as e:
                    row.update(status='failed',error=str(e)); print(f'FAILED: {e}',file=sys.stderr,flush=True)
                row['seconds']=time.monotonic()-start; rows.append(row)
                write_csv(out/'per_seed.csv',rows)
                write_csv(out/'summary.csv',summarize(rows,a.methods,a.n_seeds))
                # Remove this method's intermediate coefficients and path immediately.
                if fit.exists(): shutil.rmtree(fit)
    print_summary(summarize(rows,a.methods,a.n_seeds))
    print(f'Unique graphs: {len(seen)}/{a.n_seeds}; summaries: {out}',flush=True)
    if any(r['status']!='ok' for r in rows): raise SystemExit(1)


if __name__=='__main__': main()
