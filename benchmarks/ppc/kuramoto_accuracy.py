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
from scipy.stats import rankdata
from benchmarks.surrogates import CORRECTIONS

METHODS = ('plv', 'pli', 'fourier_var', 'phase_dynamics', 'artg_dense',
           'artg_sparse', 'artg_dense_te', 'mimm')
ALL_METHODS = METHODS + ('mimm_dense', 'mimm_sparse', 'artg_sparse_te', 'phase_te')
SPARSE = {'mimm', 'mimm_sparse', 'fourier_var', 'phase_dynamics', 'artg_sparse'}
DENSE = {'artg_dense', 'artg_dense_te', 'artg_sparse_te', 'mimm_dense'}
METRICS = ('precision', 'recall', 'f1', 'hamming', 'specificity')


from experiments.kuramoto_metrics import metrics


def ranking_metrics(W, truth, skeleton=False):
    W, truth = np.asarray(W,float), np.asarray(truth,bool)
    if W.shape != truth.shape: raise ValueError('Invalid weight shape')
    if skeleton:
        W, truth = np.maximum(W,W.T), truth|truth.T
        mask=np.triu(np.ones(W.shape,bool),1)
    else:
        mask=~np.eye(len(W),dtype=bool)
    w,t=W[mask],truth[mask]
    if not np.isfinite(w).all(): return {}
    pos=int(t.sum()); neg=len(t)-pos
    if not pos: return {}
    ranks=rankdata(w)
    result={}
    if neg: result['auroc']=float((ranks[t].sum()-pos*(pos+1)/2)/(pos*neg))
    order=np.argsort(-w); y=t[order]; scores=w[order]
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(w)-1]
    tp=np.cumsum(y)[ends]
    result['auprc']=float(np.sum(np.diff(np.r_[0,tp])/pos*tp/(ends+1)))
    return result


def evaluate(out, method, truth):
    from experiments.network_support import lag_support
    with np.load(out/'best_model.npz', allow_pickle=False) as z:
        A = z['adjacency'].copy()
        W = z['weights'].copy() if 'weights' in z else None
    if not np.isin(A,[0,1]).all():
        raise ValueError('Nonbinary selected adjacency')
    result = {}
    directed = method not in ('plv','pli')
    modes = ('directed','skeleton') if directed else ('skeleton',)
    for mode in modes:
        result.update({f'{mode}_{k}':v for k,v in metrics(A,truth,mode=='skeleton').items()})
    if W is not None:
        for mode in modes:
            result.update({f'{mode}_{k}':v for k,v in ranking_metrics(W,truth,mode=='skeleton').items()})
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
            lag_path = z['adjacency_lag_path'] if method not in ('mimm','mimm_sparse') else None
            if lag_path is not None and lag_path.shape!=(len(records),order,len(A),len(A)):
                raise ValueError('Path support shape mismatch')
            for i,r in enumerate(records):
                if not valid[i]: continue
                lag = lag_support(json.loads(r['active_groups']),len(A),order,group_mode) if lag_path is None else lag_path[i]
                candidates.append((i,float(r['alpha']),lag.any(axis=0)))
        result.update(n_candidates=len(records),n_valid_candidates=int(valid.sum()),oracle_kind='lambda')
    elif method in DENSE or (method in ('plv','pli','phase_te') and W is not None):
        if W.shape!=A.shape or not np.isfinite(W).all():
            raise ValueError('Invalid dense weights')
        # At strict >, zero and every distinct positive off-diagonal weight
        # enumerate every distinct support accessible with a nonnegative cutoff.
        off = ~np.eye(len(W),dtype=bool)
        cuts = np.unique(np.r_[0., W[off & (W>0)]])
        if method not in DENSE: cuts = np.r_[np.nextafter(0.,-1.), cuts]
        candidates = [(i,float(t),W>t) for i,t in enumerate(cuts)]
        result.update(n_candidates=len(candidates),n_valid_candidates=len(candidates),oracle_kind='threshold')
    # Marginal methods use all weight cutoffs for the oracle, not adjusted p-values.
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
            for metric in (*METRICS,'oracle_f1','oracle_gap','auroc','auprc'):
                key=f'{mode}_{metric}'
                v=np.array([r[key] for r in good if key in r],float)
                v=v[np.isfinite(v)]
                row[key+'_mean']=float(v.mean()) if len(v) else None
                row[key+'_sd']=float(v.std(ddof=1)) if len(v)>1 else None
                row[key+'_count']=len(v)
                row[key+'_se']=row[key+'_sd']/np.sqrt(len(v)) if len(v)>1 else None
        summary.append(row)
    return summary


def write_config(path, cfg):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(cfg, indent=2) + '\n')
    tmp.replace(path)


def print_summary(summary):
    def fmt(row, key):
        m, se = row[key+'_mean'], row[key+'_se']
        return 'N/A' if m is None else f'{m:.4f} ± {se:.4f}' if se is not None else f'{m:.4f} ± N/A'
    print('Mean ± SE (metric-specific finite successful trials)')
    print(f"{'method':<20} {'OK':>7} {'Directed F1':>18} {'Oracle directed':>18} {'Skeleton F1':>18} {'Oracle skeleton':>18}")
    for row in summary:
        print(f"{row['method']:<20} {str(row['n_ok'])+'/'+str(row['n_expected']):>7} " +
              ' '.join(f'{fmt(row, k):>18}' for k in ('directed_f1','directed_oracle_f1','skeleton_f1','skeleton_oracle_f1')))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('results/kuramoto_accuracy'))
    ap.add_argument('--n-seeds',type=int,default=30)
    ap.add_argument('--methods',nargs='+',choices=ALL_METHODS,default=list(METHODS))
    ap.add_argument('--artg-threshold',type=float,default=.5)
    ap.add_argument('--te-threshold',type=float,default=.01)
    ap.add_argument('--nodes',type=int,default=5)
    ap.add_argument('--base-k',type=float,default=5.)
    ap.add_argument('--burn-in',type=int,default=5000)
    ap.add_argument('--stride',type=int,default=10)
    ap.add_argument('--n-samples',type=int,default=2500)
    ap.add_argument('--dt',type=float,default=.01)
    ap.add_argument('--edge-probability',type=float,default=.2)
    ap.add_argument('--noise-sigma',type=float,default=2.0)
    ap.add_argument('--noise-correlation',type=float,default=0.)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--omega-mean',type=float,default=2*np.pi)
    ap.add_argument('--omega-sd',type=float,default=1.)
    ap.add_argument('--correction',choices=CORRECTIONS,default='bh')
    ap.add_argument('--surrogate-seed',type=int,default=0)
    ap.add_argument('--significance',type=float,default=.05)
    ap.add_argument('--n-surrogates',type=int,default=999)
    ap.add_argument('--mimm-threshold',type=float,default=.5)
    ap.add_argument('--allow-repeated-graphs',action='store_true',help='Use independent seeds even if graph support repeats')
    a=ap.parse_args()
    if a.burn_in<0 or not 0<a.significance<1 or a.n_surrogates<1 or a.nodes<2 or a.stride<1 or a.n_samples<4 or not np.isfinite([a.base_k,a.dt,a.edge_probability,a.noise_sigma,a.omega_mean,a.omega_sd,a.mimm_threshold]).all() or a.base_k<=0 or a.dt<=0 or a.noise_sigma<0 or a.omega_sd<0 or not 0<=a.edge_probability<=1 or a.mimm_threshold<0: ap.error('Invalid simulation settings')
    if a.n_seeds<1 or len(set(a.methods))!=len(a.methods) or not np.isfinite([a.artg_threshold,a.te_threshold]).all() or min(a.artg_threshold,a.te_threshold)<0:
        ap.error('Invalid settings')
    root=Path(__file__).resolve().parents[2]
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    if not 0 <= a.noise_correlation <= 1: ap.error('noise correlation must be in [0,1]')
    from benchmarks.ppc.kuramoto_resume import output_lock
    with output_lock(out):
        run_trials(a, root, out)


def run_trials(a, root, out):
    from benchmarks.ppc.kuramoto_resume import restore, replace_row
    from experiments.kuramoto_sparse import simulate
    cfg=dict(burn_in=a.burn_in,K=a.base_k,stride=a.stride,n_samples=a.n_samples,dt=a.dt,T=a.n_samples*a.dt*a.stride,nodes=a.nodes,directed=True,
             edge_probability=a.edge_probability,noise_sigma=a.noise_sigma,omega_mean=a.omega_mean,omega_sd=a.omega_sd,simulator="euler_maruyama",coupling_normalization="none",noise_correlation=a.noise_correlation,mimm_threshold=a.mimm_threshold,allow_repeated_graphs=a.allow_repeated_graphs,n_surrogates=a.n_surrogates,correction=a.correction,surrogate_seed=a.surrogate_seed,significance=a.significance,seeds=list(range(a.n_seeds)),methods=a.methods,
             artg_threshold=a.artg_threshold,te_threshold=a.te_threshold,
             oracle='valid lambda supports or all distinct nonnegative off-diagonal cutoff supports',
             zero_division=0,sd_ddof=1,fit_policy='mimm_diagonal_ridge_v2',method_configs={})
    if any(m in ('mimm','mimm_sparse') for m in a.methods):
        cfg['mimm_ridge'] = {k: float(os.environ.get(k) or v) for k,v in
                             [('SELF_RIDGE',5e-3),('OTHER_RIDGE',5e-7),('MIMM_REFIT_RIDGE',5e-5)]}
    if 'artg_sparse' in a.methods:
        cfg['artg_criterion'] = os.environ.get('ARTG_CRITERION') or 'aic'
        cfg['artg_hac_lag'] = os.environ.get('ARTG_HAC_LAG') or None
    rows=restore(out,cfg,a.resume)
    write_config(out/'config.json',cfg)
    seen=set(); total=a.n_seeds*len(a.methods)
    done={(r['seed'],r['method']):r for r in rows if r['status']=='ok'}
    for seed in range(a.n_seeds):
        x,K,_,_=simulate(a.nodes,seed,True,cfg['T'],a.base_k,a.dt,a.edge_probability,a.noise_sigma,a.omega_mean,a.omega_sd,burn_in=a.burn_in,noise_correlation=a.noise_correlation)
        truth=K!=0; x=x[::a.stride]
        if x.shape!=(a.n_samples,a.nodes): raise ValueError(f'Unexpected data shape: {x.shape}')
        key=truth.tobytes()
        if key in seen and not a.allow_repeated_graphs: raise ValueError(f'Seed {seed} duplicates a previous graph; results so far are preserved')
        seen.add(key)
        with tempfile.TemporaryDirectory(prefix='kuramoto_accuracy_') as tmp:
            tmp=Path(tmp); data=tmp/'data.npy'; np.save(data,x)
            for method in a.methods:
                if (seed,method) in done:
                    if done[seed,method]['graph_id'] != hashlib.sha256(key).hexdigest():
                        raise ValueError('Checkpoint graph differs from regenerated graph')
                    print(f'SKIP seed={seed} method={method}',flush=True)
                    continue
                start=time.monotonic()
                print(f'[{len(rows)+1}/{total}] seed={seed} method={method}',flush=True)
                fit=tmp/method
                env=os.environ.copy()
                for k in ('ARTG_THRESHOLD','TE_THRESHOLD','TEST_DATA','TE_GAP','ARTG_FORM','DEVICE','DEVICES','GROUP_MODE','GROUP_WEIGHTS','GROUP_WEIGHT','ORDER','FEATURES','PAC_PHASE_DIFFERENCE','ESTIMATOR','TARGET_MULTIPLIER','SOURCE_MULTIPLIER','SEED'):
                    env.pop(k,None)
                env.update(PYTHON=sys.executable,OUTPUT=str(fit),SAVE_FIGURES='0',SAVE_LEVEL='standard',CHECKPOINT_EVERY='0',ORDER='1',PYTHONUNBUFFERED='1',N_SURROGATES=str(a.n_surrogates),SEED=str(a.surrogate_seed),SIGNIFICANCE=str(a.significance),CORRECTION=a.correction)
                # Use the package GPU defaults unless explicitly overridden by this experiment.
                devices=os.environ.get('DEVICES')
                if devices and (method in ('mimm','mimm_sparse') or method.startswith('artg_')): env['DEVICES']=devices
                if method in ('mimm','mimm_sparse'):
                    env['FEATURES']='phase-difference'; script='scripts/run_sparse.sh'
                elif method=='mimm_dense':
                    env.update(FEATURES='phase-difference',ESTIMATOR='dense',DEVICE=os.environ.get('MIMM_DENSE_DEVICE','cpu'))
                    script='scripts/run_mimm.sh'
                else:
                    env.update(METHOD=method,ARTG_FORM='difference'); script='scripts/run_ppc.sh'
                    if method=='artg_dense': env['ARTG_THRESHOLD']=str(a.artg_threshold)
                    if method in ('artg_dense_te','artg_sparse_te'): env['TE_THRESHOLD']=str(a.te_threshold)
                row=dict(seed=seed,method=method,graph_id=hashlib.sha256(key).hexdigest(),n_true_directed=int((truth&~np.eye(len(K),dtype=bool)).sum()))
                try:
                    subprocess.run(['bash',script,str(data),*(['--threshold',str(a.mimm_threshold)] if method=='mimm_dense' else [])],cwd=root,env=env,check=True)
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
                row['seconds']=time.monotonic()-start; replace_row(rows,row)
                write_csv(out/'per_seed.csv',rows)
                write_csv(out/'summary.csv',summarize(rows,a.methods,a.n_seeds))
                # Remove this method's intermediate coefficients and path immediately.
                if fit.exists(): shutil.rmtree(fit)
    write_csv(out/'summary.csv',summarize(rows,a.methods,a.n_seeds))
    print_summary(summarize(rows,a.methods,a.n_seeds))
    print(f'Unique graphs: {len(seen)}/{a.n_seeds}; summaries: {out}',flush=True)
    if any(r['status']!='ok' for r in rows): raise SystemExit(3)


if __name__=='__main__': main()
