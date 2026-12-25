"""Estimate a directed phase/VAR network from a new .npy data file."""
import argparse
from functools import partial
import csv
import json
from pathlib import Path
import numpy as np
from experiments.trial_data import load_series, trials, metadata, ic_warning
from mimm import torus_features, var_features, torus_groups, var_groups, phase_difference_features, phase_difference_groups, phase_amplitude_features, phase_amplitude_groups, select_plic
from mimm.parallel_selection import select_plic_parallel
from mimm.ridge import edge_ridge, ridge_defaults


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--estimator', choices=['dense','sparse'], default='sparse')
    p.add_argument('--threshold', type=float, help='Optional dense aggregate weight threshold (strict >)')
    p.add_argument('--data',required=True,type=Path,help='(time, channels) .npy; radians for torus')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--features',choices=['torus','var','phase-difference','phase-amplitude','custom'],default='var')
    p.add_argument('--custom-h',help='Importable module:function (edge layout)')
    p.add_argument('--custom-components',type=int,default=1)
    p.add_argument('--refine-rounds',type=int,default=0)
    p.add_argument('--refine-points',type=int,default=4)
    p.add_argument('--refine-window',type=int,default=1)
    p.add_argument('--order',type=int,default=1,help='Use every lag from 1 to order')
    p.add_argument('--target-multiplier',type=int,default=1)
    p.add_argument('--source-multiplier',type=int,default=1)
    p.add_argument('--pac-phase-difference',action='store_true',help='Modulate amplitude by generalized phase difference instead of source phase')
    p.add_argument('--device',default='cpu')
    p.add_argument('--devices',help='Comma-separated devices, overrides --device')
    p.add_argument('--parallel-mode',choices=['sequential','cold','block-warm','hybrid'],default='block-warm')
    p.add_argument('--torch-threads',type=int,default=1)
    p.add_argument('--chunk-size',type=int,default=8192)
    p.add_argument('--design-mode',choices=['auto','cached','cpu-cache','matrix-free'],default='cached')
    p.add_argument('--n-alphas',type=int,default=81)
    p.add_argument('--alpha-min-ratio',type=float,default=1e-8)
    p.add_argument('--alphas',type=Path,help='Optional descending .npy grid on mean-loss scale')
    p.add_argument('--group-mode',choices=['edge','edge-lag'],default='edge',help='Group all lags per directed pair, or select each pair/lag separately')
    p.add_argument('--weights',choices=['unit','sqrt-size'],default='unit')
    p.add_argument('--l2',type=float,default=None,help='Optional uniform path ridge override')
    p.add_argument('--self-ridge',type=float,default=None)
    p.add_argument('--other-ridge',type=float,default=None)
    p.add_argument('--refit-ridge',type=float,default=None)
    p.add_argument('--hac',choices=['nw','politis'],default='nw')
    p.add_argument('--bandwidth',type=int,default=None)
    p.add_argument('--max-iter',type=int,default=5000)
    p.add_argument('--path-solver',choices=['prox-newton','fista'],default='prox-newton')
    p.add_argument('--relative-tol',type=float,default=1e-3,help='0 disables relative KKT bound')
    p.add_argument('--refine-max-intervals',type=int,default=8)
    p.add_argument('--tol',type=float,default=1e-6)
    p.add_argument('--refit-max-iter',type=int,default=2000)
    p.add_argument('--refit-tol',type=float,default=1e-7)
    p.add_argument('--cold-start',action='store_true')
    from .reporting import add_options,prepare,sha256,figures_sparse,atomic
    from .network_support import lag_support,support_counts
    add_options(p)
    p.set_defaults(save_level="full", checkpoint_every=1)
    args=p.parse_args()
    if min(args.target_multiplier,args.source_multiplier)<1: p.error('Phase multipliers must be positive integers')
    if args.pac_phase_difference and args.features!='phase-amplitude': p.error('--pac-phase-difference requires phase-amplitude')
    if args.features in ('var','custom') and (args.target_multiplier!=1 or args.source_multiplier!=1): p.error('Phase multipliers require built-in phase features')
    if args.features=='phase-amplitude' and not args.pac_phase_difference and args.target_multiplier!=1: p.error('PAC target multiplier requires --pac-phase-difference')
    d=args.order
    if d<1: p.error('Order must be positive')
    try:
        x=load_series(args.data,allow_vector=True)
        blocks=trials(x,2*d+2)
    except ValueError as exc: p.error(str(exc))
    args.self_ridge,args.other_ridge,args.refit_ridge = ridge_defaults(len(blocks),args.self_ridge,args.other_ridge,args.refit_ridge)
    ridge_values=[args.self_ridge,args.other_ridge,args.refit_ridge]+([] if args.l2 is None else [args.l2])
    if not np.isfinite(ridge_values).all() or min(ridge_values)<0: p.error("Ridge coefficients must be finite and nonnegative")
    n,input_dim=blocks.shape[0]*blocks.shape[1],blocks.shape[2]
    dim=input_dim
    if args.features=='phase-amplitude':
        if input_dim<2 or input_dim%2: p.error('Expected [phase block, amplitude block] with equal channel counts')
        dim=input_dim//2
    custom_source=None
    if args.features=='custom':
        import importlib, inspect
        if not args.custom_h or ':' not in args.custom_h or args.custom_components<1: p.error('custom requires --custom-h module:function and positive --custom-components')
        module,name=args.custom_h.split(':',1)
        h=getattr(importlib.import_module(module),name)
        c=args.custom_components
        def group_fn(p,order,mode): return np.repeat(var_groups(p,order,mode),c)
        custom_source=inspect.getsourcefile(h)
        if n<d+1 or np.asarray(h(blocks[0,d::-1])).size!=d*dim*dim*c: p.error('custom h must return order * dim * dim * components features')
    else:
        if args.custom_h: p.error('--custom-h requires --features custom')
        h,group_fn,c={'torus':(torus_features,torus_groups,4),'var':(var_features,var_groups,1),'phase-difference':(phase_difference_features,phase_difference_groups,2),'phase-amplitude':(phase_amplitude_features,phase_amplitude_groups,2)}[args.features]
    if args.features in ('torus','phase-difference','phase-amplitude'):
        options=dict(target_multiplier=args.target_multiplier,source_multiplier=args.source_multiplier)
        if args.features=='phase-amplitude': options['phase_difference']=args.pac_phase_difference
        h=partial(h,**options)
    devices=tuple(v.strip() for v in args.devices.split(',')) if args.devices else (args.device,)
    if args.estimator == 'dense':
        from .dense_mimm import fit_dense
        if len(devices) != 1 or ',' in devices[0]: p.error('Dense fitting requires exactly one device')
        if args.resume: p.error('Dense fitting does not support resume')
        if args.l2 is None: args.l2=0.
        fit_dense(args, x, h, dim, c, devices[0])
        return
    if args.threshold is not None: p.error('--threshold is for dense fitting only')
    ic_warning(x,"PLIC")
    endpoints=blocks.shape[1]-2*d
    N=len(blocks)*endpoints; B=len(blocks)*endpoints*(endpoints-1)//2
    groups=group_fn(dim,d,args.group_mode); weights=np.ones(len(np.unique(groups))) if args.weights=='unit' else None
    args.output.mkdir(parents=True,exist_ok=True)
    # Do not mix stale best-model files with results from a new run.

    config={**vars(args),'data':str(args.data),'output':str(args.output),'alphas':str(args.alphas) if args.alphas else None,'n':n,'dim':dim,'input_dim':input_dim,'N':N,'B':B,'endpoint':'interior','loss_scale':'mean','support':'exact group zero','criterion':'plic_'+args.hac}
    # Preserve the existing sparse checkpoint schema.
    config.pop('estimator'); config.pop('threshold')
    config.update(metadata(x),trial_endpoint_counts=[endpoints]*len(blocks),ic_provisional=len(blocks)>1)
    config.update(output_schema_version='1.1.0',custom_h_sha256=sha256(custom_source) if custom_source else None,data_sha256=sha256(args.data),alphas_sha256=sha256(args.alphas) if args.alphas else None)
    path_ridge=edge_ridge(dim,d,c,args.self_ridge,args.other_ridge) if args.l2 is None else np.full(d*dim*dim*c,args.l2)
    config.update(path_ridge_diagonal=path_ridge.tolist(),refit_ridge_diagonal=[args.refit_ridge]*len(path_ridge))
    prepare(args,config)
    # Preserve matching input metadata and optional truth for downstream analysis.
    if not args.resume:
        import shutil
        meta_path=args.data.with_name('data_info.json' if args.data.name=='data.npy' else args.data.stem+'_info.json')
        if meta_path.is_file():
            meta=json.loads(meta_path.read_text())
            if meta.get('data_sha256')==config['data_sha256']:
                (args.output/'data_info.json').write_text(json.dumps(meta,indent=2))
                truth=meta.get('true_graph')
                if truth and Path(truth).name==truth:
                    shutil.copyfile(meta_path.parent/truth,args.output/'true_graph.npy')
            else:
                print('Ignoring input metadata: data hash mismatch',flush=True)
    def progress(r):
        print(f"{r['index']+1}: alpha={r['alpha']:.6g} status={r['status']} groups={len(r['active_groups'])} PLIC={r.get('plic_'+args.hac,float('nan')):.8g} cache={r['cache_hit']}",flush=True)
    result=select_plic_parallel(x,h,d,groups,weights,devices=devices,mode=args.parallel_mode,chunk_size=args.chunk_size,design_mode=args.design_mode,torch_threads=args.torch_threads,alphas=np.load(args.alphas,allow_pickle=False) if args.alphas else None,n_alphas=args.n_alphas,alpha_min_ratio=args.alpha_min_ratio,l2=path_ridge,refit_ridge=args.refit_ridge,bandwidth=args.bandwidth,hac=args.hac,path_solver=args.path_solver,relative_tol=args.relative_tol,refine_max_intervals=args.refine_max_intervals,max_iter=args.max_iter,tol=args.tol,refit_max_iter=args.refit_max_iter,refit_tol=args.refit_tol,warm_start=not args.cold_start,progress=progress,refine_rounds=args.refine_rounds,refine_points=args.refine_points,refine_window=args.refine_window,checkpoint_dir=str(args.output/'checkpoints') if args.checkpoint_every else None,stats_dir=str(args.output/'plic_statistics') if args.save_level=='full' else None,event=lambda phase,i,n:print(f'{phase}: {i}/{n}',flush=True))
    (args.output/'timing.json').write_text(json.dumps(result.timing,indent=2))
    rows=result.records
    total,offdiag,lag_total,lag_offdiag=support_counts(rows,dim,d,args.group_mode)
    for i,r in enumerate(rows):
        r["n_edges"]=int(total[i]) if np.isfinite(total[i]) else None
        r["n_cross_channel_edges"]=int(offdiag[i]) if np.isfinite(offdiag[i]) else None
        r['n_lag_edges']=int(lag_total[i]) if np.isfinite(lag_total[i]) else None
        r['n_cross_channel_lag_edges']=int(lag_offdiag[i]) if np.isfinite(lag_offdiag[i]) else None
        r['n_active_groups']=len(r['active_groups']) if np.isfinite(total[i]) else None
    for r in rows:
        kkt=r.get('path_kkt')
        r['path_kkt_over_alpha']=float(kkt/r['alpha']) if kkt is not None and np.isfinite(kkt) and r['alpha']>0 else None
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (args.output/'path.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({**r,'active_groups':json.dumps(r['active_groups'])} for r in rows)
    shape=(len(result.alphas),d,dim,dim,c)
    np.savez_compressed(args.output/'path.npz',alphas=result.alphas,alpha_max=result.alpha_max,group_mode=args.group_mode,n_edges=total,n_cross_channel_edges=offdiag,n_lag_edges=lag_total,n_cross_channel_lag_edges=lag_offdiag,theta_path=result.theta_path.reshape(shape),refit_path=result.refit_path.reshape(shape),plic_nw=np.array([r.get('plic_nw',np.nan) for r in rows]),plic_politis=np.array([r.get('plic_politis',np.nan) for r in rows]),valid=np.array([r['status']=='ok' for r in rows]))
    if result.best_index<0: raise SystemExit('No valid candidate; see path.csv')
    theta=result.theta.reshape(d,dim,dim,c); refit=result.theta_refit.reshape(theta.shape)
    W=np.sqrt(np.sum(theta**2,axis=(0,3))); Wr=np.sqrt(np.sum(refit**2,axis=(0,3)))
    adj_lag=lag_support(rows[result.best_index]['active_groups'],dim,d,args.group_mode).astype(np.uint8)
    adj=adj_lag.any(axis=0).astype(np.uint8)
    W_lag=np.linalg.norm(theta,axis=-1); Wr_lag=np.linalg.norm(refit,axis=-1)
    np.savez_compressed(args.output/'best_model.npz',theta=theta,theta_refit=refit,weights=W,weights_refit=Wr,adjacency=adj,adjacency_lag=adj_lag,weights_lag=W_lag,weights_refit_lag=Wr_lag,group_mode=args.group_mode,alpha=result.best_alpha,plic=result.best_plic,criterion=result.criterion,target_multiplier=args.target_multiplier,source_multiplier=args.source_multiplier,pac_phase_difference=args.pac_phase_difference,order=d)
    summary=dict(criterion=result.criterion,best_index=result.best_index,best_alpha=result.best_alpha,best_plic=result.best_plic,alpha_max=result.alpha_max,n_valid=sum(r['status']=='ok' for r in rows),n_candidates=len(rows),n_unique_valid_supports=len({tuple(r['active_groups']) for r in rows if r['status']=='ok'}),best=rows[result.best_index])
    summary['min_plic_at_lower_grid_boundary']=bool(rows[-1]['status']=='ok' and rows[-1][result.criterion]==result.best_plic)
    summary['min_plic_at_upper_grid_boundary']=bool(rows[0]['status']=='ok' and rows[0][result.criterion]==result.best_plic)
    if summary['min_plic_at_lower_grid_boundary'] and result.alphas[-1]>0:
        print('Note: minimum PLIC also occurs at the smallest evaluated lambda; consider a smaller alpha-min-ratio.',flush=True)
    valid=[r for r in rows if r['status']=='ok']
    summary['observed_edge_counts']=sorted({r['n_edges'] for r in valid})
    summary['observed_cross_channel_edge_counts']=sorted({r['n_cross_channel_edges'] for r in valid})
    summary['group_mode']=args.group_mode
    summary['observed_lag_edge_counts']=sorted({r['n_lag_edges'] for r in valid})
    summary['full_graph_evaluated']=dim*dim in summary['observed_edge_counts']
    summary['full_lag_support_evaluated']=d*dim*dim in summary['observed_lag_edge_counts']
    summary['n_valid_kkt_ge_alpha']=sum(r['path_kkt_over_alpha'] is not None and r['path_kkt_over_alpha']>=1 for r in valid)
    if summary['min_plic_at_upper_grid_boundary']:
        print('Note: minimum PLIC also occurs at the largest evaluated lambda.',flush=True)
    if not summary['full_graph_evaluated']:
        print('Note: no valid full-graph candidate was evaluated; this need not indicate a failure.',flush=True)
    if summary['n_valid_kkt_ge_alpha']:
        print('Note: some valid path fits have KKT residual >= lambda; small-lambda support precision may be limited (see path.csv).',flush=True)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    best=summary['best']
    edge_text=(f"group_mode={args.group_mode}\n"
               f"n_active_groups={best['n_active_groups']}\n"
               f"n_edges={best['n_edges']}\n"
               f"n_cross_channel_edges={best['n_cross_channel_edges']}\n"
               f"n_lag_edges={best['n_lag_edges']}\n"
               f"n_cross_channel_lag_edges={best['n_cross_channel_lag_edges']}\n")
    edge_file=args.output/f"n_edges={best['n_edges']}.txt"
    atomic(edge_file,lambda f:f.write(edge_text.encode('utf-8')))
    # Remove stale edge summaries only after the new summary is saved.
    for previous in args.output.glob('n_edges=*.txt'):
        if previous != edge_file and previous.stem.partition('=')[2].isdigit() and previous.is_file() and not previous.is_symlink():
            previous.unlink()
    legacy=args.output/'best_edges.txt'
    if legacy.is_file() and not legacy.is_symlink():
        legacy.unlink()
    if args.save_level=='full':
        histories={f'{kind}_{i}':v[j] for i,v in enumerate(result.histories) if v is not None for j,kind in enumerate(('objective','kkt'))}
        atomic(args.output/'optimization_history.npz',lambda f:np.savez_compressed(f,**histories))
        import shutil
        shutil.copyfile(args.output/'plic_statistics'/rows[result.best_index]['statistics_file'],args.output/'plic_statistics.npz')
    if args.save_figures: figures_sparse(args.output,result,W,Wr,adj,args.features,group_mode=args.group_mode,lag_weights=(W_lag,Wr_lag),lag_adjacency=adj_lag)
    if args.save_level=='minimal':
        (args.output/'path.npz').unlink(); (args.output/'path.csv').unlink()
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
