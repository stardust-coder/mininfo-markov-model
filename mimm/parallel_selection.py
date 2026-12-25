"""Process-per-device sparse selection; full-pair memory-aware operators."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import multiprocessing as mp
import time
import os
import numpy as np
from .selection import SelectionResult
from .groups import _groups
from .ridge import ridge_vector, design_path_ridge, design_refit_ridge

_WORK = None

def _init(x,h,d,device,chunk,threads,design_mode,verbose):
    global _WORK
    import torch
    from experiments.multitrial_mimm import make_trial_design
    torch.set_num_threads(threads)
    if device.startswith('cuda:'): torch.cuda.set_device(int(device.split(':')[1]))
    _WORK = make_trial_design(x,h,d,device=device,chunk_size=chunk,design_mode=design_mode,progress=verbose)

def _path(D, jobs, groups, weights, settings, warm, checkpoint_dir=None, full=False, verbose=False, initial=None):
    ids,idx,_ = _groups(D.k,groups,weights)
    out=[]; x0=None if initial is None or not warm else np.asarray(initial,dtype=float).copy()
    for position,(i,a) in enumerate(jobs,1):
        if verbose: print(f"[{D.device}] lambda {position}/{len(jobs)} start: {a:.8g}",flush=True)
        from pathlib import Path
        from hashlib import sha256
        from experiments.reporting import checkpoint, restore, memory_start, memory_end
        cp=Path(checkpoint_dir)/f'path_{i}.pkl' if checkpoint_dir else None
        fingerprint=sha256(repr(sorted((k,v) for k,v in settings.items() if k!="l2")).encode()+np.asarray(settings["l2"],dtype="<f8").tobytes()+(b"" if x0 is None else np.asarray(x0,dtype="<f8").tobytes())).hexdigest()
        if cp is not None and cp.exists():
            saved,entry=restore(cp)
            if saved==fingerprint and entry[0]['alpha']==float(a) and entry[2] is not None:
                row,theta,key=entry; D._step=row.get("path_step"); out.append((row,theta,key)); x0=theta.copy() if warm and key is not None else None
                if verbose: print(f"[{D.device}] lambda {position}/{len(jobs)} checkpoint",flush=True)
                continue
        memory_start(D.device); start=time.perf_counter()
        row=dict(index=i,alpha=float(a),status='path_failed',active_groups=[],n_parameters=0,cache_hit=False,path_device=str(D.device))
        theta=np.full(D.k,np.nan); key=None
        try:
            opts=dict(settings); solver=opts.pop('path_solver'); rel=opts.pop('relative_tol')
            opts['tol']=min(opts['tol'],rel*float(a)) if rel and a>0 else opts['tol']
            row['path_tolerance']=opts['tol']
            from .path_newton import fit_path
            solve=(lambda **kw:fit_path(D,**kw)) if solver=='prox-newton' else D.fit
            fit=solve(alpha=float(a),groups=groups,weights=weights,x0=x0,record_history=full,progress=(lambda n,f,r:print(f"[{D.device}] iteration {n}, objective={f:.8g}, last KKT={r:.3g}",flush=True)) if verbose else None,**opts)
            row.update(path_solver=getattr(fit,"path_solver","fista"),path_newton_iterations=getattr(fit,"newton_iterations",0),path_newton_attempts=getattr(fit,"newton_attempts",0),path_inner_iterations=getattr(fit,"inner_iterations",0),path_message=str(fit.message),path_newton_message=getattr(fit,"newton_message",""))
            theta=fit.x; row["path_step"]=D._step; row["design_mode"]=D.design_mode; row["chunk_size"]=D.chunk_size; row.update(path_kkt=float(fit.kkt_residual),path_iterations=int(fit.nit))
            if not fit.success or not np.isfinite(theta).all():
                row['error']='Group Lasso did not converge'; x0=None
            else:
                x0=theta.copy() if warm else None
                key=tuple(int(ids[g]) for g,ix in enumerate(idx) if np.any(theta[ix]!=0))
                row.update(status='refit_pending',active_groups=list(key),n_parameters=sum(len(ix) for g,ix in enumerate(idx) if int(ids[g]) in key))
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
            row['error']=str(exc); x0=None
        row['path_seconds']=time.perf_counter()-start
        row.update({'path_'+k:v for k,v in memory_end(D.device).items()})
        if full and 'fit' in locals():
            row['_history']=(fit.objective_history,fit.kkt_history); del fit
        if cp is not None: checkpoint(cp,(fingerprint,(row,theta,key)))
        out.append((row,theta,key))
        if verbose: print(f"[{D.device}] lambda {position}/{len(jobs)} done: groups={len(row['active_groups'])}, iterations={row.get('path_iterations')}, solver={row.get('path_solver')}, KKT={row.get('path_kkt',float('nan')):.3g}/{row.get('path_tolerance',float('nan')):.3g}, status={row['status']}, {row['path_seconds']:.1f}s",flush=True)
    return out

def _path_worker(*args): return _path(_WORK,*args)

def _refit(D,cols,ridge,bandwidth,max_iter,tol,checkpoint_dir=None,stats_dir=None,x0=None,compute_politis=False):
    from pathlib import Path
    from hashlib import sha256
    from experiments.reporting import checkpoint, restore, atomic, memory_start, memory_end
    ridge=ridge_vector(ridge,D.k)[cols]
    key=sha256(np.asarray(cols,dtype='<i8').tobytes()+ridge.astype("<f8").tobytes()).hexdigest()
    cp=Path(checkpoint_dir)/f'refit_{key}.pkl' if checkpoint_dir else None
    if cp is not None and cp.exists():
        saved=restore(cp)
        if saved[1]['status']=='ok' and saved[1].get('politis_computed')==compute_politis and (not stats_dir or (Path(stats_dir)/saved[1]['statistics_file']).is_file()): return saved
    memory_start(D.device); start=time.perf_counter(); info=dict(status='refit_failed',refit_device=str(D.device)); t=None
    try:
        sub=D.restrict(cols)
        opt_start=time.perf_counter()
        if len(cols):
            rf=sub.fit_refit(l2=ridge,x0=np.zeros(len(cols)) if x0 is None else x0,max_iter=max_iter,tol=tol,record_history=bool(stats_dir),progress=(lambda n,f,r:print(f"[{D.device}] refit iteration {n}, objective={f:.8g}, KKT={r:.3g}",flush=True)) if D.progress else None)
            info.update(refit_kkt=float(rf.kkt_residual),refit_iterations=int(rf.nit),refit_solver=rf.refit_solver,refit_initial_kkt=rf.initial_kkt,refit_message=str(rf.message))
            if not rf.success or not np.isfinite(rf.x).all(): raise RuntimeError(f'Refit did not converge: KKT={rf.kkt_residual:.6g}, tolerance={tol:.6g}, iterations={rf.nit}, {rf.message}')
            candidate=rf.x
        else:
            candidate=np.empty(0); info.update(refit_kkt=0.,refit_iterations=0)
        info["refit_optimize_seconds"]=time.perf_counter()-opt_start
        if D.progress: print(f"[{D.device}] refit converged: KKT={info['refit_kkt']:.3g}; calculating PLIC",flush=True)
        ic=sub.plic(candidate,ridge=ridge,bandwidth=bandwidth,compute_politis=compute_politis)
        summary={k:float(ic[k]) for k in ('loglik','bias_iid','bias_nw','plic_iid','plic_nw','bias_politis','plic_politis','condition_number') if k in ic}
        if not np.isfinite(list(summary.values())).all(): raise ValueError('Nonfinite PLIC diagnostics')
        info.update(status='ok',bandwidth=int(ic['bandwidth']),**summary); t=candidate
        for name in ('politis_computed','plic_pair_seconds','plic_hac_seconds','plic_solve_seconds','plic_politis_seconds','sensitivity_min_eigenvalue','sensitivity_max_eigenvalue','parameter_endpoint_ratio','nw_rank_upper_bound'):
            info[name]=ic[name]
        if compute_politis:
            info.update(politis_bandwidth_max=int(ic['politis_bandwidth'].max()) if len(cols) else 0,politis_psd_clipped=ic['politis_psd_clipped'],politis_fallback_count=ic['politis_fallback_count'])
        if stats_dir:
            dest=Path(stats_dir)/f'{key}.npz'
            save_start=time.perf_counter()
            atomic(dest,lambda f:np.savez_compressed(f,columns=cols,J=ic['J'],sensitivity=ic['sensitivity'],ridge_diagonal=ic['ridge_diagonal'],I=ic['I'],I_NW=ic['I_NW'],**{k:ic[k] for k in ('I_POLITIS','politis_bandwidth','trial_endpoint_counts') if k in ic},phi=ic['phi'],theta=candidate,loglik=ic['loglik'],ridge=float(ridge[0]) if len(ridge) and np.all(ridge==ridge[0]) else ridge,N=D.N,B=D.B,bandwidth=ic['bandwidth'],objective_history=rf.objective_history if len(cols) else np.empty(0),kkt_history=rf.kkt_history if len(cols) else np.empty(0)))
            info['statistics_file']=str(dest.name)
            info['refit_save_seconds']=time.perf_counter()-save_start
    except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc: info.update(status='refit_failed',error=str(exc)); t=None
    info['refit_seconds']=time.perf_counter()-start
    info.update({'refit_'+k:v for k,v in memory_end(D.device).items()})
    if cp is not None: checkpoint(cp,(t,info))
    return t,info

def _refit_worker(*args):
    if _WORK.progress: print(f'[{_WORK.device}] refit start: parameters={len(args[0])}',flush=True)
    result=_refit(_WORK,*args)
    if _WORK.progress: print(f'[{_WORK.device}] refit done: NW={result[1].get("plic_nw",float("nan")):.8g}, Politis={format(result[1]["plic_politis"],".8g") if "plic_politis" in result[1] else "not computed"}, status={result[1]["status"]}, seconds={result[1]["refit_seconds"]:.1f}, error={result[1].get("error", "-")}',flush=True)
    return result

def select_plic_parallel(x,h,order,groups=None,weights=None,*,devices=('cpu',),mode='block-warm',chunk_size=None,design_mode='auto',torch_threads=1,alphas=None,n_alphas=81,alpha_min_ratio=1e-8,l2=None,refit_ridge=None,bandwidth=None,max_iter=5000,tol=1e-6,refit_max_iter=2000,refit_tol=1e-7,warm_start=True,progress=None,checkpoint_dir=None,stats_dir=None,event=None,refine_rounds=0,refine_points=4,refine_window=1,hac="nw",path_solver="prox-newton",relative_tol=1e-3,refine_max_intervals=8):
    """Modes: sequential, cold (dynamic per-alpha), block-warm, hybrid.

    All modes globally deduplicate supports before refitting. Hybrid uses one
    device for the warm path and all devices for independent refits. Spawn
    requires an importable feature function and guarded __main__ entry point.
    """
    if path_solver not in ("fista","prox-newton") or not np.isfinite(relative_tol) or relative_tol<0 or refine_max_intervals<1: raise ValueError("Invalid path settings")
    if hac not in ("nw","politis"): raise ValueError("Invalid HAC method")
    criterion="plic_"+hac
    import torch
    from experiments.multitrial_mimm import make_trial_design
    from experiments.trial_data import ic_warning
    ic_warning(np.asarray(x)[:,None] if np.ndim(x)==1 else x,"PLIC")
    start=time.perf_counter()
    devices=tuple(devices)
    if mode not in ('sequential','cold','block-warm','hybrid') or not devices or torch_threads<1: raise ValueError('Invalid parallel settings')
    cuda=[v for v in devices if v!='cpu']
    if len(set(cuda))!=len(cuda) or any(not v.startswith('cuda:') or not v[5:].isdigit() or int(v[5:])>=torch.cuda.device_count() for v in cuda): raise ValueError('Invalid or unavailable CUDA devices')
    if mode=='sequential': devices=devices[:1]
    if not np.isfinite([tol,refit_tol,alpha_min_ratio]).all() or min(tol,refit_tol)<=0 or min(max_iter,refit_max_iter,n_alphas)<1 or not 0<alpha_min_ratio<=1: raise ValueError('Invalid selection settings')
    if refine_rounds<0 or refine_points<1 or refine_window<1: raise ValueError('Invalid refinement settings')
    torch.set_num_threads(torch_threads)
    verbose=event is not None
    os.environ['MIMM_WORKERS']=str(len(devices))
    if verbose: print(f'[setup] devices={devices}, data={np.shape(x)}, order={order}, initial alphas={n_alphas}',flush=True)
    D=make_trial_design(x,h,order,device=devices[0],chunk_size=chunk_size,design_mode=design_mode,progress=verbose)
    if bandwidth is not None and (not isinstance(bandwidth,(int,np.integer)) or not 0<=bandwidth<min(getattr(D,'trial_endpoint_counts',(D.N,)))): raise ValueError('Invalid bandwidth')
    ids,idx,_=_groups(D.k,groups,weights); k=D.k
    l2=design_path_ridge(D) if l2 is None else ridge_vector(l2,k); refit_ridge=design_refit_ridge(D,refit_ridge)
    if verbose: print("[setup] calculating lambda_max",flush=True)
    lm=D.lambda_max(groups,weights)
    if verbose: print(f"[setup] lambda_max={lm:.8g}",flush=True)
    if not np.isfinite(lm) or lm<0: raise ValueError('Invalid lambda_max')
    if alphas is None: alphas=lm*np.geomspace(1.,alpha_min_ratio,n_alphas) if lm else np.array([0.])
    alphas=np.asarray(alphas,float)
    if alphas.ndim!=1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas<0) or np.any(np.diff(alphas)>0): raise ValueError('alphas must be finite, nonnegative and descending')
    jobs=list(enumerate(alphas)); settings=dict(l2=l2,max_iter=max_iter,tol=tol,path_solver=path_solver,relative_tol=relative_tol)
    refargs=(refit_ridge,bandwidth,refit_max_iter,refit_tol,checkpoint_dir,stats_dir)
    setup_seconds=time.perf_counter()-start
    with ExitStack() as stack:
        pools=[]
        if len(devices)>1:
            # Release parent GPU allocation before starting device workers.
            del D
            if cuda: torch.cuda.empty_cache()
            pools=[stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn'),initializer=_init,initargs=(x,h,order,v,chunk_size,torch_threads,design_mode,verbose))) for v in devices]
        def dynamic(fn,tasks):
            pending=iter(tasks); active={}; out={}
            def submit(pool):
                try: key,args=next(pending)
                except StopIteration: return
                active[pool.submit(fn,*args)]=(pool,key)
            for pool in pools: submit(pool)
            while active:
                f=next(as_completed(active)); pool,key=active.pop(f); out[key]=f.result(); submit(pool)
                if event: event(fn.__name__,len(out),len(tasks))
            return out
        entries=[]; unique={}; starts={}; cache={}; path_seconds=refit_seconds=0.; next_index=len(jobs)
        def seed_for(block):
            # Reuse the nearest previously certified solution (log scale).
            if not warm_start or not entries or not len(block): return None
            a=block[0][1]
            valid=[e for e in entries if e[2] is not None]
            if not valid: return None
            if a>0:
                positive=[e for e in valid if e[0]['alpha']>0]
                if positive: return min(positive,key=lambda e:abs(np.log(e[0]['alpha'])-np.log(a)))[1]
            return min(valid,key=lambda e:abs(e[0]['alpha']-a))[1]
        for round_id in range(refine_rounds+1):
            t0=time.perf_counter()
            if verbose: print(f"[path] round {round_id}/{refine_rounds}, {len(jobs)} lambdas",flush=True)
            if not pools: parts=[_path(D,jobs,groups,weights,settings,warm_start and mode!='cold',checkpoint_dir,bool(stats_dir),verbose,seed_for(jobs))]
            elif mode=='hybrid': parts=[pools[0].submit(_path_worker,jobs,groups,weights,settings,warm_start,checkpoint_dir,bool(stats_dir),verbose,seed_for(jobs)).result()]
            elif mode=='block-warm':
                blocks=np.array_split(np.arange(len(jobs)),len(pools))
                fs=[pool.submit(_path_worker,[jobs[i] for i in block],groups,weights,settings,warm_start,checkpoint_dir,bool(stats_dir),verbose,seed_for([jobs[i] for i in block])) for pool,block in zip(pools,blocks) if len(block)]
                parts=[f.result() for f in fs]
            else: parts=list(dynamic(_path_worker,[(i,([job],groups,weights,settings,False,checkpoint_dir,bool(stats_dir),verbose)) for i,job in enumerate(jobs)]).values())
            path_seconds+=time.perf_counter()-t0
            if event: event("path complete",len(jobs),len(jobs))
            new_entries=sorted([entry for part in parts for entry in part],key=lambda e:e[0]['index'])
            for row,theta,key in new_entries:
                row['refinement_round']=round_id
                if key is not None:
                    row['cache_hit']=key in unique
                    if key not in unique:
                        unique[key]=np.sort(np.concatenate([ix for g,ix in enumerate(idx) if int(ids[g]) in key])) if key else np.empty(0,dtype=int)
                    # For duplicate supports prefer the least penalized fit.
                    if key not in starts or row['alpha']<starts[key][0]:
                        starts[key]=(row['alpha'],theta[unique[key]].copy())
            entries.extend(new_entries)
            t0=time.perf_counter()
            tasks=[(key,(cols,*refargs,starts[key][1],hac=="politis")) for key,cols in sorted(unique.items(),key=lambda e:len(e[1])) if key not in cache]
            if pools: cache.update(dynamic(_refit_worker,tasks))
            else:
                for i,(key,args) in enumerate(tasks,1):
                    if verbose: print(f"[refit] {i}/{len(tasks)} start: groups={len(key)}",flush=True)
                    cache[key]=_refit(D,*args)
                    if verbose: print(f"[refit] {i}/{len(tasks)} done: {criterion}={cache[key][1].get(criterion,float('nan')):.8g}",flush=True)
            refit_seconds+=time.perf_counter()-t0
            if event: event('refit complete',len(tasks),len(tasks))
            if verbose:
                valid_round=[(row,cache[key][1]) for row,_,key in entries if key is not None and cache[key][1]['status']=='ok']
                if valid_round:
                    br,bi=min(valid_round,key=lambda e:e[1][criterion])
                    print(f"[round {round_id}] best alpha={br['alpha']:.8g}, {criterion}={bi[criterion]:.8g}, groups={len(br['active_groups'])}, valid={len(valid_round)}/{len(entries)}",flush=True)
                else: print(f"[round {round_id}] no valid PLIC",flush=True)
            if round_id==refine_rounds: break
            ordered=sorted(entries,key=lambda e:-e[0]['alpha'])
            good=[i for i,(_,_,key) in enumerate(ordered) if key is not None and cache[key][1]['status']=='ok']
            if not good: break
            best_value=min(cache[ordered[i][2]][1][criterion] for i in good)
            # Rank intervals by global-best boundary, other local minima,
            # then changes in support. Never assume a unimodal criterion.
            values={i:cache[ordered[i][2]][1][criterion] for i in good}
            best_ids={i for i in good if values[i]==best_value}
            boundaries={i for i in best_ids if i-1 not in best_ids or i+1 not in best_ids}
            local={i for i in good if values[i]<=values.get(i-1,float('inf')) and values[i]<=values.get(i+1,float('inf')) and (values[i]<values.get(i-1,float('inf')) or values[i]<values.get(i+1,float('inf')))}
            def nearby(indices):
                return {j for i in indices for j in range(max(0,i-refine_window),min(len(ordered)-1,i+refine_window))}
            primary=nearby(boundaries); secondary=nearby(local)
            def changes(j):
                return len(set(ordered[j][2] or ()) ^ set(ordered[j+1][2] or ()))
            candidates=primary|secondary|{j for j in range(len(ordered)-1) if changes(j)}
            intervals=sorted(candidates,key=lambda j:(0 if j in primary else 1 if j in secondary else 2, min(values.get(j,float('inf')),values.get(j+1,float('inf'))) if j in primary or j in secondary else -changes(j),-changes(j),j))[:refine_max_intervals]
            seen={e[0]['alpha'] for e in ordered}; added=set()
            for j in intervals:
                hi,lo=ordered[j][0]['alpha'],ordered[j+1][0]['alpha']
                grid=np.geomspace(hi,lo,refine_points+2) if lo>0 else np.linspace(hi,lo,refine_points+2)
                added.update(float(v) for v in grid[1:-1] if lo<v<hi and v not in seen)
            if not added: break
            jobs=list(enumerate(sorted(added,reverse=True),start=next_index)); next_index+=len(jobs)
        entries.sort(key=lambda e:-e[0]['alpha'])
        alphas=np.array([e[0]['alpha'] for e in entries])
        for i,(row,_,_) in enumerate(entries): row['index']=i
        histories=[]; rows=[]; path=np.stack([e[1] for e in entries]); refits=np.full_like(path,np.nan)
        for row,theta,key in entries:
            if key is not None:
                t,info=cache[key]; row.update(info)
                if t is not None: refits[row['index']]=0.; refits[row['index'],unique[key]]=t
            histories.append(row.pop('_history',None)); rows.append(row)
            if progress: progress(row)
    valid=[i for i,r in enumerate(rows) if r['status']=='ok']; best=min(valid,key=lambda i:rows[i][criterion]) if valid else -1
    result=SelectionResult(alphas,lm,path,refits,rows,best,criterion)
    result.histories=histories
    result.timing=dict(mode=mode,path_solver=path_solver,relative_tol=relative_tol,devices=list(devices),setup_seconds=setup_seconds,path_seconds=path_seconds,refit_seconds=refit_seconds,elapsed_seconds=time.perf_counter()-start,unique_supports=len(unique),path_iterations=sum(r.get('path_iterations',0) for r in rows),refit_iterations=sum(info.get('refit_iterations',0) for _,info in cache.values()),worker_task_seconds=sum(r['path_seconds'] for r in rows)+sum(info['refit_seconds'] for _,info in cache.values()))
    for name in ('path_newton_iterations','path_newton_attempts','path_inner_iterations'):
        result.timing[name]=sum(r.get(name,0) for r in rows)
    for name in ("refit_optimize_seconds","plic_pair_seconds","plic_hac_seconds","plic_solve_seconds","plic_politis_seconds","refit_save_seconds"):
        result.timing[name+"_worker_sum"]=sum(info.get(name,0.) for _,info in cache.values())
    for k in ('process_peak_rss_bytes','cuda_peak_allocated_bytes','cuda_peak_reserved_bytes'):
        values=[r.get('path_'+k) for r in rows]+[info.get('refit_'+k) for _,info in cache.values()]
        result.timing[k]=max((v for v in values if v is not None),default=None)
    return result
