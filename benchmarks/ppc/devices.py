"""AR-TG target-wise parallelism (one sequential queue per device)."""
from concurrent.futures import ThreadPoolExecutor

def parse_devices(value):
    ds=tuple(v.strip() for v in value.split(',')) if isinstance(value,str) else tuple(value)
    if not ds or len(set(ds))!=len(ds) or any(d!='cpu' and not (d.startswith('cuda:') and d[5:].isdigit()) for d in ds):
        raise ValueError('DEVICES must be cpu or comma-separated unique cuda:N devices')
    if 'cpu' in ds and len(ds)>1: raise ValueError('Do not mix CPU and CUDA devices')
    return ds

def assigned_devices(value,p):
    ds=parse_devices(value)
    return [ds[i%len(ds)] for i in range(p)]

def target_map(funs,fn):
    queues={}
    for i,f in enumerate(funs): queues.setdefault(getattr(f,'device','cpu'),[]).append(i)
    if len(queues)<=1: return [fn(i) for i in range(len(funs))]
    def worker(ids): return [(i,fn(i)) for i in ids]
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        pairs=[pair for batch in pool.map(worker,queues.values()) for pair in batch]
    return [v for i,v in sorted(pairs,key=lambda pair:pair[0])]
