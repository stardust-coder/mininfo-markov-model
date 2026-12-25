"""Shared example output convention; no estimation here."""
import json
from pathlib import Path
import numpy as np
import hashlib

def save_data(x, info, truth=None, output=Path('data.npy')):
    output=Path(output)
    if output.suffix != ".npy": raise ValueError("Output must end in .npy")
    x=np.asarray(x)
    if x.ndim not in (2,3) or not np.isfinite(x).all() or min(x.shape)<1:
        raise ValueError('Expected finite (time, features) or (series, time, features) array')
    output.parent.mkdir(parents=True,exist_ok=True)
    np.save(output,x)
    info={**info,'shape':list(x.shape),'data_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    meta=output.with_name('data_info.json' if output.name=='data.npy' else output.stem+'_info.json')
    if truth is not None:
        path=output.with_name('true_graph.npy' if output.name=='data.npy' else output.stem+'_true_graph.npy')
        np.save(path,truth); info['true_graph']=path.name
    meta.write_text(json.dumps(info,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
    print(f'{output}: {x.shape}')
