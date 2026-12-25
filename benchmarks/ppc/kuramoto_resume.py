"""CSV checkpoint handling for sequential Kuramoto replications."""
import csv
import json
from contextlib import contextmanager
import fcntl


@contextmanager
def output_lock(path):
    # Keep the inode stable; a persistent empty lock file is harmless.
    with (path / '.run.lock').open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another process is using this output directory') from exc
        yield


def restore(out, cfg, resume):
    entries = {p.name for p in out.iterdir()} - {'.run.lock'}
    if not entries:
        return []
    if not resume:
        raise ValueError('Output directory must be empty; use --resume')
    if not (out / 'config.json').is_file():
        raise ValueError('Missing config.json; cannot resume safely')
    saved = json.loads((out / 'config.json').read_text())
    if {k:v for k,v in saved.items() if k != 'method_configs'} != {k:v for k,v in cfg.items() if k != 'method_configs'}:
        raise ValueError('Experiment settings differ; use a new output directory')
    cfg['method_configs'] = saved['method_configs']
    rows = []
    if (out / 'per_seed.csv').exists():
        with (out / 'per_seed.csv').open(newline='') as f:
            seen = set()
            for row in csv.DictReader(f):
                row = {k:v for k,v in row.items() if v not in ('', None)}
                row['seed'] = int(row['seed'])
                key = (row['seed'], row['method'])
                if key in seen or key[0] not in cfg['seeds'] or key[1] not in cfg['methods'] or row['status'] not in ('ok','failed'):
                    raise ValueError('Invalid or duplicate checkpoint row')
                if row['status'] == 'ok' and row['method'] not in cfg['method_configs']:
                    raise ValueError('Missing fitted method configuration')
                seen.add(key)
                rows.append(row)
    return rows


def replace_row(rows, row):
    key = (int(row['seed']), row['method'])
    rows[:] = [r for r in rows if (int(r['seed']), r['method']) != key]
    rows.append(row)
    rows.sort(key=lambda r: (int(r['seed']), r['method']))
