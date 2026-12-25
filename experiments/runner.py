"""Configuration-driven orchestration. Estimators remain in their existing modules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
try:
    import tomllib
except ImportError:  # Python 3.9/3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'
LABELS = dict(mimm='MIMM', mimm_sparse='MIMM-Sparse', mimm_dense='MIMM-Dense', artg_dense='AR-TG-Dense', artg_sparse='AR-TG-Sparse',
              artg_dense_te='AR-TG-Dense-TE', artg_sparse_te='AR-TG-Sparse-TE',
              fourier_var='Fourier-VAR', phase_dynamics='Phase-Dynamics',
              plv='PLV', pli='PLI', phase_te='Phase-TE')


def load_config(path):
    path = Path(path)
    with path.open('rb') as f:
        cfg = tomllib.load(f)
    if 'extends' in cfg:
        base = load_config(path.parent / cfg.pop('extends'))
        for key, value in cfg.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key].update(value)
            else:
                base[key] = value
        return base
    return cfg


from examples.epoch_selection import selection_options, epoch_count


def value(key, default):
    return os.environ.get(key) or str(default)


def surrogate_env(cfg):
    """Explicit TOML settings take precedence over legacy config keys."""
    spec=cfg.get('surrogate',{}); env=cfg.get('env',{})
    if spec.get('method','circular_shift')!='circular_shift':
        raise ValueError('Only circular_shift surrogates are supported')
    return dict(N_SURROGATES=spec.get('n_surrogates',cfg.get('n_surrogates',env.get('N_SURROGATES',999))),
                SEED=spec.get('seed',env.get('SEED',0)), SIGNIFICANCE=spec.get('alpha',env.get('SIGNIFICANCE',.05)),
                CORRECTION=spec.get('correction',env.get('CORRECTION','bh')))


class Runner:
    def __init__(self, dry=False, input_path=None, extra=()):
        self.dry = dry
        self.input = input_path
        self.extra = list(extra)
        self.python = os.environ.get('PYTHON') or sys.executable

    def run(self, cmd, env=None, log=None, tolerate=False):
        cmd = [str(x) for x in cmd]
        env = env or {}
        child = os.environ.copy()
        child['PYTHON'] = self.python
        for key, val in env.items():
            if val is None:
                child.pop(key, None)
            else:
                child[key] = str(val)
        prefix = ' '.join(f'{k}={shlex.quote(str(v))}' if v is not None else f'unset:{k}' for k, v in env.items())
        print(f'{prefix} {shlex.join(cmd)}' + (f' [log: {log}]' if log else ''), flush=True)
        if self.dry:
            return 0
        if log is None:
            rc = subprocess.run(cmd, cwd=ROOT, env=child).returncode
        else:
            log = ROOT / log
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a' if tolerate else 'w', encoding='utf-8') as f:
                with subprocess.Popen(cmd, cwd=ROOT, env=child, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1) as p:
                    for line in p.stdout:
                        f.write(line)
                        f.flush()
                        print(line, end='', flush=True)
                    rc = p.wait()
        if rc and not tolerate:
            raise subprocess.CalledProcessError(rc, cmd)
        return rc

    def module(self, name, *args, **kw):
        return self.run([self.python, '-m', name, *args], **kw)

    def shell(self, name, *args, **kw):
        return self.run(['bash', f'scripts/{name}.sh', *args], **kw)

    def copy(self, source, destination):
        if self.dry:
            print(f'copy {source} -> {destination}')
        else:
            dst = ROOT / destination
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, dst)

    def parallel(self, jobs, workers):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(job) for job in jobs]
            for future in futures:
                future.result()

    def eeg(self, d, patient, state, output, stride=None):
        args = ['--data-dir', d['data_dir'], '--patient', patient, '--state', state,
                '--dim', d['dim'], '--mode', d['mode'], '--phase-band', *d['phase_band']]
        options, _ = selection_options(d)
        args += options
        if stride is not None:
            args += ['--stride', stride]
        for key in ('amplitude_band', 'normalization', 'amplitude_scale', 'edge_seconds'):
            if key in d:
                val = d[key]
                args += ['--' + key.replace('_', '-'), *(val if isinstance(val, list) else [val])]
        self.run([self.python, 'examples/human_eeg/make_eeg.py', *args, '--output', output])

    def ppc_fit(self, method, data, out, log, cfg):
        env = dict(OUTPUT=out, PYTHONUNBUFFERED=1)
        if 'artg_sparse' in cfg:
            spec = cfg['artg_sparse']
            env.update(ARTG_CRITERION=spec.get('criterion','aic'), ARTG_HAC_LAG=spec.get('hac_lag'))
        if 'surrogate' in cfg:
            env.update(surrogate_env(cfg))
        if cfg.get('kind','').startswith('representative_') or cfg.get('kind') in ('ppc_baseline', 'ppc_kuramoto'):
            env.update(ORDER=1, GROUP_MODE='edge', GROUP_WEIGHTS='unit', GROUP_WEIGHT=None, ARTG_FORM='difference', TEST_DATA=None, TE_GAP=None, TARGET_MULTIPLIER=1, SOURCE_MULTIPLIER=1, PAC_PHASE_DIFFERENCE=0)
            if method in ('plv','pli','phase_te','fourier_var','phase_dynamics'):
                env.update(DEVICES='cpu', DEVICE=None)
            elif method.startswith('artg_'):
                env['DEVICE'] = None
            env.update(surrogate_env(cfg))
        if method in ('mimm', 'mimm_sparse'):
            self.shell('run_sparse', data, env=dict(env, FEATURES='phase-difference'), log=log)
        elif method == 'mimm_dense':
            args = [] if 'mimm_threshold' not in cfg else ['--threshold', cfg['mimm_threshold']]
            self.shell('run_mimm', data, *args, env=dict(env, ESTIMATOR='dense', FEATURES='phase-difference', DEVICE=value('MIMM_DENSE_DEVICE',cfg.get('mimm_dense_device','cpu')), DEVICES=None), log=log)
        else:
            env.update(METHOD=method, ARTG_THRESHOLD=None, TE_THRESHOLD=None)
            if method == 'artg_dense':
                env['ARTG_THRESHOLD'] = cfg['artg_threshold']
            elif method in ('artg_dense_te', 'artg_sparse_te'):
                env['TE_THRESHOLD'] = cfg['te_threshold']
            self.shell('run_ppc', data, env=env, log=log)

    def ppc_compare(self, cfg, result, output, truth=None):
        args = ['--models', *(f'{LABELS[m]}={result[m]}' for m in cfg['methods'])]
        if truth is not None:
            args += ['--truth', truth]
        self.module('benchmarks.ppc.compare', *args, '--output', output)

    def ppc(self, cfg):
        d, paths = cfg['data'], cfg['paths']
        methods = cfg['methods']
        if cfg['kind'] == 'ppc_kuramoto' and 'n_seeds' in d:
            n_seeds = d['n_seeds']
            if type(n_seeds) is not int or n_seeds < 1:
                raise ValueError('n_seeds must be a positive integer')
            if not d['directed']:
                raise ValueError('Replicated Kuramoto accuracy requires directed data')
            partial = []
            for k in d['base_k']:
                for stride in d['strides']:
                    sub = f'K{k}/stride{stride}'
                    case = dict(cfg, kind='representative_accuracy', n_seeds=n_seeds,
                                output=f"{paths['results']}/replicated/{sub}",
                                mimm_threshold=cfg.get('mimm_threshold', 0.5),
                                data=dict(d, base_k=k, stride=stride))
                    try:
                        self.representative(case)
                    except subprocess.CalledProcessError as exc:
                        if exc.returncode != 3:
                            raise
                        partial.append(sub)
                        print(f'WARNING: {sub}: some fits failed; continuing sweep', file=sys.stderr, flush=True)
            if partial:
                print('Conditions with failed fits: ' + ', '.join(partial), file=sys.stderr, flush=True)
                raise SystemExit(3)
            return

        cases = []
        if cfg['kind'] == 'ppc_kuramoto':
            for k in d['base_k']:
                for stride in d['strides']:
                    sub = f'K{k}/stride{stride}'
                    data = f"{paths['data']}/{sub}/data.npy"
                    args = ['--nodes', d['nodes'], '--base-k', k, '--seed', d['seed'],
                            '--T', format(d['n_samples'] * d['dt'] * stride, 'g'), '--dt', d['dt'],
                            '--stride', stride, '--burn-in', d.get('burn_in',5000), '--edge-probability', d['edge_probability'],
                            '--noise-sigma', d['noise_sigma'], '--noise-correlation', d.get('noise_correlation', 0.), '--omega-mean', d['omega_mean'], '--omega-sd', d['omega_sd'], '--output', data]
                    if d['directed']:
                        args += ['--directed']
                    self.run([self.python, 'examples/kuramoto/make_kuramoto.py', *args])
                    cases.append((data, f"{paths['results']}/{sub}", f"{paths['logs']}/{sub}", None))
        else:
            run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
            _, label = selection_options(d)
            for stride in d['strides']:
                sub = f"patient{d['patient']:02d}/{label}_stride{stride}"
                for state in d['states']:
                    data = f"{paths['data']}/{sub}/{state}/data.npy"
                    self.eeg(d, d['patient'], state, data, stride=stride)
                    cases.append((data, f"{paths['results']}/{sub}", f"{paths['logs']}/{sub}/{run_id}", state))
        total = len(cases) * len(methods)
        count = 0
        start = time.monotonic()
        for data, result, logs, state in cases:
            if state is None:
                for name in ('true_graph.png', 'K_true.png'):
                    self.copy(f'{Path(data).parent}/figures/{name}', f'{result}/figures/{name}')
        # EEG used method-major order within stride; Kuramoto used case-major order.
        if cfg['kind'] == 'ppc_eeg':
            groups = dict.fromkeys(c[1] for c in cases)
            fits = [(c, m) for group in groups for m in methods for c in cases if c[1] == group]
        else:
            fits = [(c, m) for c in cases for m in methods]
        for (data, result, logs, state), method in fits:
            count += 1
            tick = time.monotonic()
            suffix = f'/{state}' if state is not None else ''
            print(f'[{count}/{total}] {data}: {method}', flush=True)
            self.ppc_fit(method, data, f'{result}/{method}{suffix}', f'{logs}/{method}{suffix}.log', cfg)
            print(f'Elapsed: {time.monotonic()-tick:.1f}s; total: {time.monotonic()-start:.1f}s')
        for data, result, logs, state in cases:
            suffix = f'/{state}' if state is not None else ''
            truth = f'{Path(data).parent}/true_graph.npy' if state is None else None
            self.ppc_compare(cfg, {m: f'{result}/{m}{suffix}' for m in methods},
                             f'{result}/comparison{suffix}', truth)

    def pac_eeg(self, cfg):
        d, paths = cfg['data'], cfg['paths']
        for patient in d['patients']:
            states = d['patient_states'][str(patient)]
            _, label = selection_options(d)
            sub = f'patient{patient:02d}/{label}'
            data_root = f"{paths['data']}/{sub}"
            for state in states:
                self.eeg(d, patient, state, f'{data_root}/{state}/data.npy', stride=d.get('stride', 1))

            if cfg['kind'] == 'pac_generate':
                continue
            devices = cfg['devices']
            if not devices:
                raise ValueError('At least one PAC device is required')
            for model in cfg['models']:
                for i in range(0, len(states), len(devices)):
                    jobs = []
                    for device, state in zip(devices, states[i:i+len(devices)]):
                        data = f'{data_root}/{state}/data.npy'
                        env = dict(MODEL=model, DEVICE=device, OUTPUT=f"{paths['results']}/{sub}/model{model}/{state}")
                        jobs.append(lambda data=data, env=env: self.shell('run_pac', data, env=env))
                    self.parallel(jobs, len(devices))
        if cfg['kind'] == 'pac_generate' and cfg.get('describe'):
            _, label = selection_options(d)
            path = f"{paths['data']}/patient{d['patients'][0]:02d}/{label}/{d['patient_states'][str(d['patients'][0])][0]}/data.npy"
            if not self.dry:
                import numpy as np
                x = np.load(ROOT / path)
                a = x[..., d['dim']:].reshape(-1, d['dim'])
                print('Shape:', x.shape, '\nMean:', a.mean(axis=0), '\nStd:', a.std(axis=0), '\nMax:', a.max(axis=0))

    def pac_mimm(self, cfg):
        for order in cfg['orders']:
            for state in cfg['states']:
                _, label = selection_options(cfg)
                sub = f"patient{cfg['patient']:02d}/{label}/{state}"
                self.shell('run_sparse', f"{cfg['paths']['data']}/{sub}/data.npy",
                           env=dict(FEATURES='phase-amplitude', ORDER=order, GROUP_MODE='edge-lag',
                                    OUTPUT=f"{cfg['paths']['results']}/{sub}/d{order}"))

    def ridge(self, cfg):
        raise ValueError('Ridge sweep is disabled while MIMM ridge regularization is removed')

    def sparse_flags(self, env):
        child = dict(os.environ, **env)
        result = subprocess.run(['bash', '-c', 'source scripts/common.sh; printf "%s\\0" "${SPARSE[@]}"'],
                                cwd=ROOT, env=child, check=True, stdout=subprocess.PIPE)
        return result.stdout.decode().rstrip('\0').split('\0')

    def simulation(self, cfg, override=None, extra=None):
        env = {k: str(v) for k, v in (override or {}).items()}
        if cfg.get('threads', True):
            for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                env.setdefault(key, value(key, '1'))
            env['PYTHONUNBUFFERED'] = '1'
        args = list(cfg.get('args', []))
        for flag, spec in cfg.get('options', {}).items():
            key, default = spec
            if default == '@input':
                if not self.input:
                    raise ValueError('This config requires --input PATH')
                default = self.input
            if default == '@input/hac_comparison' or default == '@input/politis_comparison':
                if not self.input:
                    raise ValueError('This config requires --input PATH')
                default = f'{self.input}/{default.split("/")[1]}'
            val = env.get(key) or value(key, default)
            args += [flag, val] if flag else [val]
        for flag, spec in cfg.get('flags', {}).items():
            key, default = spec
            if (env.get(key) or value(key, default)) == '1':
                args.append(flag)
        if cfg.get('sparse'):
            args += ['--', *self.sparse_flags(env)]
        if cfg.get('requires_input'):
            if not self.input:
                raise ValueError('This config requires --input PATH')
            args.insert(0, self.input)
        self.module(cfg['module'], *args, *(self.extra if extra is None else extra), env=env)

    def asymptotic(self, cfg):
        sizes = value('SAMPLE_SIZES', ' '.join(map(str, cfg['sizes']))).split()
        root = value('OUTPUT', cfg['output'])
        mc = load_config(CONFIGS / 'simulation/plic_mc.toml')
        for n in sizes:
            self.simulation(mc, dict(QUICK='0', N_STEPS=n, OUTER=value('OUTER', cfg['outer']),
                                     INNER=value('INNER', cfg['inner']), SAVE_LEVEL='full', OUTPUT=f'{root}/n_{n}'))
        env = {k: value(k, '1') for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
        env['PYTHONUNBUFFERED'] = '1'
        self.module('experiments.plic_asymptotic', root, '--sizes', *sizes, env=env)

    def representative(self, cfg):
        """Independent-epoch EEG or single-seed / replicated Kuramoto presets."""
        d = cfg['data']
        methods = cfg['methods']
        root = cfg['output']
        if cfg['kind'] == 'representative_accuracy':
            args = ['--output', root, '--n-seeds', cfg['n_seeds'], '--methods', *methods,
                    '--allow-repeated-graphs', '--n-surrogates', surrogate_env(cfg)['N_SURROGATES'], '--correction', surrogate_env(cfg)['CORRECTION'], '--surrogate-seed', surrogate_env(cfg)['SEED'], '--significance', surrogate_env(cfg)['SIGNIFICANCE'], '--mimm-threshold', cfg['mimm_threshold'],
                    '--artg-threshold', cfg['artg_threshold'], '--te-threshold', cfg['te_threshold']]
            for k in ('nodes', 'base_k', 'stride', 'n_samples', 'dt', 'edge_probability', 'noise_sigma', 'omega_mean', 'omega_sd'):
                args += ['--'+k.replace('_','-'), d[k]]
            args += ['--burn-in', d.get('burn_in',5000), '--noise-correlation', d.get('noise_correlation', 0.)]
            if cfg.get('resume', False):
                args.append('--resume')
            spec = cfg.get('artg_sparse', {})
            env = dict(ARTG_CRITERION=spec.get('criterion','aic'), ARTG_HAC_LAG=spec.get('hac_lag')) if 'artg_sparse' in cfg else None
            self.module('benchmarks.ppc.kuramoto_accuracy', *args, env=env)
            return
        if cfg['kind'] == 'representative_kuramoto':
            sub = f"{root}/seed{d['seed']}"
            data = f'{sub}/input/data.npy'
            self.run([self.python, 'examples/kuramoto/make_kuramoto.py', '--nodes', d['nodes'],
                      '--base-k', d['base_k'], '--seed', d['seed'], '--T', d['n_samples']*d['dt']*d['stride'],
                      '--dt', d['dt'], '--stride', d['stride'], '--burn-in', d.get('burn_in',5000), '--edge-probability', d['edge_probability'],
                      '--noise-sigma', d['noise_sigma'], '--noise-correlation', d.get('noise_correlation', 0.), '--omega-mean', d['omega_mean'], '--omega-sd', d['omega_sd'], '--directed', '--output', data])
            self.ppc_fit('mimm_sparse', data, f'{sub}/mimm_sparse', f'{sub}/logs/mimm_sparse.log', cfg)
            self.ppc_compare(cfg, {'mimm_sparse':f'{sub}/mimm_sparse'},
                             f'{sub}/comparison', f'{sub}/input/true_graph.npy')
            return
        patient, state = d['patient'], d['state']
        if patient < 1 or not state.isdigit() or len(state)!=3:
            raise ValueError('Expected positive patient and three-digit state')
        _, label = selection_options(d)
        stride = d['stride']
        if type(stride) is not int or stride < 1:
            raise ValueError('stride must be a positive integer')
        selected = cfg.get('band', 'all').lower().replace('-', '_')
        if selected != 'all' and selected not in cfg['bands']:
            raise ValueError(f"Unknown band {selected!r}; choose all or {', '.join(cfg['bands'])}")
        for band, spec in cfg['bands'].items():
            if selected != 'all' and band != selected:
                continue
            sub = f'{root}/patient{patient:02d}/state{state}/{label}_stride{stride}/{band}'
            data = f'{sub}/input/data.npy'
            self.eeg(dict(d, **spec), patient, state, data, stride=stride)
            outputs = {m:f'{sub}/{m}' for m in methods}
            for m in methods:
                out, log = outputs[m], f'{sub}/logs/{m}.log'
                if d['mode']=='phase-phase':
                    self.ppc_fit(m, data, out, log, cfg)
                elif m=='mimm_sparse':
                    self.shell('run_mimm', data, env=dict(ESTIMATOR='sparse', FEATURES='phase-amplitude', ORDER=1, GROUP_MODE='edge-lag', OUTPUT=out), log=log)
                elif m=='mimm_dense':
                    self.shell('run_mimm', data, '--threshold', cfg['mimm_threshold'], env=dict(ESTIMATOR='dense', FEATURES='phase-amplitude', ORDER=1, DEVICE=value('MIMM_DENSE_DEVICE','cpu'), DEVICES=None, OUTPUT=out), log=log)
                elif m.startswith('model'):
                    self.shell('run_pac_experimental', data, env=dict(MODEL=m[5:], DEVICE=value('PAC_DEVICE','cuda:0'), OUTPUT=out), log=log)
                else:
                    self.shell('run_pac_baseline', data, env=dict(cfg.get('env',{}), **surrogate_env(cfg), METHOD=m, OUTPUT=out), log=log)
            if len(methods)>1:
                if d['mode']=='phase-phase':
                    self.ppc_compare(cfg, outputs, f'{sub}/comparison')
                else:
                    self.module('benchmarks.pac.compare', '--models', *(f'{m}={outputs[m]}' for m in methods), '--output', f'{sub}/comparison')

    def execute(self, cfg):
        kind = cfg['kind']
        if self.extra and kind not in ('simulation', 'plic_asymptotic', 'harmonic'):
            raise ValueError('Extra CLI arguments are supported only for simulation/asymptotic/harmonic configs')
        if kind.startswith('representative_'):
            self.representative(cfg)
        elif kind in ('ppc_kuramoto', 'ppc_eeg'):
            self.ppc(cfg)
        elif kind in ('pac_generate', 'pac_many'):
            self.pac_eeg(cfg)
        elif kind == 'ppc_baseline':
            if not self.input:
                raise ValueError('PPC baseline requires --input PATH')
            outputs = {m: f"{cfg['output']}/{m}" for m in cfg['methods']}
            for method, out in outputs.items():
                self.ppc_fit(method, self.input, out, f"{cfg['output']}/logs/{method}.log", cfg)
            self.ppc_compare(cfg, outputs, f"{cfg['output']}/comparison")
        elif kind == 'pac_baseline':
            if not self.input:
                raise ValueError('PAC baseline requires --input PATH')
            for method in cfg['methods']:
                self.shell('run_pac_baseline', self.input, env=dict(cfg.get('env', {}), **surrogate_env(cfg), METHOD=method, OUTPUT=f"{cfg['output']}/{method}"))
        elif kind == 'pac_mimm':
            self.pac_mimm(cfg)
        elif kind == 'ridge':
            self.ridge(cfg)
        elif kind == 'simulation':
            self.simulation(cfg)
        elif kind == 'plic_asymptotic':
            self.asymptotic(cfg)
        elif kind == 'harmonic':
            self.shell('run_sparse', self.input or cfg['data'], *self.extra, env=cfg['env'])
        else:
            raise ValueError(f'Unknown experiment kind: {kind}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume replicated Kuramoto accuracy runs')
    parser.add_argument('--input', help='Input file/directory, relative to repository root')
    # split explicitly to avoid argparse REMAINDER consuming --dry-run / --input
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        i = argv.index('--')
        extra, argv = argv[i+1:], argv[:i]
    parser.add_argument('--participant', type=int, help='Override patient ID for representative EEG')
    parser.add_argument('--state', help='Override three-digit recording state for representative EEG')
    parser.add_argument('--start-epoch', type=int, help='First zero-based epoch for representative EEG')
    parser.add_argument('--epoch-indices', type=int, nargs='+', help='Explicit zero-based epoch positions')
    parser.add_argument('--n-epochs', type=epoch_count, help='Number of consecutive epochs or all (default from TOML)')
    parser.add_argument('--stride', type=int, help='Keep every stride-th sample within each epoch')
    parser.add_argument('--band', help='Representative EEG band: all, alpha, beta, gamma, slow-alpha or theta-gamma')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.resume:
        if not (cfg['kind'] == 'representative_accuracy' or (cfg['kind'] == 'ppc_kuramoto' and 'n_seeds' in cfg['data'])):
            parser.error('--resume requires replicated Kuramoto configuration')
        cfg['resume'] = True
    overrides = {'patient':args.participant, 'state':args.state, 'start_epoch':args.start_epoch, 'epoch_indices':args.epoch_indices, 'n_epochs':args.n_epochs, 'stride':args.stride}
    if args.band is not None or any(v is not None for v in overrides.values()):
        if cfg['kind'] != 'representative_eeg': parser.error('EEG overrides require a representative EEG config')
        if args.participant is not None and args.participant != cfg['data']['patient'] and args.state is None: parser.error('Specify --state when changing participant')
        if args.epoch_indices is not None:
            if args.start_epoch is not None or args.n_epochs is not None:
                parser.error('--epoch-indices cannot be combined with --start-epoch or --n-epochs')
            for key in ('start_epoch', 'n_epochs'):
                cfg['data'].pop(key, None)
        elif args.start_epoch is not None or args.n_epochs is not None:
            cfg['data'].pop('epoch_indices', None)
        cfg['data'].update({k:v for k,v in overrides.items() if v is not None})
        if args.band is not None:
            cfg['band'] = args.band
    try:
        Runner(args.dry_run, args.input, extra).execute(cfg)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
