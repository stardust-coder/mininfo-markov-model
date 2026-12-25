"""Regression checks for the migrated experiment plans (no GPU or EEG data)."""
from collections import Counter
from pathlib import Path
import os
import subprocess
from unittest.mock import patch

import pytest

from experiments.runner import CONFIGS, ROOT, LABELS, Runner, load_config


class RecordingRunner(Runner):
    def __init__(self, **kw):
        super().__init__(dry=True, **kw)
        self.calls = []
        self.copies = []

    def run(self, cmd, **kw):
        self.calls.append(([str(x) for x in cmd], kw))
        return 0

    def copy(self, source, destination):
        self.copies.append((source, destination))

    def parallel(self, jobs, workers):
        for job in jobs:
            job()


@pytest.mark.parametrize("nodes", [5, 19])
def test_ppc_kuramoto_plan(nodes):
    r = RecordingRunner()
    cfg = load_config(CONFIGS / f'ppc/kuramoto{nodes}_coupling_sweep.toml')
    assert 'comparison_order' not in cfg
    r.execute(cfg)
    assert r.calls[0][0][r.calls[0][0].index('--nodes')+1] == str(nodes)
    assert r.calls[0][0][r.calls[0][0].index('--burn-in')+1] == '5000'
    assert all(float(cmd[cmd.index('--noise-sigma')+1]) == 2.0 for cmd, _ in r.calls if '--noise-sigma' in cmd)
    assert len(r.calls) == 50  # 5 generate + 40 fit + 5 compare
    assert len(r.copies) == 10
    fits = [(cmd, kw) for cmd, kw in r.calls if cmd[0] == 'bash']
    assert Counter(kw['env'].get('METHOD', 'mimm') for _, kw in fits) == dict.fromkeys(load_config(CONFIGS / f'ppc/kuramoto{nodes}_coupling_sweep.toml')['methods'], 5)
    assert fits[0][0][-1] == f'data/kuramoto{nodes}_coupling_sweep/K1/stride10/data.npy'
    dense = next(kw['env'] for _, kw in fits if kw['env'].get('METHOD') == 'artg_dense')
    assert dense['ARTG_THRESHOLD'] == 0.5 and dense['TE_THRESHOLD'] is None
    te = next(kw['env'] for _, kw in fits if kw['env'].get('METHOD') == 'artg_dense_te')
    assert te['TE_THRESHOLD'] == 0.01 and te['ARTG_THRESHOLD'] is None
    assert '--truth' in r.calls[-1][0]
    assert [kw['env'].get('METHOD', 'mimm') for _, kw in fits] == cfg['methods'] * 5
    compares = [cmd for cmd, _ in r.calls if 'benchmarks.ppc.compare' in cmd]
    assert len(compares) == 5
    for cmd in compares:
        assert [arg.split('=', 1)[0] for arg in cmd[cmd.index('--models')+1:cmd.index('--truth')]] == [LABELS[m] for m in cfg['methods']]


def test_simulation_env_and_extra():
    r = RecordingRunner(extra=['--foo'])
    with patch.dict(os.environ, {'DEVICES': 'cpu', 'N_STEPS': '100', 'N_ALPHAS': '8'}):
        r.execute(load_config(CONFIGS / 'simulation/phase_chain.toml'))
    cmd = r.calls[0][0]
    assert cmd[cmd.index('--n-steps') + 1] == '100'
    assert cmd[cmd.index('--devices') + 1] == 'cpu'
    assert cmd[cmd.index('--n-alphas') + 1] == '8'
    assert cmd[-1] == '--foo'


def test_ridge_failure_is_reported():
    class Failed(RecordingRunner):
        def run(self, cmd, **kw):
            super().run(cmd, **kw)
            return int(cmd[0] == 'bash')
    r = Failed(input_path='data.npy')
    with patch.dict(os.environ, {'DEVICES': 'cpu', 'RIDGES': '0'}):
        with pytest.raises(RuntimeError, match='ridge jobs failed'):
            r.execute(load_config(CONFIGS / 'pac/ridge_sweep.toml'))
    assert len(r.calls) == 2  # still run information diagnostics


def test_all_executable_configs_dry_run(tmp_path):
    # The runner must not create outputs, even when data does not exist.
    for config in CONFIGS.glob('*/*.toml'):
        if config.name == 'common.toml':
            continue
        # Exercise every resolved configuration in-process; separate tests below
        # cover the shell/CLI entry point without repeatedly importing Python.
        Runner(dry=True, input_path=str(tmp_path / 'missing.npy')).execute(load_config(config))
    assert not list(tmp_path.iterdir())


def test_optional_mimm_and_pac_baseline_plans():
    r = RecordingRunner(input_path='pac.npy')
    r.execute(load_config(CONFIGS / 'pac/baselines.toml'))
    assert [kw['env']['METHOD'] for _,kw in r.calls] == ['tort_mi','glm_cfc']
    r = RecordingRunner()
    r.ppc_fit('mimm_dense','data.npy','out','log',{'mimm_threshold':0.4})
    assert r.calls[0][0][-2:] == ['--threshold','0.4']
    assert r.calls[0][1]['env']['ESTIMATOR']=='dense'


@pytest.mark.parametrize('name,dim,bands,methods', [
    ('ppc_eeg_sparse', 19, 3, 1), ('ppc_eeg_all',19,3,11),
    ('pac_eeg_sparse',5,2,1), ('pac_eeg_all',5,2,9),
])
def test_representative_eeg_plan(name,dim,bands,methods):
    cfg=load_config(CONFIGS / f'representative/{name}.toml')
    cfg['data'].update(patient=3,state='003',start_epoch=1)
    r=RecordingRunner()
    r.execute(cfg)
    generations=[cmd for cmd,kw in r.calls if 'examples/human_eeg/make_eeg.py' in cmd]
    fits=[(cmd,kw) for cmd,kw in r.calls if cmd[0]=='bash']
    assert len(generations)==bands and len(fits)==bands*methods
    for cmd in generations:
        assert cmd[cmd.index('--dim')+1]==str(dim)
        epochs = 'all'
        assert cmd[cmd.index('--start-epoch')+1:cmd.index('--stride')]==['1','--n-epochs','all']
        assert cmd[cmd.index('--edge-seconds')+1]=='0'
        assert cmd[cmd.index('--stride')+1]=='1'
        assert f'/epochs{epochs}_stride1/' in cmd[-1]
        assert cmd[cmd.index('--patient')+1]=='3'
        assert cmd[cmd.index('--state')+1]=='003'
        assert '/patient03/state003/epoch01/' in cmd[-1]
    if name=='ppc_eeg_all':
        assert all(kw['env']['DEVICES']=='cpu' for cmd,kw in fits if kw['env'].get('METHOD') in ('plv','pli','phase_te','fourier_var','phase_dynamics'))
        assert len([cmd for cmd,kw in r.calls if 'benchmarks.ppc.compare' in cmd])==3
    if name=='pac_eeg_all':
        assert len([cmd for cmd,kw in r.calls if 'benchmarks.pac.compare' in cmd])==2
        assert len([cmd for cmd,kw in fits if kw['env'].get('METHOD')=='glm_cfc'])==2


@pytest.mark.parametrize('nodes',[5,19])
def test_representative_kuramoto_plan(nodes):
    r=RecordingRunner()
    r.execute(load_config(CONFIGS / f'representative/kuramoto{nodes}_sparse.toml'))
    assert len(r.calls)==3
    cmd=r.calls[0][0]
    assert '--directed' in cmd and cmd[cmd.index('--nodes')+1]==str(nodes)
    assert cmd[cmd.index('--seed')+1]=='42'
    assert float(cmd[cmd.index('--T')+1])==250
    assert cmd[cmd.index('--stride')+1]=='10'
    assert cmd[cmd.index('--burn-in')+1]=='5000'
    assert float(cmd[cmd.index('--base-k')+1])==5.0
    assert float(cmd[cmd.index('--noise-sigma')+1])==2.0
    assert float(cmd[cmd.index('--omega-mean')+1])==2*__import__('math').pi
    assert float(cmd[cmd.index('--omega-sd')+1])==1.0
    r=RecordingRunner()
    r.execute(load_config(CONFIGS / f'representative/kuramoto{nodes}_all.toml'))
    assert len(r.calls)==1
    cmd=r.calls[0][0]
    assert cmd[cmd.index('--nodes')+1]==str(nodes)
    assert cmd[cmd.index('--n-seeds')+1]=='30'
    assert cmd[cmd.index('--n-samples')+1]=='2500'
    assert cmd[cmd.index('--stride')+1]=='10'
    assert cmd[cmd.index('--burn-in')+1]=='5000'
    assert float(cmd[cmd.index('--base-k')+1])==5.0
    assert float(cmd[cmd.index('--noise-sigma')+1])==2.0
    assert float(cmd[cmd.index('--omega-mean')+1])==2*__import__('math').pi
    assert float(cmd[cmd.index('--omega-sd')+1])==1.0
    assert len(cmd[cmd.index('--methods')+1:cmd.index('--allow-repeated-graphs')])==11


def test_representative_participant_cli():
    cmd=['bash','scripts/run_experiment.sh','configs/representative/ppc_eeg_sparse.toml','--dry-run','--participant','3']
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    assert p.returncode!=0 and 'Specify --state' in p.stderr
    p=subprocess.run(cmd+['--state','003','--start-epoch','1'],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==0 and '/patient03/state003/epoch01/' in p.stdout


@pytest.mark.parametrize('name,band,canonical', [
    ('ppc_eeg_sparse','gamma','gamma'),
    ('pac_eeg_sparse','theta-gamma','theta_gamma'),
    ('pac_eeg_sparse','slow_alpha','slow_alpha'),
])
def test_representative_band_and_stride_cli(name,band,canonical):
    cmd=['bash','scripts/run_experiment.sh',f'configs/representative/{name}.toml',
         '--dry-run','--band',band,'--stride','10','--start-epoch','2','--n-epochs','3']
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==0, p.stderr
    assert p.stdout.count('examples/human_eeg/make_eeg.py')==1
    assert '--start-epoch 2 --n-epochs 3 --stride 10' in p.stdout
    assert f'/epoch02/epochs3_stride10/{canonical}/' in p.stdout


@pytest.mark.parametrize('args', [['--band','theta-gamma'], ['--stride','0'], ['--n-epochs','0']])
def test_invalid_representative_eeg_options(args):
    p=subprocess.run(['bash','scripts/run_experiment.sh','configs/representative/ppc_eeg_sparse.toml',
                      '--dry-run',*args],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode!=0
    assert 'examples/human_eeg/make_eeg.py' not in p.stdout


@pytest.mark.parametrize('name,key,expected', [('kuramoto19_weak_coupling','--base-k','1.0'), ('kuramoto19_max_stat','--correction','max-stat')])
def test_ppc_sensitivity_presets(name,key,expected):
    r=RecordingRunner()
    r.execute(load_config(CONFIGS / f'ppc/{name}.toml'))
    cmd=r.calls[0][0]
    assert cmd[cmd.index(key)+1]==expected
    assert cmd[cmd.index('--n-samples')+1]=='2500'
    assert cmd[cmd.index('--n-seeds')+1]=='30'


def test_pac_single_epoch_preset():
    r=RecordingRunner()
    cfg = load_config(CONFIGS / 'representative/pac_eeg_all.toml')
    cfg['data']['n_epochs'] = 1
    r.execute(cfg)
    generations=[cmd for cmd,_ in r.calls if 'examples/human_eeg/make_eeg.py' in cmd]
    assert len(generations)==2
    for cmd in generations:
        assert cmd[cmd.index('--start-epoch')+1:cmd.index('--stride')]==['0','--n-epochs','1']
        assert cmd[cmd.index('--stride')+1]=='1'
        assert cmd[cmd.index('--edge-seconds')+1]=='0'
    assert sum(cmd[0]=='bash' for cmd,_ in r.calls)==18


def test_ppc_baselines_plan():
    r = RecordingRunner(input_path='phase.npy')
    r.execute(load_config(CONFIGS / 'ppc/baselines.toml'))
    assert len(r.calls) == 10
    assert len({kw['env']['METHOD'] for _, kw in r.calls[:-1]}) == 9
    assert all(cmd[-1] == 'phase.npy' for cmd, _ in r.calls[:-1])
    assert 'benchmarks.ppc.compare' in r.calls[-1][0]
    with pytest.raises(ValueError, match='requires --input'):
        RecordingRunner().execute(load_config(CONFIGS / 'ppc/baselines.toml'))


def test_bundled_configs_are_standalone():
    from experiments.runner import tomllib
    for path in CONFIGS.rglob('*.toml'):
        with path.open('rb') as f:
            raw = tomllib.load(f)
        assert 'extends' not in raw, path
        assert raw == load_config(path)


def test_ppc_sweep_custom_methods_order():
    cfg = load_config(CONFIGS / 'ppc/kuramoto5_coupling_sweep.toml')
    cfg['methods'] = ['pli', 'mimm', 'plv']
    cfg['data']['base_k'] = ['1']
    r = RecordingRunner()
    r.execute(cfg)
    fits = [kw['env'].get('METHOD', 'mimm') for cmd, kw in r.calls if cmd[0] == 'bash']
    assert fits == cfg['methods']
    cmd = r.calls[-1][0]
    assert [arg.split('=', 1)[0] for arg in cmd[cmd.index('--models')+1:cmd.index('--truth')]] == ['PLI', 'MIMM', 'PLV']


def test_explicit_epoch_cli():
    cmd=['bash','scripts/run_experiment.sh','configs/representative/pac_eeg_sparse.toml',
         '--dry-run','--band','slow-alpha','--epoch-indices','3','0']
    p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==0, p.stderr
    assert '--epoch-indices 3 0 --stride 1' in p.stdout
    assert '/epochs_3-0_stride1/slow_alpha/' in p.stdout
    assert '--start-epoch' not in p.stdout and '--n-epochs' not in p.stdout
    p=subprocess.run(cmd+['--n-epochs','all'],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode!=0
