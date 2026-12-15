"""Check independent feature extraction and the global decimation grid without EEG files."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from examples.human_eeg import make_eeg
from examples.neural_data import NeuralDataset, extract_phase, extract_pac


@pytest.mark.parametrize('mode', ['phase-phase', 'phase-amplitude'])
@pytest.mark.parametrize('stride', [1, 10])
def test_epoch_preprocessing_order(monkeypatch, tmp_path, mode, stride):
    # Length intentionally not divisible by 10 to distinguish the sampling grids.
    rng = np.random.default_rng(8)
    ds = NeuralDataset('synthetic', rng.normal(size=(10, 5, 1003)),
                       ['a','b','c','d','e'], 250)
    monkeypatch.setattr(make_eeg, 'load_human_eeg', lambda *args, **kw: ds)
    monkeypatch.setattr(make_eeg, 'human_channel_indices', lambda *args: list(range(5)))
    output = tmp_path / 'data.npy'
    args = ['make_eeg.py','--data-dir',str(tmp_path),'--patient','2','--state','000',
            '--trials',*map(str,range(10)), '--mode',mode,'--stride',str(stride),'--phase-band','4','8','--output',str(output)]
    if mode == 'phase-amplitude':
        args += ['--amplitude-band','25','45']
    monkeypatch.setattr(sys, 'argv', args)
    make_eeg.main()
    # Extract one epoch at a time as an independent reference.
    parts = []
    for i in range(10):
        if mode == 'phase-phase':
            phase, _ = extract_phase(ds, [4,8], trials=[i], edge_seconds=0)
            parts.append(phase[0])
        else:
            result = extract_pac(ds, [4,8], [25,45], trials=[i], edge_seconds=0)
            parts.append(result.matrix())
    expected = np.concatenate(parts,axis=0)[::stride]
    np.testing.assert_allclose(np.load(output), expected)
    meta = json.loads((tmp_path/'data_info.json').read_text())
    offsets = [(i*1003+stride-1)//stride for i in range(11)]
    assert meta['trial_offsets'] == offsets
    assert meta['trial_lengths'] == np.diff(offsets).tolist()
    assert meta['samplerate'] == 250/stride
    assert meta['stride_scope'] == 'concatenated'


@pytest.mark.parametrize('mode,dim', [('phase-phase',19), ('phase-amplitude',5)])
def test_default_eeg_generator_2500_points(monkeypatch,tmp_path,mode,dim):
    rng=np.random.default_rng(3)
    ds=NeuralDataset('synthetic',rng.normal(size=(2,dim,2500)),[str(i) for i in range(dim)],250)
    monkeypatch.setattr(make_eeg,'load_human_eeg',lambda *args,**kw:ds)
    monkeypatch.setattr(make_eeg,'human_channel_indices',lambda *args:list(range(dim)))
    output=tmp_path/'data.npy'
    monkeypatch.setattr(sys,'argv',['make_eeg.py','--data-dir',str(tmp_path),'--patient','2','--state','000','--dim',str(dim),'--mode',mode,'--output',str(output)])
    make_eeg.main()
    assert np.load(output).shape==(2500,dim*(2 if mode=='phase-amplitude' else 1))
    meta=json.loads((tmp_path/'data_info.json').read_text())
    assert meta['trials']==[0]
    assert meta['edge_samples']==0
    assert meta['stride']==1
