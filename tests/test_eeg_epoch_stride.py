"""Check independent feature extraction and the within-epoch decimation grid without EEG files."""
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
            '--epoch-indices',*map(str,range(10)), '--mode',mode,'--stride',str(stride),'--phase-band','4','8','--output',str(output)]
    if mode == 'phase-amplitude':
        args += ['--amplitude-band','25','45']
    monkeypatch.setattr(sys, 'argv', args)
    make_eeg.main()
    # Extract one epoch at a time as an independent reference.
    parts = []
    for i in range(10):
        if mode == 'phase-phase':
            phase, _ = extract_phase(ds, [4,8], epoch_indices=[i], edge_seconds=0)
            parts.append(phase[0])
        else:
            result = extract_pac(ds, [4,8], [25,45], epoch_indices=[i], edge_seconds=0)
            parts.append(result.matrix())
    expected = np.stack(parts,axis=0)[:,::stride,:]
    np.testing.assert_allclose(np.load(output), expected)
    meta = json.loads((tmp_path/'data_info.json').read_text())
    assert 'epoch_offsets' not in meta
    assert meta['epoch_lengths'] == [expected.shape[1]] * 10
    assert meta['n_epochs'] == 10
    assert meta['concatenated_epochs'] is False
    assert meta['samplerate'] == 250/stride
    assert meta['stride_scope'] == 'within_epoch'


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
    assert meta['epoch_indices']==[0]
    assert meta['edge_samples']==0
    assert meta['stride']==1

@pytest.mark.parametrize('opts, expected', [(['--n-epochs','all'], [0,1,2,3]), (['--start-epoch','2','--n-epochs','all'], [2,3]), (['--epoch-indices','3','0'], [3,0])])
def test_epoch_selection_generator(monkeypatch, tmp_path, opts, expected):
    ds = NeuralDataset('synthetic', np.random.default_rng(5).normal(size=(4,5,500)),
                       list('abcde'), 250, metadata={'epoch_selection':[1,3,5,7]})
    monkeypatch.setattr(make_eeg, 'load_human_eeg', lambda *a, **kw: ds)
    monkeypatch.setattr(make_eeg, 'human_channel_indices', lambda *a: list(range(5)))
    output = tmp_path/'data.npy'
    monkeypatch.setattr(sys,'argv',['make_eeg.py','--data-dir',str(tmp_path),'--patient','2','--state','000','--mode','phase-phase','--output',str(output),*opts])
    make_eeg.main()
    reference, _ = extract_phase(ds,[.5,1.5],epoch_indices=expected,edge_seconds=0)
    np.testing.assert_allclose(np.load(output), reference)
    meta = json.loads((tmp_path/'data_info.json').read_text())
    assert meta['epoch_indices'] == expected
    assert meta['selected_source_epochs'] == [1+2*i for i in expected]

@pytest.mark.parametrize('kwargs', [dict(start_epoch=4,n_epochs='all'),dict(start_epoch=3,n_epochs=2),dict(epoch_indices=[1,1]),dict(epoch_indices=[]),dict(epoch_indices=[4]),dict(epoch_indices=[0],n_epochs=1),dict(start_epoch=-1)])
def test_invalid_epoch_selection(kwargs):
    from examples.epoch_selection import selection
    with pytest.raises(ValueError):
        selection(**kwargs, available=4)
