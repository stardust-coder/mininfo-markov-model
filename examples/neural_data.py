"""EEG/ECoG preprocessing; time is always the last axis internally."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal
import json
import warnings
import numpy as np
from scipy import io, signal

FeatureName = Literal["raw", "band", "phase", "envelope"]
Band = tuple[float, float]


# =============================================================================
# Paths
# =============================================================================

HUMAN_DATA_DIR = Path("../data/Sedation-RestingState")
MARMOSET_DATA_DIR = Path("../data/riken-auditory-ECoG")


# =============================================================================
# Human EEG metadata
# =============================================================================

@dataclass(frozen=True)
class HumanRecordingInfo:
    file_stem: str
    state_ids: tuple[str, ...]


HUMAN_EEG_RECORDINGS: dict[int, HumanRecordingInfo] = {
    2: HumanRecordingInfo("02-2010-anest 20100210 135.", ("000", "003", "006", "014")),
    3: HumanRecordingInfo("03-2010-anest 20100211 142.", ("003", "008", "021", "026")),
    5: HumanRecordingInfo("05-2010-anest 20100223 095.", ("004", "009", "022", "027")),
    6: HumanRecordingInfo("06-2010-anest 20100224 093.", ("003", "008", "013", "026")),
    7: HumanRecordingInfo("07-2010-anest 20100226 133.", ("003", "008", "021", "027")),
    8: HumanRecordingInfo("08-2010-anest 20100301 095.", ("004", "010", "015", "028")),
    9: HumanRecordingInfo("09-2010-anest 20100301 135.", ("003", "008", "021", "026")),
    10: HumanRecordingInfo("10-2010-anest 20100305 130.", ("005", "010", "015", "028")),
    13: HumanRecordingInfo("13-2010-anest 20100322 132.", ("003", "008", "013", "026")),
    14: HumanRecordingInfo("14-2010-anest 20100324 132.", ("007", "011", "016", "031")),
    18: HumanRecordingInfo("18-2010-anest 20100331 140.", ("003", "009", "014", "027")),
    20: HumanRecordingInfo("20-2010-anest 20100414 131.", ("004", "009", "022", "027")),
    22: HumanRecordingInfo("22-2010-anest 20100415 132.", ("004", "009", "014", "015")),
    23: HumanRecordingInfo("23-2010-anest 20100420 094.", ("003", "008", "022", "027")),
    24: HumanRecordingInfo("24-2010-anest 20100420 134.", ("003", "010", "015", "028")),
    25: HumanRecordingInfo("25-2010-anest 20100422 133.", ("003", "008", "021", "026")),
    26: HumanRecordingInfo("26-2010-anest 20100507 132.", ("003", "008", "013", "026")),
    27: HumanRecordingInfo("27-2010-anest 20100823 104.", ("001", "010", "023", "028")),
    28: HumanRecordingInfo("28-2010-anest 20100824 092.", ("004", "011", "016", "029")),
    29: HumanRecordingInfo("29-2010-anest 20100921 142.", ("005", "010", "023", "028")),
}


HUMAN_EEG_ALL_CHANNELS_91: list[str] = [
    "C3", "C4", "Cz", "E10", "E101", "E102", "E103", "E105", "E106",
    "E109", "E110", "E111", "E112", "E115", "E116", "E117", "E118",
    "E12", "E123", "E13", "E15", "E16", "E18", "E19", "E2", "E20",
    "E23", "E26", "E27", "E28", "E29", "E3", "E30", "E31", "E34",
    "E35", "E37", "E39", "E4", "E40", "E41", "E42", "E46", "E47",
    "E5", "E50", "E51", "E53", "E54", "E55", "E59", "E6", "E60",
    "E61", "E65", "E66", "E67", "E7", "E71", "E72", "E76", "E77",
    "E78", "E79", "E80", "E84", "E85", "E86", "E87", "E90", "E91",
    "E93", "E97", "E98", "F3", "F4", "F7", "F8", "Fp1", "Fp2",
    "Fz", "O1", "O2", "Oz", "P3", "P4", "Pz", "T3", "T4", "T5", "T6",
]


HUMAN_EEG_CHANNEL_SETS: dict[int, list[str]] = {
    # 5: ["Fz", "C3", "Cz", "C4", "Pz"],
    5: ["F3", "Fz", "F4", "O1", "O2"],
    19: [
        "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Pz", "Cz",
    ],
    61: [
        "Fp1", "E15", "Fp2", "E26", "E23", "E16", "E3", "E2", "F7",
        "E27", "F3", "E19", "Fz", "E4", "F4", "E123", "F8", "E39",
        "E35", "E29", "E13", "E6", "E112", "E111", "E110", "E115",
        "T3", "E47", "E37", "E31", "Cz", "E80", "E87", "E98", "T4",
        "E50", "P3", "E53", "E54", "E55", "E79", "E86", "P4", "E101",
        "T5", "E59", "E60", "E67", "Pz", "E77", "E85", "E91", "T6",
        "E65", "E66", "E72", "E84", "E90", "O1", "Oz", "O2",
    ],
    91: HUMAN_EEG_ALL_CHANNELS_91,
}


HUMAN_EEG_2D_POSITIONS: dict[str, list[float]] = {
    "C3": [264.0, 776.0], "C4": [1335.0, 776.0], "Cz": [800.0, 804.0],
    "E10": [961.0, 34.0], "E101": [1344.0, 1127.0],
    "E102": [1431.0, 1002.0], "E103": [1437.0, 878.0],
    "E105": [1176.0, 706.0], "E106": [928.0, 640.0],
    "E109": [1434.0, 801.0], "E110": [1394.0, 665.0],
    "E111": [1263.0, 541.0], "E112": [1047.0, 472.0],
    "E115": [1367.0, 737.0], "E116": [1390.0, 547.0],
    "E117": [1312.0, 420.0], "E118": [1168.0, 311.0],
    "E12": [653.0, 240.0], "E123": [1297.0, 326.0],
    "E13": [552.0, 472.0], "E15": [800.0, 42.0],
    "E16": [800.0, 3.0], "E18": [638.0, 34.0],
    "E19": [532.0, 136.0], "E2": [1231.0, 257.0],
    "E20": [431.0, 311.0], "E23": [459.0, 131.0],
    "E26": [368.0, 257.0], "E27": [302.0, 326.0],
    "E28": [287.0, 420.0], "E29": [336.0, 541.0],
    "E3": [1140.0, 131.0], "E30": [423.0, 706.0],
    "E31": [594.0, 876.0], "E34": [209.0, 547.0],
    "E35": [205.0, 665.0], "E37": [399.0, 959.0],
    "E39": [232.0, 737.0], "E4": [1067.0, 136.0],
    "E40": [165.0, 801.0], "E41": [162.0, 878.0],
    "E42": [225.0, 1029.0], "E46": [168.0, 1002.0],
    "E47": [186.0, 1078.0], "E5": [946.0, 240.0],
    "E50": [255.0, 1127.0], "E51": [227.0, 1211.0],
    "E53": [382.0, 1206.0], "E54": [564.0, 1158.0],
    "E55": [800.0, 1030.0], "E59": [342.0, 1370.0],
    "E6": [800.0, 413.0], "E60": [410.0, 1377.0],
    "E61": [565.0, 1351.0], "E65": [423.0, 1394.0],
    "E66": [481.0, 1481.0], "E67": [626.0, 1496.0],
    "E7": [671.0, 640.0], "E71": [675.0, 1552.0],
    "E72": [800.0, 1528.0], "E76": [924.0, 1552.0],
    "E77": [973.0, 1496.0], "E78": [1034.0, 1351.0],
    "E79": [1035.0, 1158.0], "E80": [1005.0, 876.0],
    "E84": [1118.0, 1481.0], "E85": [1189.0, 1377.0],
    "E86": [1217.0, 1206.0], "E87": [1200.0, 959.0],
    "E90": [1176.0, 1394.0], "E91": [1257.0, 1370.0],
    "E93": [1374.0, 1029.0], "E97": [1372.0, 1211.0],
    "E98": [1413.0, 1078.0], "F3": [391.0, 252.0],
    "F4": [1208.0, 252.0], "F7": [287.0, 473.0],
    "F8": [1312.0, 473.0], "Fp1": [575.0, 64.0],
    "Fp2": [1024.0, 64.0], "Fz": [800.0, 59.0],
    "O1": [577.0, 1504.0], "O2": [1022.0, 1504.0],
    "Oz": [800.0, 1541.0], "P3": [255.0, 1223.0],
    "P4": [1344.0, 1223.0], "Pz": [800.0, 1458.0],
    "T3": [219.0, 952.0], "T4": [1380.0, 952.0],
    "T5": [311.0, 1269.0], "T6": [1288.0, 1269.0],
}


# =============================================================================
# Marmoset ECoG metadata
# =============================================================================

@dataclass(frozen=True)
class MarmosetRecordingInfo:
    date_prefix: str
    session_indices: tuple[int | None, ...]


MARMOSET_RECORDINGS: dict[str, MarmosetRecordingInfo] = {
    "Ji": MarmosetRecordingInfo("Ji20180308", (1, 3, 5, 15)),
    "Or": MarmosetRecordingInfo("Or20171207", (2, 4, 6, 16)),
    "Ji2": MarmosetRecordingInfo("Ji20181207", (4, None)),
    "Rc2": MarmosetRecordingInfo("Rc20181219", (8, None)),
}


# =============================================================================
# Defaults
# =============================================================================

DEFAULT_HUMAN_WINDOW = slice(0, 2500)
DEFAULT_MARMOSET_WINDOW = slice(0, 25000)
DEFAULT_MARMOSET_SAMPLERATE = 1000.0


@dataclass(frozen=True)
class NeuralDataset:
    name: str
    data: np.ndarray  # (epoch, channel, time)
    channel_names: list[str]
    samplerate: float
    mne_epochs: object = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        x = np.asarray(self.data)
        if x.ndim != 3 or min(x.shape) == 0 or np.iscomplexobj(x):
            raise ValueError("Expected nonempty real (epoch, channel, time) data")
        if not np.isfinite(self.samplerate) or self.samplerate <= 0:
            raise ValueError("Invalid sampling rate")
        if len(self.channel_names) != x.shape[1] or len(set(self.channel_names)) != x.shape[1]:
            raise ValueError("Channel names must be unique and match data")
        object.__setattr__(self, "data", x)

    @property
    def n_epochs(self): return self.data.shape[0]
    @property
    def n_channels(self): return self.data.shape[1]
    @property
    def n_times(self): return self.data.shape[2]

@dataclass(frozen=True)
class FeatureSpec:
    name: str
    feature: FeatureName
    band: Band | None = None

@dataclass(frozen=True)
class HumanEEGRecording:
    patient_id: int
    state_id: str
    file_stem: str

    @property
    def file_name(self) -> str:
        return f"{self.file_stem}{self.state_id}"

    def path(self, data_dir: Path = HUMAN_DATA_DIR) -> Path:
        return data_dir / f"{self.file_name}.set"


@dataclass(frozen=True)
class MarmosetECoGRecording:
    animal: str
    session_index: int
    date_prefix: str

    @property
    def session_dir_name(self) -> str:
        return f"{self.date_prefix}S{self.session_index}c"

    def session_dir(self, data_dir: Path = MARMOSET_DATA_DIR) -> Path:
        return data_dir / self.session_dir_name


# =============================================================================
# Metadata helpers
# =============================================================================

def get_human_recording(patient_id: int, state_id: str) -> HumanEEGRecording:
    if patient_id not in HUMAN_EEG_RECORDINGS:
        valid_ids = sorted(HUMAN_EEG_RECORDINGS)
        raise ValueError(
            f"Unknown patient_id={patient_id}. Valid patient IDs are: {valid_ids}"
        )

    info = HUMAN_EEG_RECORDINGS[patient_id]

    if state_id not in info.state_ids:
        raise ValueError(
            f"Unknown state_id='{state_id}' for patient_id={patient_id}. "
            f"Valid state IDs are: {list(info.state_ids)}"
        )

    return HumanEEGRecording(
        patient_id=patient_id,
        state_id=state_id,
        file_stem=info.file_stem,
    )


def get_human_channel_names(dim: int) -> list[str]:
    if dim not in HUMAN_EEG_CHANNEL_SETS:
        valid_dims = sorted(HUMAN_EEG_CHANNEL_SETS)
        raise ValueError(f"Unknown human EEG dim={dim}. Valid dims are: {valid_dims}")

    return list(HUMAN_EEG_CHANNEL_SETS[dim])


def get_marmoset_recording(
    animal: str,
    session_index: int,
) -> MarmosetECoGRecording:
    if animal not in MARMOSET_RECORDINGS:
        valid_animals = sorted(MARMOSET_RECORDINGS)
        raise ValueError(f"Unknown animal='{animal}'. Valid animals are: {valid_animals}")

    info = MARMOSET_RECORDINGS[animal]

    if session_index is None or session_index not in info.session_indices:
        raise ValueError(
            f"Unknown session_index={session_index} for animal='{animal}'. "
            f"Valid sessions are: {list(info.session_indices)}"
        )

    return MarmosetECoGRecording(
        animal=animal,
        session_index=session_index,
        date_prefix=info.date_prefix,
    )


def _slice(window, n):
    if window is None: return 0, n
    if not isinstance(window, slice) or window.step not in (None, 1):
        raise ValueError('Only contiguous windows are supported')
    a,b, _ = window.indices(n)
    if b <= a: raise ValueError('Empty window')
    return a,b


def load_human_eeg(patient_id, state_id, *, window=None, data_dir=HUMAN_DATA_DIR):
    """Read intact EEGLAB epochs. Crop AFTER feature extraction by default."""
    import mne
    recording = get_human_recording(patient_id, state_id)
    path = recording.path(Path(data_dir))
    epochs = mne.io.read_epochs_eeglab(path, verbose=False, montage_units='cm')
    x = epochs.get_data()
    a,b = _slice(window, x.shape[-1])
    if window is not None:
        warnings.warn('Prefer cropping after filtering/Hilbert extraction.')
    return NeuralDataset(f'human_eeg_patient{patient_id}_{state_id}', x[...,a:b],
        list(epochs.ch_names), float(epochs.info['sfreq']), epochs if window is None else None,
        {'source':str(path), 'sample_offset':a, 'epoch_selection':epochs.selection.tolist(),
         'epoch_tmin_seconds':float(epochs.times[a]), 'bad_channels':list(epochs.info['bads'])})


def _mat_channel(path, ch):
    keys = [f'ECoGData_ch{ch}', 'ECoGData']
    mat = io.loadmat(path, variable_names=keys)
    present = [k for k in keys if k in mat]
    if len(present) != 1:
        raise ValueError(f'{path}: expected exactly one of {keys}; got {present}')
    x = np.asarray(mat[present[0]])
    if x.ndim != 2 or 1 not in x.shape or np.iscomplexobj(x):
        raise ValueError(f'{path}: expected real row/column vector, got {x.shape}')
    return x.reshape(-1)


def load_marmoset_ecog(animal, session_index, *, window=None, data_dir=MARMOSET_DATA_DIR,
                        samplerate=DEFAULT_MARMOSET_SAMPLERATE, channels=None):
    rec = get_marmoset_recording(animal, session_index)
    folder = rec.session_dir(Path(data_dir))
    ids = list(range(1,97) if channels is None else channels)
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(c,(int,np.integer)) or not 1<=c<=96 for c in ids):
        raise ValueError('channels must be unique 1-based electrode IDs 1..96')
    rows=[]; n=None
    for c in ids:
        x=_mat_channel(folder/f'ECoG_ch{c}.mat', c)
        if n is None: n=len(x)
        if len(x)!=n: raise ValueError('Channel lengths differ')
        a,b=_slice(window,n)
        rows.append(x[a:b])
    if window is not None: warnings.warn('Prefer cropping after filtering/Hilbert extraction.')
    return NeuralDataset(f'marmoset_ecog_{animal}_{session_index}', np.stack(rows)[None],
        [f'ECoG{c}' for c in ids], float(samplerate), metadata={'source':str(folder),'sample_offset':a,
        'sampling_rate_source':'caller supplied (verify against recording metadata)'})


def _load_marmoset_event_samples(event_mat_path, *, event_key='cntEvent', event_sample_column=5,
                                  event_time_unit='samples_matlab', samplerate=1000.):
    x=np.asarray(io.loadmat(event_mat_path,variable_names=[event_key])[event_key])
    if x.ndim != 2 or not 0<=event_sample_column<x.shape[1]:
        raise ValueError('Invalid event table or column')
    v=np.asarray(x[:,event_sample_column],float)
    if not np.isfinite(v).all(): raise ValueError('Nonfinite event times; clean event table explicitly')
    if event_time_unit=='seconds': v=np.rint(v*samplerate)
    elif event_time_unit in ('samples_matlab','samples_python'):
        if np.any(v!=np.rint(v)): raise ValueError('Noninteger sample numbers')
        if event_time_unit=='samples_matlab': v=v-1
    else: raise ValueError('Unknown event time unit')
    if np.any(v<0) or np.any(v>=2**63): raise ValueError('Invalid event sample')
    return v.astype(np.int64)


def _event_windows(events, fs, epoch_window, n, offset=0, margin=0, drop=True):
    lo,hi=(int(round(t*fs)) for t in epoch_window)
    if hi<=lo: raise ValueError('Invalid epoch_window')
    result=[]; rejected=[]
    for event in events:
        a=int(event)-offset+lo; b=int(event)-offset+hi
        if a<margin or b>n-margin:
            if not drop: raise ValueError(f'Event {event} outside valid interval')
            rejected.append(int(event)); continue
        result.append((int(event),a,b))
    if not result: raise ValueError('No valid epochs')
    return result,rejected


def load_marmoset_ecog_epoched(animal, session_index, *, epoch_window=(-1.5,1.5), window=None,
        data_dir=MARMOSET_DATA_DIR, samplerate=DEFAULT_MARMOSET_SAMPLERATE,
        event_filename='Event.mat',event_key='cntEvent',event_sample_column=5,
        event_time_unit='samples_matlab',drop_out_of_bounds=True, channels=None):
    """Raw epochs for inspection. For PAC use extract_event_pac on continuous data."""
    ds=load_marmoset_ecog(animal,session_index,window=window,data_dir=data_dir,samplerate=samplerate,channels=channels)
    events=_load_marmoset_event_samples(Path(ds.metadata['source'])/event_filename,event_key=event_key,
        event_sample_column=event_sample_column,event_time_unit=event_time_unit,samplerate=samplerate)
    wins,rejected=_event_windows(events,samplerate,epoch_window,ds.n_times,ds.metadata['sample_offset'],drop=drop_out_of_bounds)
    return NeuralDataset(ds.name+'_epoched',np.stack([ds.data[0,:,a:b] for _,a,b in wins]),ds.channel_names,ds.samplerate,
        metadata={**ds.metadata,'events':[e for e,_,_ in wins],'rejected_events':rejected,'epoch_window':list(epoch_window)})


def split_marmoset_pre_post_1500ms(data, *, samplerate=1000.):
    n=int(round(1.5*samplerate))
    if data.ndim!=3 or data.shape[-1]!=2*n: raise ValueError('Expected exactly [-1.5,1.5) second epochs')
    return data[...,:n],data[...,n:]


def _indices(items, n):
    out=list(range(n) if items is None else items)
    if not out or len(set(out))!=len(out) or any(not isinstance(i,(int,np.integer)) or not 0<=i<n for i in out):
        raise ValueError('Invalid or repeated indices')
    return out


def channel_indices_from_names(available_channel_names, selected_channel_names):
    if len(set(available_channel_names))!=len(available_channel_names): raise ValueError('Duplicate channel names')
    lookup={s:i for i,s in enumerate(available_channel_names)}
    try: return _indices([lookup[s] for s in selected_channel_names],len(lookup))
    except KeyError as e: raise ValueError(f'Unknown channel: {e}') from e


def human_channel_indices(dataset, dim):
    return channel_indices_from_names(dataset.channel_names,get_human_channel_names(dim))


def _finite(x):
    x=np.asarray(x)
    if np.iscomplexobj(x) or not np.isfinite(x).all(): raise ValueError('Expected finite real data; clean artifacts/gaps first')
    return x.astype(np.float64,copy=False)


def _band(band,fs):
    if not np.isfinite(fs) or fs<=0: raise ValueError('Invalid sampling rate')
    lo,hi=map(float,band)
    if not 0<lo<hi<fs/2: raise ValueError(f'Invalid band {band} for fs={fs}')
    return lo,hi


def bandpass(x,band,*,samplerate,filter_order=4):
    x=_finite(x); lo,hi=_band(band,samplerate)
    if not isinstance(filter_order,int) or filter_order<1: raise ValueError('Invalid filter order')
    sos=signal.butter(filter_order,[lo,hi],btype='bandpass',fs=samplerate,output='sos')
    return signal.sosfiltfilt(sos,x,axis=-1)


def hilbert_feature(x,band,feature,*,samplerate,filter_order=4,verbose=False):
    z=signal.hilbert(bandpass(x,band,samplerate=samplerate,filter_order=filter_order),axis=-1)
    if feature=='phase': return np.angle(z)
    if feature=='envelope': return np.abs(z)
    raise ValueError('Unknown Hilbert feature')


def transform_signal(x,spec,*,samplerate,filter_order=4):
    if spec.feature=='raw': return _finite(x)
    if spec.band is None: raise ValueError('Band required')
    if spec.feature=='band': return bandpass(x,spec.band,samplerate=samplerate,filter_order=filter_order)
    return hilbert_feature(x,spec.band,spec.feature,samplerate=samplerate,filter_order=filter_order)


def extract_feature_matrix(dataset,spec,*,epoch_indices=None,channels=None):
    """Returns (epoch,time,channel), never concatenates epochs."""
    ti=_indices(epoch_indices,dataset.n_epochs); ci=_indices(channels,dataset.n_channels)
    return transform_signal(dataset.data[ti][:,ci],spec,samplerate=dataset.samplerate).transpose(0,2,1)


@dataclass(frozen=True)
class PACResult:
    phase: np.ndarray  # (epoch,time,channel)
    amplitude: np.ndarray
    metadata: dict

    def matrix(self, epoch=0):
        if not 0<=epoch<len(self.phase): raise IndexError('Invalid epoch')
        return np.concatenate([self.phase[epoch],self.amplitude[epoch]],axis=1)


def _phase_input(dataset, band, channels, epoch_indices, filter_order, edge_seconds):
    fs = dataset.samplerate
    pb = _band(band, fs)
    ti = _indices(epoch_indices, dataset.n_epochs)
    ci = _indices(channels, dataset.n_channels)
    names = [dataset.channel_names[i] for i in ci]
    bad = set(dataset.metadata.get('bad_channels', [])) & set(names)
    if bad:
        raise ValueError(f'Selected bad channels: {sorted(bad)}')
    x = _finite(dataset.data[ti][:, ci])
    if np.any(np.ptp(x, axis=-1) == 0):
        raise ValueError('Constant channel/epoch')
    if edge_seconds is None:
        edge_seconds = 3 / pb[0]
    if not np.isfinite(edge_seconds) or edge_seconds < 0:
        raise ValueError('Invalid edge_seconds')
    margin = int(np.ceil(edge_seconds * fs))
    if dataset.n_times <= 2 * margin:
        raise ValueError('Recording too short for requested edge exclusion')
    meta = dict(dataset=dataset.name, source_metadata=dataset.metadata,
                channel_names=names, epoch_indices=ti, samplerate=fs,
                phase_band=list(pb),
                filter='Butterworth SOS forward-backward + FFT Hilbert',
                filter_order=filter_order, edge_samples=margin,
                edge_seconds_actual=margin/fs, phase_unit='radian',
                layout='phase only', normalization='none')
    return x, pb, margin, meta


def _interior_window(dataset, window, margin):
    start, stop = ((margin, dataset.n_times-margin) if window is None
                   else _slice(window, dataset.n_times))
    if start < margin or stop > dataset.n_times-margin:
        raise ValueError('Window intersects excluded filter edges')
    return start, stop


def extract_phase(dataset, band, *, channels=None, epoch_indices=None, window=None,
                  filter_order=4, edge_seconds=None):
    """Return (epoch, time, channel) phases and metadata; never concatenate epochs.

    Filter intact epochs before cropping. Window uses original epoch coordinates.
    If edge_seconds is None, exclude three cycles of the lower band edge.
    """
    x, pb, margin, meta = _phase_input(dataset, band, channels, epoch_indices,
                                       filter_order, edge_seconds)
    start, stop = _interior_window(dataset, window, margin)
    phase = hilbert_feature(x, pb, 'phase', samplerate=dataset.samplerate,
                            filter_order=filter_order)
    meta['window_samples'] = [start, stop]
    return phase[..., start:stop].transpose(0, 2, 1), meta


def _pac_full(dataset,phase_band,amplitude_band,channels,epoch_indices,filter_order,edge_seconds):
    fs = dataset.samplerate
    pb = _band(phase_band, fs)
    ab = _band(amplitude_band, fs)
    if pb[1] >= ab[0]:
        raise ValueError('Phase and amplitude bands must not overlap')
    if ab[1]-ab[0] < 2*pb[1]:
        warnings.warn('Amplitude band may exclude modulation sidebands; check spectral peaks and sensitivity.')
    x, pb, margin, meta = _phase_input(dataset, pb, channels, epoch_indices,
                                       filter_order, edge_seconds)
    phase = hilbert_feature(x, pb, 'phase', samplerate=fs, filter_order=filter_order)
    amp = hilbert_feature(x, ab, 'envelope', samplerate=fs, filter_order=filter_order)
    meta.update(amplitude_band=list(ab), layout='phase then amplitude')
    return phase, amp, margin, meta


def _result(p, a, meta, normalization, amplitude_scale):
    """Amplitude scale is a positive divisor, scalar or per-channel vector."""
    if normalization not in ('none', 'mean', 'fixed'):
        raise ValueError('Unknown normalization')
    if normalization == 'mean' and amplitude_scale is not None:
        # Preserve historical API calls, but record the actual operation.
        warnings.warn("normalization='mean' with amplitude_scale is deprecated; use 'fixed'",
                      DeprecationWarning, stacklevel=3)
        normalization = 'fixed'
    if normalization == 'fixed':
        if amplitude_scale is None:
            raise ValueError('normalization=fixed requires amplitude_scale')
        scale = np.asarray(amplitude_scale, dtype=float)
        if scale.ndim == 0:
            scale = np.full(a.shape[1], float(scale))
        source = 'supplied'
    elif amplitude_scale is not None:
        raise ValueError('amplitude_scale requires normalization=fixed')
    elif normalization == 'mean':
        scale = a.mean(axis=(0, 2))
        source = 'selected data'
    else:
        scale = np.ones(a.shape[1])
        source = 'none'
    if scale.shape != (a.shape[1],) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid amplitude scale')
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        amplitude = a / scale[None, :, None]
    if not np.isfinite(amplitude).all():
        raise ValueError('Nonfinite scaled amplitude')
    meta = {**meta, 'normalization': normalization, 'amplitude_scale': scale.tolist(),
            'scale_source': source}
    return PACResult(p.transpose(0, 2, 1), amplitude.transpose(0, 2, 1), meta)


def extract_pac(dataset,phase_band,amplitude_band,*,channels=None,epoch_indices=None,window=None,
                filter_order=4,edge_seconds=None,normalization='none',amplitude_scale=None):
    """Filter complete epochs then select contiguous interior samples. Window is in original epoch coordinates."""
    p,a,m,meta=_pac_full(dataset,phase_band,amplitude_band,channels,epoch_indices,filter_order,edge_seconds)
    start,stop=_interior_window(dataset,window,m)
    meta['window_samples']=[start,stop]
    return _result(p[...,start:stop],a[...,start:stop],meta,normalization,amplitude_scale)


def extract_event_pac(dataset,events,phase_band,amplitude_band,*,epoch_window=(-1.5,1.5),channels=None,
                      filter_order=4,edge_seconds=None,normalization='none',amplitude_scale=None):
    """Filter continuous recording before event slicing. Events are absolute 0-based sample indices."""
    if dataset.n_epochs!=1: raise ValueError('Expected a continuous recording')
    events=np.asarray(events)
    if events.ndim!=1 or not np.issubdtype(events.dtype,np.integer) or np.any(events<0): raise ValueError('Expected nonnegative integer event samples')
    p,a,m,meta=_pac_full(dataset,phase_band,amplitude_band,channels,[0],filter_order,edge_seconds)
    wins,rejected=_event_windows(events,dataset.samplerate,epoch_window,dataset.n_times,dataset.metadata.get('sample_offset',0),m)
    meta.update(events=[e for e,_,_ in wins],rejected_events=rejected,epoch_window=list(epoch_window),event_windows=[[s,t] for _,s,t in wins])
    return _result(np.stack([p[0,:,s:t] for _,s,t in wins]),np.stack([a[0,:,s:t] for _,s,t in wins]),meta,normalization,amplitude_scale)


def save_pac(result,output):
    """One MIMM input file per epoch, with metadata and feature arrays."""
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()): raise FileExistsError('Use an empty output directory')
    np.save(output/'phase.npy',result.phase); np.save(output/'amplitude.npy',result.amplitude)
    files=[]
    for i in range(len(result.phase)):
        name='phase_amplitude.npy' if len(result.phase)==1 else f'phase_amplitude_epoch{i:04d}.npy'
        np.save(output/name,result.matrix(i)); files.append(name)
    (output/'metadata.json').write_text(json.dumps({**result.metadata,'shape':list(result.phase.shape),'mimm_files':files},ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
