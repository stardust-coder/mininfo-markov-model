import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from examples.common import save_data
from examples.neural_data import load_marmoset_ecog,extract_pac

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--animal',choices=['Ji','Or'],required=True); p.add_argument('--session',type=int,required=True); p.add_argument('--channels',type=int,nargs='+',required=True); p.add_argument('--start',type=int,required=True); p.add_argument('--stop',type=int,required=True); p.add_argument('--phase-band',type=float,nargs=2,default=(4,8)); p.add_argument('--amplitude-band',type=float,nargs=2,default=(80,160)); p.add_argument('--edge-seconds',type=float,default=1); p.add_argument('--normalization',choices=['none','mean'],default='none'); p.add_argument('--output',type=Path,default=Path('data.npy')); a=p.parse_args()
    d=load_marmoset_ecog(a.animal,a.session,data_dir=a.data_dir,channels=a.channels)
    if not 0<=a.start<a.stop<=d.n_times: p.error('Invalid sample window')
    r=extract_pac(d,a.phase_band,a.amplitude_band,window=slice(a.start,a.stop),edge_seconds=a.edge_seconds,normalization=a.normalization)
    save_data(r.matrix(),{**r.metadata,'features':'phase-amplitude','animal':a.animal,'session':a.session},output=a.output)
if __name__=='__main__': main()
