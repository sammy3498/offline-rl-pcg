"""Create synthetic metadata for playing without the original corpus.
With --training-data, also create a tiny synthetic corpus for pipeline testing.
Never overwrites existing real metadata or mixes synthetic and existing levels.
"""
import argparse
import json
from src.config import ROOT, DATA_DIR

DEMO_TILES={ch:i for i,ch in enumerate(sorted('-XB?|oES'))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=200)
    p.add_argument('--training-data',action='store_true',help='Create 20 synthetic training levels (not original research data).')
    args=p.parse_args()
    if args.width<40: p.error('width must be at least 40')
    meta_path=ROOT/'outputs'/'phase2'/'meta.json'
    if list(DATA_DIR.rglob('*.txt')):
        p.error('Existing level files detected. Use run_phase2.py rather than mixing demo and real data.')
    if meta_path.exists():
        p.error('Phase 2 metadata already exists. Demo will not overwrite it.')
    meta_path.parent.mkdir(parents=True,exist_ok=True)
    meta={'demo_only':True,'height':16,'width':args.width,'tiles':DEMO_TILES,'num_tile_types':len(DEMO_TILES),'num_levels':0,'description':'Synthetic metadata for testing the recovered procedural generator; not original research data.'}
    meta_path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
    if args.training_data:
        from src.phase10 import make_structured_level,decode_grid
        folder=DATA_DIR/'synthetic_demo'; folder.mkdir(parents=True,exist_ok=True)
        for i in range(20):
            lvl,_=make_structured_level(5000+i)
            (folder/f'demo_{i:03d}.txt').write_text('\n'.join(decode_grid(lvl)),encoding='utf-8')
        print('20 synthetic levels saved to',folder)
        print('For the training smoke test, run phases 1–9 in order. Do not report results as real dataset results.')
    print('Demo metadata:',meta_path)
    print('Next: python run_phase10.py, then python run_phase12.py')

if __name__=='__main__': main()
