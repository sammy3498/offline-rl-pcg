"""Run the recovered training and generation pipeline in separate processes."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=int,default=1,choices=range(1,13))
    p.add_argument('--end',type=int,default=11,choices=range(1,13))
    p.add_argument('--skip-baseline',action='store_true',help='Skip optional, memory-heavy Phase 7.')
    p.add_argument('--epochs',type=int,help='Override original 40 epochs for Phase 9.')
    args=p.parse_args()
    if args.end<args.start: p.error('--end must not precede --start')
    env=os.environ.copy()
    if args.epochs is not None:
        if args.epochs<1: p.error('--epochs must be positive')
        env['RL_EPOCHS']=str(args.epochs)
    for i in range(args.start,args.end+1):
        if i==7 and args.skip_baseline: continue
        print(f'\n===== PHASE {i} =====',flush=True)
        subprocess.run([sys.executable,str(ROOT/f'run_phase{i}.py')],cwd=ROOT,env=env,check=True)

if __name__=='__main__': main()
