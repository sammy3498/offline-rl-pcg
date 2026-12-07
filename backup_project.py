"""Copy the project, including training outputs and dataset, to another folder.
Does not copy the virtual environment, temporary files, or older backups.
Run only when training and generation are not writing outputs.
"""
import argparse
from pathlib import Path
import shutil
from datetime import datetime

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',help='Existing or new parent folder, preferably on an external drive')
    parser.add_argument('--essential-only',action='store_true',help='Omit large datasets and transition arrays; keeps checkpoints, metadata, sources, textures and evaluation results')
    args=parser.parse_args()
    parent=Path(args.destination).expanduser().resolve()
    if parent==ROOT or ROOT in parent.parents: parser.error('Choose a destination outside the project directory')
    parent.mkdir(parents=True,exist_ok=True)
    target=parent/('offline_rl_pcg_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    paths=[]
    for path in ROOT.rglob('*'):
        rel=path.relative_to(ROOT)
        if not path.is_file() or any(part in {'.venv','venv','.git','__pycache__','backups'} for part in rel.parts) or path.suffix in {'.pyc','.tmp'}: continue
        if args.essential_only:
            if rel.parts[0]=='data': continue
            if rel.parts[0]=='outputs' and len(rel.parts)>1 and rel.parts[1] not in {'phase8','phase9','phase10','phase11'} and path.suffix!='.json': continue
        paths.append((path,rel))
    size=sum(p.stat().st_size for p,_ in paths)
    if shutil.disk_usage(parent).free<size: raise OSError(f'Insufficient free space: need {size/1024**3:.2f} GiB')
    target.mkdir(exist_ok=False)
    print(f'Copying {len(paths)} files ({size/1024**3:.2f} GiB) to {target}',flush=True)
    for src,rel in paths:
        dst=target/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
        if dst.stat().st_size!=src.stat().st_size: raise IOError(f'Copy size mismatch: {rel}')
    print('Backup complete:',target)
    if args.essential_only: print('Essential backup only: original dataset and full preprocessing arrays are excluded.')

if __name__=='__main__': main()
