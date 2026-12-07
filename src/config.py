from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
DATA_DIR=ROOT/'data'/'raw'/'processed_levels'
OUT_DIR=ROOT/'outputs'/'phase1'
OUT_DIR.mkdir(parents=True,exist_ok=True)
