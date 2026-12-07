"""Convert raw Mario AI Framework ASCII levels for the recovered offline_rl_pcg.

This is a new, documented reconstruction, not the original preprocessing code.
Place this script in the project root (next to run_phase1.py).
Usage: python prepare_mario_dataset.py "path/to/Mario-AI-Framework-master/levels"
"""
import argparse
from collections import Counter
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'data' / 'raw' / 'processed_levels'
FOLDERS = ('ge', 'hopper', 'notch', 'notchParam', 'notchParamRand', 'ore',
           'original', 'patternCount', 'patternOccur', 'patternWeightCount')
# Source legend: github.com/amidos2006/Mario-AI-Framework/blob/master/src/engine/core/MarioLevelModel.java
# The target vocabulary is the eight symbols supported by the recovered game.
# Collapsing special blocks and enemy types is intentional; hidden blocks and
# decorative platform backgrounds become air. Goal markers become air because
# the recovered game handles its goal separately.
MAPPING = {'-':'-', 'X':'X', '#':'X', 'S':'B', 'C':'B', 'L':'B', 'U':'B',
           'D':'B', '%':'B', '*':'B', '@':'?', '!':'?', '1':'-', '2':'-',
           'o':'o', 't':'|', 'T':'|', '|':'-', 'M':'S', 'F':'-'}
MAPPING.update({ch:'E' for ch in 'gGrRkKyY'})
# Common legacy level notations, if present in a raw framework collection.
MAPPING.update({'E':'E', '?':'?', 'Q':'?', '<':'|', '>':'|', '[':'|', ']':'|',
                'B':'B', 'b':'B'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Extracted framework levels directory')
    args = parser.parse_args()
    source = args.source.resolve()
    if (source / 'levels').is_dir():
        source = source / 'levels'
    if not source.is_dir():
        parser.error(f'Directory not found: {source}')
    if source == DEST.resolve() or DEST.resolve() in source.parents or source in DEST.resolve().parents:
        parser.error('Source and destination must be separate directories')
    if any(DEST.rglob('*.txt')):
        parser.error(f'{DEST} already contains level files. Back them up or use a fresh project extraction; no files overwritten.')
    missing = [name for name in FOLDERS if not (source / name).is_dir()]
    if missing:
        parser.error('Missing expected generator folders: ' + ', '.join(missing) + '. Check that you selected the levels directory.')
    jobs = []
    unknown = Counter()
    counts = Counter()
    heights = Counter()
    widths = Counter()
    for name in FOLDERS:
        files = sorted((source / name).rglob('*.txt'))
        if not files:
            parser.error(f'No text levels found in {name}')
        for path in files:
            rows = [row for row in path.read_text(encoding='utf-8-sig').splitlines() if row.strip()]
            if not rows or len({len(row) for row in rows}) != 1:
                parser.error(f'Empty or nonrectangular level: {path}. Inspect the file before conversion.')
            counts[name] += 1
            heights[len(rows)] += 1
            widths[len(rows[0])] += 1
            unknown.update(ch for row in rows for ch in row if ch not in MAPPING)
            jobs.append((path.relative_to(source), rows))
    if unknown:
        parser.error(f'Unrecognized raw tile symbols: {dict(unknown)}. No files written. Review source legend before mapping them.')
    table = str.maketrans(MAPPING)
    for relative, rows in jobs:
        dest = DEST / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('\n'.join(row.translate(table) for row in rows), encoding='utf-8')
    report = {'source': str(source), 'files': len(jobs), 'counts': dict(counts),
              'heights': dict(heights), 'widths': dict(widths), 'tile_mapping': MAPPING,
              'note': 'Reconstructed mapping; original preprocessing unavailable. Dimensions preserved; Phase 1 handles padding.'}
    (DEST.parent / 'preprocessing_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Converted {len(jobs)} levels into {DEST}')
    for folder, count in counts.items():
        print(f'{folder}: {count}')
    print('Heights:', dict(heights), 'Widths:', dict(widths))
    if len(jobs) != 9031:
        print('WARNING: Historical report had 9031 files; this source differs in count.')
    print('Next: run check_dataset.py and inspect the report.')

if __name__ == '__main__':
    main()
