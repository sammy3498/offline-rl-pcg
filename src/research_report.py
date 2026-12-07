"""Generate a report from measured local results; no invented metrics."""
import json
import math
from html import escape
from src.config import ROOT

def loss_chart(rows,path):
    required=('epoch','train_q1','train_q2','train_v','train_pi','val_q1','val_q2','val_v','val_pi')
    data=sorted((r for r in rows if all(k in r and isinstance(r[k],(int,float)) and math.isfinite(r[k]) for k in required)),key=lambda r:r['epoch'])
    if not data: return False
    epochs=[int(r['epoch']) for r in data]; xmin=min(epochs); xmax=max(epochs)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="620" viewBox="0 0 920 620">','<rect width="920" height="620" fill="#fff"/>','<g font-family="Arial,sans-serif" fill="#243449">','<text x="32" y="34" font-size="21" font-weight="bold">Saved training history</text>','<text x="32" y="57" font-size="12">Only saved epochs are plotted. Missing epochs are not interpolated.</text>']
    for j,(key,title) in enumerate((('q1','Q1 loss'),('q2','Q2 loss'),('v','Value loss'),('pi','Policy loss'))):
        x0=62+(j%2)*445; y0=100+(j//2)*245; pw=355; ph=172
        vals=[r[f'{k}_{key}'] for r in data for k in ('train','val')]; lo=min(vals); hi=max(vals); pad=max(0.001,(hi-lo)*.10); lo=max(0,lo-pad); hi+=pad
        def xx(ep): return x0+pw*(ep-xmin)/max(1,xmax-xmin) if xmin!=xmax else x0+pw/2
        def yy(v): return y0+ph-ph*(v-lo)/(hi-lo)
        svg.append(f'<text x="{x0}" y="{y0-13}" font-size="15" font-weight="bold">{title}</text>')
        for k in range(5):
            v=lo+(hi-lo)*k/4; y=yy(v)
            svg.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{y}" y2="{y}" stroke="#e1e7ed"/><text x="{x0-6}" y="{y+4}" text-anchor="end" font-size="10">{v:.3f}</text>')
        for ep in sorted(set(epochs)):
            x=xx(ep); svg.append(f'<text x="{x}" y="{y0+ph+17}" font-size="10" text-anchor="middle">{ep}</text>')
        for k,color in [('train','#2563a6'),('val','#dc7830')]:
            prev=None
            for r in data:
                x=xx(r['epoch']); y=yy(r[f'{k}_{key}'])
                if prev and r['epoch']==prev[2]+1: svg.append(f'<line x1="{prev[0]}" y1="{prev[1]}" x2="{x}" y2="{y}" stroke="{color}" stroke-width="2"/>')
                svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>'); prev=(x,y,r['epoch'])
    svg+=['<line x1="330" y1="593" x2="355" y2="593" stroke="#2563a6" stroke-width="3"/><text x="363" y="597" font-size="12">Training</text>','<line x1="480" y1="593" x2="505" y2="593" stroke="#dc7830" stroke-width="3"/><text x="513" y="597" font-size="12">Validation</text>','</g></svg>']
    path.write_text('\n'.join(svg),encoding='utf-8'); return True


def write_report(report,path):
    s=report['summaries']; c=report['checkpoint']; cfg=report['configuration']
    lines=['# Offline RL-assisted procedural level generation','',
    '## Methodology','',
    'The recovered project encodes Mario levels as tile grids. Phase 3 defines a state as the preceding window of columns (left padded with empty tiles), and an action as the next tile column. Phases 5–6 assign rewards for terrain continuity, support, density, coin placement and a coarse level connectivity heuristic. Phases 8–9 use a stabilized IQL-style implementation with twin Q networks, an expectile value network and an advantage-weighted policy. The existing training objective predates the final wall, dash and climb mechanics.', '',
    'Phase 10 preserves the ground-first layout generator and its geometric constraints. For each seed, the generator constructs a fixed pool of valid procedural layouts. The trained policy scores the actual next-column actions using their preceding windows. The mean log-probability per tile ranks candidates; the highest-scoring candidate is selected. The control takes candidate zero from the same pool. An optional untrained actor control uses Phase 8 initialization on the same pool. This is RL-assisted selection, not direct unconstrained policy rollout.', '',
    f'Checkpoint: `{c["checkpoint"]}`; epoch: {c["epoch"]}; SHA-256: `{c["sha256"]}`.',
    f'Experiment: {cfg["samples"]} paired seeds starting at {cfg["seed"]}, {cfg["candidates"]} candidates per seed. IQL changed {report["changed_fraction"]:.1%} of selected layouts relative to the procedural control.', '',
    '## Evaluation results','',
    '| Method | N | Valid layout rate | Geometry success rate | Diversity (Hamming) | Novelty (nearest train sample) | Held-out tile JS distance | Held-out 2x2 pattern JS distance | Ground frame fraction | Actor log probability / tile |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v): return 'N/A' if v is None else f'{v:.4f}'
    for m,r in s.items():
        lines.append('| '+m+' | '+str(r['n'])+' | '+' | '.join(fmt(r.get(k)) for k in ('layout_valid','geometry_success','pairwise_hamming_diversity','nearest_train_sample_hamming','heldout_tile_js_distance','heldout_pattern_js_distance','ground_frame_fraction','actor_logprob_per_tile'))+' |')
    lines+=['','Geometry success means a fixed controller reaches the goal using the actual Phase 12 movement/collision methods, without enemy or projectile simulation. Failure does not prove impossibility. Ground fraction is measured for this controller, not human play. Higher novelty/diversity are not necessarily better quality; lower tile or 2x2 pattern JS means closer tile or local-pattern proportions to the held-out corpus. Actor likelihood is the selection objective, not independent evidence of improvement.','', '## Training history (available saved records)','']
    log=ROOT/'outputs'/'phase9'/'train_log.json'
    if log.exists():
        rows=json.loads(log.read_text(encoding='utf-8'))
        if isinstance(rows,list) and rows:
            keys=list(rows[0]); lines+=['| '+' | '.join(keys)+' |','|'+'---|'*len(keys)]
            for row in rows: lines.append('| '+' | '.join(fmt(row.get(k)) if isinstance(row.get(k),float) else str(row.get(k,'N/A')) for k in keys)+' |')
            lines+=['','Only records actually saved to disk are shown; legacy missing epochs are not reconstructed.']
            if loss_chart(rows,path.with_name('training_losses.svg')): lines+=['','![Saved training loss curves](training_losses.svg)']
        else: lines.append('No usable saved history rows.')
    else: lines.append('Training log unavailable.')
    lines+=['','## Limitations','']+['- '+x for x in report['limitations']]+['','## Reproduction','', 'Run `python run_phase10.py` followed by `python run_phase11.py --samples 30 --candidates 8 --seed 20261207`. The evaluation saves per-level results, paired bootstrap intervals, selection scores and selected grids. The Phase 7 saved baseline is an optional descriptive comparison, not part of the paired test. No training files are modified.','', '## Gameplay evidence','', 'Add screenshots and actual human completion observations from Phase 12. These are not generated by the geometry-only test.','']
    path.write_text('\n'.join(lines),encoding='utf-8')
