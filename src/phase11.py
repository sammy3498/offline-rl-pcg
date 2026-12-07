"""Paired, reproducible comparison of procedural and IQL-ranked levels."""
import argparse
import csv
import json
import math
import time
from collections import Counter
import numpy as np
from src import phase10 as g
from src.config import ROOT

OUT_DIR=ROOT/'outputs'/'phase11'
PHASE2=ROOT/'outputs'/'phase2'


def physics_trial(level,spawn,goal):
    """Execute one ground-first controller using the actual Phase 12 Player.
    No enemies or bullets: a geometry-only witness, not an exhaustive solver.
    """
    import pygame
    from src.phase12 import Player, TILE_SIZE, SCREEN_H, FPS, sy
    h,w=level.shape; t=TILE_SIZE
    ground=np.array([g.get_ground_row(level,c) if g.get_ground_row(level,c) is not None else h for c in range(w)])
    cols=[[] for _ in range(w)]
    for r,c in np.argwhere(np.isin(level,list(g.SOLID_IDS))):
        cols[int(c)].append(pygame.Rect(int(c)*t,sy(int(r)*t),t,t))
    p=Player(int(spawn[1])*t,sy(int(spawn[0])*t))
    goal_ground=int(ground[goal]); goal_rect=pygame.Rect(goal*t,0,t,sy(goal_ground*t))
    max_frames=w*40+600; furthest=p.rect.right; last_progress=0; ground_frames=0; supported_frames=0; climbs=0; jumps=0; last_jump=False
    # The forward controller jumps over short obstacles and climbs tall ones.
    # If a jump becomes blocked, it can catch the side of the obstacle.
    for frame in range(1,max_frames+1):
        lo=max(0,p.rect.left//t-3); hi=min(w,p.rect.right//t+4)
        tiles=sorted([rect for col in cols[lo:hi] for rect in col],key=lambda r:(r.y,r.x))
        side=p.wall_contact(tiles,1)
        jump=False; grab=False
        if p.grabbing:
            grab=True
        elif side==1:
            probe=p.rect.inflate(0,-4).move(2,0)
            hits=[r for r in tiles if probe.colliderect(r) and r.left>=p.rect.right]
            if hits:
                # Include the contiguous stack above the touched tile.
                x=min(r.left for r in hits); top=min(r.top for r in hits)
                while any(r.left==x and r.bottom==top for r in tiles): top-=t
                rise=p.rect.bottom-top
                if p.on_ground and rise<=g.JUMP_HEIGHT_PX-8 and frame-last_progress<90:
                    jump=True
                else: grab=True
        # Model a new SPACE key edge, never a held-button repeat.
        if last_jump: jump=False
        last_jump=jump
        if jump: jumps+=1
        if grab and not p.grabbing: climbs+=1
        p.update_movement(tiles,1,-1 if grab else 0,jump,False,grab,round(frame*1000/FPS),1/FPS)
        p.rect.left=max(0,p.rect.left); p.rect.right=min(w*t,p.rect.right)
        if p.on_ground:
            supported_frames+=1
            if any(p.rect.bottom==sy(int(ground[c])*t) for c in range(max(0,p.rect.left//t),min(w,(p.rect.right-1)//t+1))): ground_frames+=1
        if p.rect.right>furthest:
            furthest=p.rect.right; last_progress=frame
        if p.rect.colliderect(goal_rect):
            return {'geometry_success':True,'frames':frame,'ground_frame_fraction':ground_frames/frame,'supported_frame_fraction':supported_frames/frame,'jump_attempts':jumps,'grab_attempts':climbs,'progress_fraction':1.0}
        if p.rect.top>SCREEN_H+200 or frame-last_progress>420: break
    return {'geometry_success':False,'frames':frame,'ground_frame_fraction':ground_frames/frame,'supported_frame_fraction':supported_frames/frame,'jump_attempts':jumps,'grab_attempts':climbs,'progress_fraction':min(1.0,furthest/max(1,goal*t))}


def hist(level):
    return np.bincount(level.ravel(),minlength=len(g.TILES)).astype(float)/level.size


def js_distance(a,b):
    m=(a+b)/2
    def kl(x):
        valid=x>0; return float(np.sum(x[valid]*np.log2(x[valid]/m[valid])))
    return math.sqrt(max(0,(kl(a)+kl(b))/2))


def pattern_counts(level):
    # Encode each 2x2 window as a base-N integer, independent of location.
    a=np.asarray(level,dtype=np.int64); n=len(g.TILES)
    ids=((a[..., :-1,:-1]*n+a[..., :-1,1:])*n+a[..., 1:,:-1])*n+a[..., 1:,1:]
    return np.bincount(ids.ravel(),minlength=n**4)


def nearest_distance(level,refs):
    best=1.0
    for i in range(0,len(refs),32):
        best=min(best,float(np.min(np.mean(refs[i:i+32]!=level,axis=(1,2)))))
    return best


def diversity(levels):
    ds=[np.mean(a!=b) for i,a in enumerate(levels) for b in levels[i+1:]]
    return float(np.mean(ds)) if ds else None


def spawn_for(level):
    if g.PLAYER_ID is not None:
        found=np.argwhere(level==g.PLAYER_ID)
        if len(found): return tuple(map(int,found[0]))
    for c in range(min(5,level.shape[1])):
        for r in range(level.shape[0]-2,-1,-1):
            if g.walkable(level,r,c) and g.solid_tile(level[r+1,c]): return r,c
    return None


def metrics(level,obj,method,seed,ranker,train_refs,test_hist,test_patterns,physics):
    h,w=level.shape
    row={'method':method,'seed':seed,'candidate':obj.get('selected_candidate'),
         'actor_logprob_per_tile':ranker.score(level),'nearest_train_sample_hamming':nearest_distance(level,train_refs),
         'heldout_tile_js_distance':js_distance(hist(level),test_hist),
         'heldout_pattern_js_distance':js_distance(pattern_counts(level)/(max(1,(h-1)*(w-1))),test_patterns),
         'ground_ratio':float(np.mean(level==g.GROUND_ID)),'empty_ratio':float(np.mean(level==g.EMPTY_ID)),
         'coins':int(np.sum(level==g.COIN_ID)),'enemies':int(np.sum(level==g.ENEMY_ID)),
         'platforms':None,'walls':None,'ground_obstacles':None,'layout_valid':None}
    spawn=obj.get('spawn_rc') or spawn_for(level); goal=int(obj.get('goal_x_tile',w-3))
    row['connected_air']=bool(spawn is not None and g.is_playable(level,spawn))
    if 'sky_platforms' in obj:
        try: row['layout_valid']=bool(g.validate_layout(level,obj))
        except AssertionError: row['layout_valid']=False
        row.update(platforms=len(obj['sky_platforms']),walls=len(obj['walls']),ground_obstacles=len(obj['ground_obstacles']))
    if physics:
        if spawn is None: row.update(geometry_success=False,frames=0,progress_fraction=0.0)
        else: row.update(physics_trial(level,spawn,goal))
    return row


def aggregate(rows,levels):
    result={'n':len(rows),'pairwise_hamming_diversity':diversity(levels),'unique_levels':len({a.tobytes() for a in levels})}
    for key in ('connected_air','layout_valid','geometry_success','actor_logprob_per_tile','nearest_train_sample_hamming','heldout_tile_js_distance','heldout_pattern_js_distance','ground_ratio','empty_ratio','coins','enemies','platforms','walls','ground_obstacles','ground_frame_fraction','supported_frame_fraction','progress_fraction','frames','jump_attempts','grab_attempts'):
        vals=[r[key] for r in rows if r.get(key) is not None]
        if vals: result[key]=float(np.mean(vals))
    result['mean_tile_distribution']={g.ID2TILE[i]:float(v) for i,v in enumerate(np.mean([hist(a) for a in levels],axis=0))}
    return result


def paired_delta(base,alt,metric):
    ds=np.array([b[metric]-a[metric] for a,b in zip(base,alt) if a.get(metric) is not None and b.get(metric) is not None],dtype=float)
    if not len(ds): return None
    # Paired bootstrap, descriptive only; no multiple-testing correction.
    rng=np.random.default_rng(42); boot=ds[rng.integers(0,len(ds),size=(2000,len(ds)))].mean(axis=1)
    return {'n':len(ds),'mean_delta':float(ds.mean()),'bootstrap_95_percent_ci':list(map(float,np.quantile(boot,[.025,.975])))}


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,default=30); parser.add_argument('--candidates',type=int,default=8)
    parser.add_argument('--seed',type=int,default=20261207); parser.add_argument('--train-reference',type=int,default=512)
    parser.add_argument('--skip-physics',action='store_true'); parser.add_argument('--skip-init-control',action='store_true')
    args=parser.parse_args()
    if not 2<=args.samples<=500 or not 2<=args.candidates<=64 or args.train_reference<1: parser.error('samples 2..500, candidates 2..64, train-reference >=1')
    started=time.monotonic(); OUT_DIR.mkdir(parents=True,exist_ok=True)
    if not args.skip_physics:
        # Fail explicitly if pygame is missing; never silently call a heuristic physics.
        import pygame
    from src.policy_ranker import PolicyRanker
    ranker=g.get_ranker(); init_path=ROOT/'outputs'/'phase8'/'phase8_init.pt'
    init=None if args.skip_init_control or not init_path.exists() else PolicyRanker(init_path)
    train=np.load(PHASE2/'train.npy',mmap_mode='r'); test=np.load(PHASE2/'test.npy',mmap_mode='r')
    if train.shape[1:]!=(g.H,g.W) or test.shape[1:]!=(g.H,g.W) or not len(train) or not len(test): raise ValueError('Expected nonempty original Phase 2 training and test arrays with matching shape')
    ids=np.random.default_rng(42).choice(len(train),size=min(args.train_reference,len(train)),replace=False); refs=np.asarray(train[np.sort(ids)])
    counts=np.zeros(len(g.TILES),dtype=np.int64); patterns=np.zeros(len(g.TILES)**4,dtype=np.int64)
    for i in range(0,len(test),32):
        counts+=np.bincount(np.asarray(test[i:i+32]).ravel(),minlength=len(g.TILES))
        patterns+=pattern_counts(test[i:i+32])
    test_hist=counts/counts.sum(); test_patterns=patterns/patterns.sum()
    methods=['procedural','iql']+(['untrained_ranker'] if init else [])
    rows={m:[] for m in methods}; levels={m:[] for m in methods}; changed=0; pools=[]
    for i in range(args.samples):
        seed=args.seed+i; pool=g.candidate_pool(seed,g.W,args.candidates); scores=[ranker.score(a) for a,_ in pool]
        proc=g.select_candidate(pool,scores,'procedural',seed,ranker); rl=g.select_candidate(pool,scores,'iql',seed,ranker)
        choices={'procedural':proc,'iql':rl}
        if init:
            untrained_scores=[init.score(a) for a,_ in pool]; choices['untrained_ranker']=g.select_candidate(pool,untrained_scores,'iql',seed,init)
        changed+=int(not np.array_equal(proc[0],rl[0])); pools.append({'seed':seed,'candidate_seeds':[obj['candidate_seed'] for _,obj in pool],'trained_scores':scores,'iql_selected':rl[1]['selected_candidate'],**({'untrained_scores':untrained_scores,'untrained_selected':choices['untrained_ranker'][1]['selected_candidate']} if init else {})})
        for m,(lvl,obj) in choices.items():
            obj=dict(obj,generation_method=m); levels[m].append(lvl)
            rows[m].append(metrics(lvl,obj,m,seed,ranker,refs,test_hist,test_patterns,not args.skip_physics))
            folder=OUT_DIR/'levels'/m; folder.mkdir(parents=True,exist_ok=True)
            np.save(folder/f'level_{i+1:03}.npy',lvl); g.save_level_txt(lvl,folder/f'level_{i+1:03}.txt'); g.save_level_meta(obj,folder/f'level_{i+1:03}_meta.json')
        print(f'Pair {i+1}/{args.samples} | IQL selected {rl[1]["selected_candidate"]} | changed {changed}/{i+1}',flush=True)
    # Phase 7 saved baseline is descriptive only (different constraints and sample count).
    baseline_files=sorted((ROOT/'outputs'/'phase7').glob('baseline_level_*.npy'))
    for path in baseline_files:
        lvl=np.load(path,allow_pickle=False)
        if lvl.shape!=(g.H,g.W): continue
        m='phase7_baseline'; rows.setdefault(m,[]); levels.setdefault(m,[]); levels[m].append(lvl)
        rows[m].append(metrics(lvl,{},m,path.stem,ranker,refs,test_hist,test_patterns,not args.skip_physics))
    summaries={m:aggregate(rows[m],levels[m]) for m in rows}
    comparisons={m:{k:paired_delta(rows['procedural'],rows[m],k) for k in ('geometry_success','ground_frame_fraction','nearest_train_sample_hamming','heldout_tile_js_distance','heldout_pattern_js_distance','actor_logprob_per_tile')} for m in methods if m!='procedural'}
    report={'methodology':'Matched seeds and candidate pools; procedural takes candidate zero, IQL ranks with learned actor, optional untrained control ranks with Phase 8 initialization. No retraining.','checkpoint':ranker.label,'initialization_checkpoint':init.label if init else None,'configuration':vars(args),'reference':{'train_sample_count':len(refs),'train_sample_indices':np.sort(ids).tolist(),'heldout_count':len(test)},'changed_fraction':changed/args.samples,'summaries':summaries,'paired_deltas_vs_procedural':comparisons,'candidate_pools':pools,'per_level':[r for m in rows for r in rows[m]],'limitations':['Actor score is optimized by selection; not independent quality evidence.','Geometry success is one fixed controller using Phase 12 collisions and climbing; enemies and bullets omitted, no exhaustive search, no claim of full playability.','Ground fraction is controller-specific and includes failed trials.','Hamming novelty uses a fixed subset of training levels and is alignment-sensitive; it does not establish originality.','Tile and 2x2 pattern JS distances measure distributional similarity, not gameplay quality.','Phase 7 saved baseline is unpaired, raw, and uses different constraints.','Training rewards predate wall/dash mechanics.','Phase 10 uses constrained actor reranking, not unconstrained RL rollout.'],'elapsed_seconds':time.monotonic()-started}
    g.save_level_meta(report,OUT_DIR/'evaluation_report.json')
    flat=report['per_level']; fields=list(dict.fromkeys(k for r in flat for k in r))
    with open(OUT_DIR/'per_level.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(flat)
    fields=list(dict.fromkeys(k for r in summaries.values() for k in r if k!='mean_tile_distribution'))
    with open(OUT_DIR/'comparison_summary.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['method']+fields); writer.writeheader(); writer.writerows({'method':m,**{k:v for k,v in r.items() if k!='mean_tile_distribution'}} for m,r in summaries.items())
    from src.research_report import write_report
    write_report(report,OUT_DIR/'PROJECT_REPORT.md')
    print('\n=== RESULTS ==='); print('IQL changed selection:',f'{changed}/{args.samples}')
    for m,r in summaries.items(): print(m,'|',json.dumps({k:round(v,4) if isinstance(v,float) else v for k,v in r.items() if k!='mean_tile_distribution'}))
    print('Saved:',OUT_DIR,flush=True)

if __name__=='__main__': run()
