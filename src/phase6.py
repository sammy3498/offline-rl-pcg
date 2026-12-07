import json
import heapq
import numpy as np
from src.config import ROOT
PHASE2_DIR=ROOT/'outputs'/'phase2'; PHASE5_DIR=ROOT/'outputs'/'phase5'
OUT_DIR=ROOT/'outputs'/'phase6'; OUT_DIR.mkdir(parents=True,exist_ok=True)
with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f: meta=json.load(f)
TILES=meta['tiles']; ID2TILE={int(v):k for k,v in TILES.items()}; H=meta['height']; W=meta['width']
EMPTY_ID=TILES.get('-',0); GROUND_ID=TILES.get('X'); ENEMY_ID=TILES.get('E'); PIPE_ID=TILES.get('|'); COIN_ID=TILES.get('o')

def rebuild_levels(actions,dones):
    levels=[]; start=0
    for end in np.flatnonzero(dones==1.0):
        levels.append(actions[start:end+1].T.astype(np.int64)); start=end+1
    if start<len(actions): levels.append(actions[start:].T.astype(np.int64))
    return levels

def solid_tile(x): return x in (GROUND_ID,PIPE_ID)
def walkable(level,r,c): return 0<=c<level.shape[1] and 0<=r<level.shape[0] and not solid_tile(int(level[r,c]))
def supported(level,r,c): return r>=level.shape[0]-1 or solid_tile(int(level[r+1,c]))
def start_pos(level):
    for c in range(min(5,level.shape[1])):
        for r in range(H-2,-1,-1):
            if walkable(level,r,c) and supported(level,r,c): return (r,c)
    return None

def goal_cols(level): return list(range(max(0,level.shape[1]-3),level.shape[1]))
def heuristic(a,bcols): return min(abs(a[1]-gc) for gc in bcols)
def neighbors(level,node):
    r,c=node
    cand=[(r,c+1),(r,c-1),(r-1,c),(r,c),(r-1,c+1),(r-1,c-1),(r-2,c+1),(r-2,c+2),(r-1,c+2)]
    return [(nr,nc) for nr,nc in cand if walkable(level,nr,nc)]

def astar(level):
    st=start_pos(level)
    if st is None: return False,0,None,None
    goals=goal_cols(level); pq=[(heuristic(st,goals),0,st)]; came={}; g={st:0}; seen=0
    while pq:
        f,curg,u=heapq.heappop(pq); seen+=1
        if u[1] in goals:
            path=[u]
            while u in came: u=came[u]; path.append(u)
            return True,seen,st,path[::-1]
        for v in neighbors(level,u):
            ng=curg+1
            if v not in g or ng<g[v]:
                g[v]=ng; came[v]=u; heapq.heappush(pq,(ng+heuristic(v,goals),ng,v))
    return False,seen,st,None

def bottom_ground_ratio(level): return 0.0 if GROUND_ID is None else float(np.mean(level[-1]==GROUND_ID))
def empty_ratio(level): return float(np.mean(level==EMPTY_ID))
def coin_bonus(level): return 0.0 if COIN_ID is None else min(int(np.sum(level==COIN_ID))*0.05,1.0)
def enemy_penalty(level):
    if ENEMY_ID is None: return 0.0
    return -0.6*sum(r==H-1 or not solid_tile(int(level[r+1,c])) for r,c in np.argwhere(level==ENEMY_ID))

def score_level(level):
    ok,seen,st,path=astar(level); s=4.0 if ok else -4.0; s+=2.0*bottom_ground_ratio(level)
    er=empty_ratio(level)
    if er>0.92: s-=2.0
    elif er>0.85: s-=1.0
    elif 0.45<=er<=0.8: s+=0.5
    s+=coin_bonus(level)+enemy_penalty(level)
    return np.float32(np.clip(s,-5.0,5.0)),ok,seen,st,path

def spread_level_score_to_steps(levels,actions,dones,base_rewards,name):
    lvl_scores=[]; playable_flags=[]; step_rewards=base_rewards.copy().astype(np.float32); idx=0
    for lvl in levels:
        sc,ok,seen,st,path=score_level(lvl); lvl_scores.append(float(sc)); playable_flags.append(int(ok)); width=lvl.shape[1]
        step_rewards[idx:idx+width]+=sc/float(width); idx+=width
    step_rewards=np.clip(step_rewards,-5.0,5.0)
    for key,arr in [('actions',actions),('rewards',step_rewards),('dones',dones),('level_scores',np.array(lvl_scores,dtype=np.float32)),('playable_flags',np.array(playable_flags,dtype=np.int64))]: np.save(OUT_DIR/f'{name}_{key}.npy',arr)
    print(name,'levels:',len(levels),'playable:',sum(playable_flags),'/',len(levels),'score mean:',float(np.mean(lvl_scores)),'step reward mean:',float(np.mean(step_rewards)))
    return step_rewards,lvl_scores,playable_flags

def run():
    for name in ('train','val','test'):
        actions,rewards,dones=[np.load(PHASE5_DIR/f'{name}_{k}.npy',mmap_mode='r') for k in ('actions','rewards','dones')]
        levels=rebuild_levels(actions,dones); spread_level_score_to_steps(levels,actions,dones,rewards,name)
    phase6_meta={'phase':'phase6_playability_evaluator','method':'astar_like_search','goal':'reach right side of level','playable_bonus':4.0,'non_playable_penalty':-4.0,'reward_clip':[-5.0,5.0],'notes':'playability-focused full-level reward added on top of local phase5 reward'}
    with open(OUT_DIR/'playability_meta.json','w',encoding='utf-8') as f: json.dump(phase6_meta,f,indent=2)
    print('saved:',OUT_DIR)
if __name__=='__main__': run()
