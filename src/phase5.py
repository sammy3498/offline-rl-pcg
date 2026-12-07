import json
import numpy as np
from src.config import ROOT
PHASE2_DIR=ROOT/'outputs'/'phase2'; PHASE4_DIR=ROOT/'outputs'/'phase4'
OUT_DIR=ROOT/'outputs'/'phase5'; OUT_DIR.mkdir(parents=True,exist_ok=True)
with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f: meta=json.load(f)
TILES=meta['tiles']; ID2TILE={int(v):k for k,v in TILES.items()}; H=meta['height']; W=meta['width']
EMPTY_ID=TILES.get('-',0); GROUND_ID=TILES.get('X'); ENEMY_ID=TILES.get('E'); PIPE_ID=TILES.get('|'); COIN_ID=TILES.get('o'); Q_ID=TILES.get('?'); BRICK_ID=TILES.get('B'); PLAYER_ID=TILES.get('S')

def col_ground_height(col):
    if GROUND_ID is None: return H
    xs=np.where(col==GROUND_ID)[0]
    return int(xs[0]) if len(xs) else H

def has_support(col,r):
    if r>=H-1: return True
    return int(col[r+1]) in (GROUND_ID,PIPE_ID)

def reward_one(state,action,next_state,done,p):
    r=0.0; ground_start=col_ground_height(action); prev_last=state[:,-1]
    if GROUND_ID is not None:
        diff=abs(ground_start-col_ground_height(prev_last))
        r+=1.0 if diff<=1 else 0.3 if diff<=2 else -0.8
        if ground_start==H: r-=0.5
        elif np.sum(action==GROUND_ID)>=2: r+=0.4
        r+=1.0 if int(action[-1])==GROUND_ID else -0.8
    if ENEMY_ID is not None:
        enemy_rows=np.where(action==ENEMY_ID)[0]
        for er in enemy_rows: r+=0.2 if has_support(action,int(er)) else -0.8
        if len(enemy_rows)>1: r-=0.2*(len(enemy_rows)-1)
    if PIPE_ID is not None:
        n=np.sum(action==PIPE_ID)
        if n: r+=0.4 if n>=2 else -0.2
    if COIN_ID is not None:
        r+=0.1*sum(cr<ground_start for cr in np.where(action==COIN_ID)[0])
    if Q_ID is not None:
        for qr in np.where(action==Q_ID)[0]: r+=-0.2 if qr<H-1 and int(action[qr+1])!=EMPTY_ID else 0.1
    if BRICK_ID is not None: r+=0.05*np.sum(action==BRICK_ID)
    if PLAYER_ID is not None: r-=0.5*np.sum(action==PLAYER_ID)
    empty_ratio=float(np.mean(action==EMPTY_ID)); bottom_empty=float(np.mean(action[max(H-3,0):]==EMPTY_ID))
    r+=0.1 if 0.25<=empty_ratio<=0.9 else -0.2
    if bottom_empty>0.66: r-=1.0
    if done==1.0: r+=1.0 if GROUND_ID is not None and ground_start<H else -1.0
    return np.float32(np.clip(r,-3.0,3.0))

def build_rewards(states,actions,next_states,dones,pos,name):
    rewards=np.zeros(len(states),dtype=np.float32)
    for i in range(len(states)): rewards[i]=reward_one(states[i],actions[i],next_states[i],dones[i],pos[i])
    for key,arr in [('states',states),('actions',actions),('next_states',next_states),('rewards',rewards),('dones',dones),('pos',pos)]: np.save(OUT_DIR/f'{name}_{key}.npy',arr)
    print(name,'reward min:',float(rewards.min()),'max:',float(rewards.max()),'mean:',float(rewards.mean()))

def run():
    for name in ('train','val','test'):
        arr=[np.load(PHASE4_DIR/f'{name}_{k}.npy',mmap_mode='r') for k in ('states','actions','next_states','dones','pos')]
        build_rewards(*arr,name)
    reward_meta={'phase':'phase5_reward_design_tuned','reward_parts':['ground continuity reward','bottom ground reward','bottom emptiness penalty','floating enemy penalty','pipe structure reward','coin placement bonus','question block placement bonus or penalty','empty density regularization','terminal column bonus','final reward clip to [-3,3]'],'tile_ids':{'empty':EMPTY_ID,'ground':GROUND_ID,'enemy':ENEMY_ID,'pipe':PIPE_ID,'coin':COIN_ID,'question':Q_ID,'brick':BRICK_ID,'player':PLAYER_ID}}
    with open(OUT_DIR/'reward_meta.json','w',encoding='utf-8') as f: json.dump(reward_meta,f,indent=2)
    print('saved:',OUT_DIR)
if __name__=='__main__': run()
