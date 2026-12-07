import json
import numpy as np
from collections import defaultdict,Counter
from src.config import ROOT
PHASE2_DIR=ROOT/'outputs'/'phase2'; PHASE3_DIR=ROOT/'outputs'/'phase3'
OUT_DIR=ROOT/'outputs'/'phase7'; OUT_DIR.mkdir(parents=True,exist_ok=True)
with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f: meta=json.load(f)
with open(PHASE3_DIR/'mdp_spec.json',encoding='utf-8') as f: spec=json.load(f)
TILES=meta['tiles']; ID2TILE={int(v):k for k,v in TILES.items()}; H=meta['height']; W=meta['width']; WINDOW_SIZE=spec['window_size']; PAD_ID=spec['pad_id']
KEY_DTYPE=np.min_scalar_type(max(TILES.values()))

def decode_grid(g): return [''.join(ID2TILE[int(x)] for x in row) for row in g]
def show_grid(g): print('\n'.join(decode_grid(g)))
def build_action_bank(actions):
    cnt=Counter(tuple(a.tolist()) for a in actions)
    return [np.array(k,dtype=np.int64) for k,v in cnt.most_common()],cnt

def state_key(state): return np.asarray(state,dtype=KEY_DTYPE).tobytes()
def build_state_action_map(states,actions):
    mp=defaultdict(Counter)
    for s,a in zip(states,actions): mp[state_key(s)][tuple(a.tolist())]+=1
    return mp

def pick_best_action(state,mp,bank):
    sk=state_key(state)
    if sk in mp and mp[sk]: return np.array(mp[sk].most_common(1)[0][0],dtype=np.int64)
    last_col=state[:,-1]; best_a=bank[0]; best_sc=-1
    for a in bank[:200]:
        sc=int(np.sum(a==last_col))
        if sc>best_sc: best_sc=sc; best_a=a
    return best_a.copy()

def next_state(state,action): return np.concatenate([state[:,1:],action.reshape(H,1)],axis=1).astype(np.int64)
def empty_state(): return np.full((H,WINDOW_SIZE),PAD_ID,dtype=np.int64)
def generate_level(mp,bank,width=W):
    s=empty_state(); cols=[]
    for _ in range(width):
        a=pick_best_action(s,mp,bank); cols.append(a.reshape(H,1)); s=next_state(s,a)
    return np.concatenate(cols,axis=1).astype(np.int64)

def save_level_txt(level,path): path.write_text('\n'.join(decode_grid(level)),encoding='utf-8')
def run():
    train_states=np.load(PHASE3_DIR/'train_states.npy',mmap_mode='r'); train_actions=np.load(PHASE3_DIR/'train_actions.npy',mmap_mode='r')
    action_bank,action_counts=build_action_bank(train_actions); state_action_map=build_state_action_map(train_states,train_actions)
    np.save(OUT_DIR/'action_bank.npy',np.stack(action_bank))
    info={'height':H,'width':W,'window_size':WINDOW_SIZE,'num_states_seen':len(state_action_map),'num_unique_actions':len(action_bank),'tiles':TILES}
    with open(OUT_DIR/'baseline_meta.json','w',encoding='utf-8') as f: json.dump(info,f,indent=2)
    for i in range(3):
        lvl=generate_level(state_action_map,action_bank,W); np.save(OUT_DIR/f'baseline_level_{i+1}.npy',lvl); save_level_txt(lvl,OUT_DIR/f'baseline_level_{i+1}.txt')
    print('unique states:',len(state_action_map),'unique action columns:',len(action_bank)); show_grid(lvl); print('saved:',OUT_DIR)
if __name__=='__main__': run()
