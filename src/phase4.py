import json
import numpy as np
from src.config import ROOT
PHASE2_DIR=ROOT/'outputs'/'phase2'; PHASE3_DIR=ROOT/'outputs'/'phase3'
OUT_DIR=ROOT/'outputs'/'phase4'; OUT_DIR.mkdir(parents=True,exist_ok=True)
with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f: meta=json.load(f)
with open(PHASE3_DIR/'mdp_spec.json',encoding='utf-8') as f: spec=json.load(f)
H=meta['height']; W=meta['width']; WINDOW_SIZE=spec['window_size']; NUM_TILE_TYPES=meta['num_tile_types']

def next_state_from_state_action(s,a):
    return np.concatenate([s[:,1:],a.reshape(H,1)],axis=1).astype(np.int64)

def done_from_pos(pos,width=W):
    return 1.0 if int(pos[1])==width-1 else 0.0

def build_transitions(states,actions,pos,name):
    n=len(states)
    ns=np.lib.format.open_memmap(OUT_DIR/f'{name}_next_states.npy',mode='w+',dtype=np.int64,shape=(n,H,WINDOW_SIZE))
    for lo in range(0,n,8192):
        hi=min(n,lo+8192)
        ns[lo:hi,:,:-1]=states[lo:hi,:,1:]; ns[lo:hi,:,-1]=actions[lo:hi]
    ns.flush()
    dones=(pos[:,1]==W-1).astype(np.float32); rewards=np.zeros(n,dtype=np.float32)
    for key,arr in [('states',states),('actions',actions),('rewards',rewards),('dones',dones),('pos',pos)]: np.save(OUT_DIR/f'{name}_{key}.npy',arr)
    print(name,'states:',states.shape,'actions:',actions.shape,'next_states:',ns.shape,'done count:',int(dones.sum()))

def run():
    for name in ('train','val','test'):
        s,a,p=[np.load(PHASE3_DIR/f'{name}_{k}.npy',mmap_mode='r') for k in ('states','actions','pos')]
        build_transitions(s,a,p,name)
    phase4_meta={'phase':'phase4_offline_transitions','state_shape':[H,WINDOW_SIZE],'action_shape':[H],'next_state_shape':[H,WINDOW_SIZE],'reward_shape':[1],'done_shape':[1],'reward_note':'placeholder rewards set to 0.0 for now; real rewards added in next phase','done_rule':'done=1 when current column index is width-1, else 0','num_tile_types':NUM_TILE_TYPES,'height':H,'width':W,'window_size':WINDOW_SIZE}
    with open(OUT_DIR/'transition_meta.json','w',encoding='utf-8') as f: json.dump(phase4_meta,f,indent=2)
    print('saved:',OUT_DIR)

if __name__=='__main__': run()
