import json
import numpy as np
from src.config import ROOT

PHASE2_DIR=ROOT/'outputs'/'phase2'
OUT_DIR=ROOT/'outputs'/'phase3'; OUT_DIR.mkdir(parents=True,exist_ok=True)
WINDOW_SIZE=15
PAD_TILE='-'
with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f:
    meta=json.load(f)
train=np.load(PHASE2_DIR/'train.npy'); val=np.load(PHASE2_DIR/'val.npy'); test=np.load(PHASE2_DIR/'test.npy')
TILES=meta['tiles']; ID2TILE={int(v):k for k,v in TILES.items()}
H=meta['height']; W=meta['width']; NUM_TILE_TYPES=meta['num_tile_types']; PAD_ID=TILES[PAD_TILE]

def decode_grid(g):
    return [''.join(ID2TILE[int(x)] for x in row) for row in g]

def show_grid(g):
    print('\n'.join(decode_grid(g)))

def get_state_action_pairs(levels,window=WINDOW_SIZE):
    states=[]; actions=[]; pos=[]
    for li,lvl in enumerate(levels):
        for t in range(W):
            s=lvl[:,max(0,t-window):t]
            if s.shape[1]<window:
                pad=np.full((H,window-s.shape[1]),PAD_ID,dtype=np.int64)
                s=np.concatenate([pad,s],axis=1)
            states.append(s); actions.append(lvl[:,t].copy()); pos.append([li,t])
    return np.stack(states),np.stack(actions),np.array(pos,dtype=np.int64)

def save_pairs(name,levels):
    # Write the same arrays directly to disk rather than accumulating millions of windows in RAM.
    n=len(levels)*W
    s=np.lib.format.open_memmap(OUT_DIR/f'{name}_states.npy',mode='w+',dtype=np.int64,shape=(n,H,WINDOW_SIZE))
    a=np.lib.format.open_memmap(OUT_DIR/f'{name}_actions.npy',mode='w+',dtype=np.int64,shape=(n,H))
    p=np.lib.format.open_memmap(OUT_DIR/f'{name}_pos.npy',mode='w+',dtype=np.int64,shape=(n,2))
    for li,lvl in enumerate(levels):
        lo=li*W; hi=lo+W
        padded=np.pad(lvl,((0,0),(WINDOW_SIZE,0)),constant_values=PAD_ID)
        s[lo:hi]=np.lib.stride_tricks.sliding_window_view(padded,WINDOW_SIZE,axis=1)[:,:W,:].transpose(1,0,2)
        a[lo:hi]=lvl.T; p[lo:hi,0]=li; p[lo:hi,1]=np.arange(W)
    for x in (s,a,p): x.flush()
    print(name,'states:',s.shape,'actions:',a.shape,'pos:',p.shape)
    return s,a,p

def run():
    train_s,train_a,train_p=save_pairs('train',train)
    val_s,val_a,val_p=save_pairs('val',val)
    test_s,test_a,test_p=save_pairs('test',test)
    spec={'phase':'phase3_rl_formulation','state_definition':'previous WINDOW_SIZE columns of the partially generated level, left-padded with PAD_TILE','action_definition':'next full column to place','transition_definition':'append chosen action column to the partial level and slide the window','episode_start':'empty level','episode_end':'after width columns are generated','reward_definition':'placeholder for now, real playability-focused reward added later','window_size':WINDOW_SIZE,'pad_tile':PAD_TILE,'pad_id':PAD_ID,'height':H,'width':W,'num_tile_types':NUM_TILE_TYPES,'state_shape':[H,WINDOW_SIZE],'action_shape':[H],'train_pairs':len(train_s),'val_pairs':len(val_s),'test_pairs':len(test_s)}
    with open(OUT_DIR/'mdp_spec.json','w',encoding='utf-8') as f: json.dump(spec,f,indent=2)
    print('\nSAMPLE STATE'); show_grid(train_s[0]); print('SAMPLE ACTION COLUMN',train_a[0].tolist()); print('POSITION',train_p[0].tolist()); print('saved:',OUT_DIR)

if __name__=='__main__': run()
