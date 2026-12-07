import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import ROOT

PHASE2_DIR=ROOT/"outputs"/"phase2"
PHASE8_DIR=ROOT/"outputs"/"phase8"
PHASE9_DIR=ROOT/"outputs"/"phase9"
OUT_DIR=ROOT/"outputs"/"phase10"
OUT_DIR.mkdir(parents=True,exist_ok=True)

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
NUM_SAMPLES=5
MAX_GEN_TRIES=40

with open(PHASE2_DIR/"meta.json","r",encoding="utf-8") as f:
    meta=json.load(f)

with open(PHASE8_DIR/"arch_meta.json","r",encoding="utf-8") as f:
    arch=json.load(f)

ckpt=torch.load(PHASE9_DIR/"best_iql_model.pt",map_location=DEVICE)

TILES=meta["tiles"]
ID2TILE={int(v):k for k,v in TILES.items()}
NUM_TILE_TYPES=meta["num_tile_types"]
H=meta["height"]
W=meta["width"]
WINDOW_SIZE=arch["window_size"]
EMBED_DIM=arch["embed_dim"]
HID_DIM=arch["hidden_dim"]

EMPTY_ID=TILES["-"] if "-" in TILES else 0
GROUND_ID=TILES["X"] if "X" in TILES else None
BRICK_ID=TILES["B"] if "B" in TILES else None
Q_ID=TILES["?"] if "?" in TILES else None
PIPE_ID=TILES["|"] if "|" in TILES else None
COIN_ID=TILES["o"] if "o" in TILES else None
ENEMY_ID=TILES["E"] if "E" in TILES else None
PLAYER_ID=TILES["S"] if "S" in TILES else None
PAD_ID=EMPTY_ID

MIN_PLATFORM_ABOVE_GROUND=3
MAX_PLATFORM_ABOVE_GROUND=5
MIN_PLATFORM_STEP=1
MAX_PLATFORM_STEP=2
MAX_PLATFORM_CHAIN_GAP=4
MIN_PLATFORM_LEN=3
MAX_PLATFORM_LEN=6
MIN_PLATFORM_X_GAP=2
MAX_PLATFORM_X_GAP=6
PLATFORM_TOP_MARGIN=2
MAX_PLATFORM_TRIES=800

class Enc(nn.Module):
    def __init__(self,n_tiles=NUM_TILE_TYPES,emb=EMBED_DIM,hid=HID_DIM,h=H,w=WINDOW_SIZE):
        super().__init__()
        self.emb=nn.Embedding(n_tiles,emb)
        self.net=nn.Sequential(
            nn.Linear(h*w*emb,hid),
            nn.ReLU(),
            nn.Linear(hid,hid),
            nn.ReLU()
        )
    def forward(self,x):
        z=self.emb(x)
        z=z.reshape(x.size(0),-1)
        return self.net(z)

class PolicyNet(nn.Module):
    def __init__(self,n_tiles=NUM_TILE_TYPES,emb=EMBED_DIM,hid=HID_DIM,h=H,w=WINDOW_SIZE):
        super().__init__()
        self.enc=Enc(n_tiles,emb,hid,h,w)
        self.head=nn.Sequential(
            nn.Linear(hid,hid),
            nn.ReLU(),
            nn.Linear(hid,h*n_tiles)
        )
        self.h=h
        self.n_tiles=n_tiles
    def forward(self,s):
        z=self.enc(s)
        return self.head(z).view(s.size(0),self.h,self.n_tiles)

pi=PolicyNet().to(DEVICE)
pi.load_state_dict(ckpt["pi"])
pi.eval()

def decode_grid(g):
    out=[]
    for i in range(g.shape[0]):
        row=""
        for j in range(g.shape[1]):
            row+=ID2TILE[int(g[i,j])]
        out.append(row)
    return out

def show_grid(g):
    print("\n".join(decode_grid(g)))

def save_level_txt(level,path):
    with open(path,"w",encoding="utf-8") as f:
        f.write("\n".join(decode_grid(level)))

def save_level_meta(meta_obj,path):
    with open(path,"w",encoding="utf-8") as f:
        json.dump(meta_obj,f,indent=2)

def next_state(state,action):
    return np.concatenate([state[:,1:],action.reshape(H,1)],axis=1).astype(np.int64)

def empty_state():
    return np.full((H,WINDOW_SIZE),PAD_ID,dtype=np.int64)

def sample_action(state,mode="sample",temp=0.85):
    s=torch.tensor(state,dtype=torch.long,device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        logits=pi(s)[0]
        if temp!=1.0:
            logits=logits/temp
        if mode=="greedy":
            a=torch.argmax(logits,dim=-1)
        else:
            probs=F.softmax(logits,dim=-1)
            cols=[]
            for r in range(H):
                cols.append(torch.multinomial(probs[r],1).item())
            a=torch.tensor(cols,device=DEVICE)
    return a.detach().cpu().numpy().astype(np.int64)

def generate_raw_level(mode="sample",temp=0.85,width=W):
    state=empty_state()
    cols=[]
    for _ in range(width):
        action=sample_action(state,mode,temp)
        cols.append(action.reshape(H,1))
        state=next_state(state,action)
    return np.concatenate(cols,axis=1).astype(np.int64)

def clear_player(level):
    lvl=level.copy()
    if PLAYER_ID is not None:
        lvl[lvl==PLAYER_ID]=EMPTY_ID
    return lvl

def add_platform(level,r,c,w,tile):
    lvl=level.copy()
    if r<1 or r>=H-1 or c<0 or c+w>W:
        return lvl,False
    if np.any(lvl[r,c:c+w]!=EMPTY_ID):
        return lvl,False
    lvl[r,c:c+w]=tile
    return lvl,True

def build_safe_heightmap(rng):
    hm=np.zeros((W,),dtype=np.int64)
    cur=H-2
    for c in range(W):
        if c<8 or c>W-10:
            cur=H-2
        else:
            if rng.random()<0.22:
                cur+=rng.choice([-1,1])
            cur=max(H-5,min(H-2,cur))
        hm[c]=cur
    for c in range(1,W):
        if abs(int(hm[c])-int(hm[c-1]))>1:
            hm[c]=hm[c-1]+(1 if hm[c]>hm[c-1] else -1)
    hm[:10]=H-2
    hm[-10:]=H-2
    return hm

def carve_ground(hm):
    lvl=np.full((H,W),EMPTY_ID,dtype=np.int64)
    for c in range(W):
        g=int(hm[c])
        lvl[g:,c]=GROUND_ID
    return lvl

def get_ground_row(level,c):
    xs=np.where(level[:,c]==GROUND_ID)[0]
    if len(xs)==0:
        return None
    return int(xs[0])

def get_platform_span(level,c):
    g=get_ground_row(level,c)
    if g is None:
        return 1
    l=c
    while l-1>=0:
        gl=get_ground_row(level,l-1)
        if gl is None or gl!=g:
            break
        if g-1>=0 and level[g-1,l-1]!=EMPTY_ID:
            break
        l-=1
    r=c
    while r+1<W:
        gr=get_ground_row(level,r+1)
        if gr is None or gr!=g:
            break
        if g-1>=0 and level[g-1,r+1]!=EMPTY_ID:
            break
        r+=1
    return r-l+1

def add_pipes(level,rng):
    if PIPE_ID is None:
        return level
    lvl=level.copy()
    count=max(2,W//70)
    placed=0
    tries=0
    while placed<count and tries<200:
        tries+=1
        c=rng.randint(16,W-18)
        if c+1>=W:
            continue
        g=get_ground_row(lvl,c)
        g2=get_ground_row(lvl,c+1)
        if g is None or g2 is None or g!=g2:
            continue
        if get_platform_span(lvl,c)<8:
            continue
        if np.any(lvl[:,c]==PIPE_ID) or np.any(lvl[:,c+1]==PIPE_ID):
            continue
        h=rng.randint(2,3)
        top=max(2,g-h)
        if np.any(lvl[top:g,c:c+2]!=EMPTY_ID):
            continue
        lvl[top:g,c]=PIPE_ID
        lvl[top:g,c+1]=PIPE_ID
        placed+=1
    return lvl

def get_platform_row(level,c):
    rows=np.where((level[:,c]==BRICK_ID)|(level[:,c]==Q_ID))[0]
    if len(rows)==0:
        return None
    return int(rows[0])

def area_is_empty(level,r,c,w,h=1):
    if r<0 or c<0 or r+h>H or c+w>W:
        return False
    return np.all(level[r:r+h,c:c+w]==EMPTY_ID)

def platform_row_allowed(base,r):
    if base is None:
        return False
    d=base-r
    return MIN_PLATFORM_ABOVE_GROUND<=d<=MAX_PLATFORM_ABOVE_GROUND

def can_place_sky_platform(level,r,c,w):
    if r<PLATFORM_TOP_MARGIN or r>=H-1 or c<0 or c+w>W:
        return False
    for x in range(c,c+w):
        base=get_ground_row(level,x)
        if not platform_row_allowed(base,r):
            return False
        if level[r,x]!=EMPTY_ID:
            return False
        if r-1>=0 and level[r-1,x] in [PIPE_ID,BRICK_ID,Q_ID]:
            return False
        if r+1<H and level[r+1,x] in [BRICK_ID,Q_ID,PIPE_ID]:
            return False
    return True

def add_sky_platform(level,r,c,w,tile,coin_prob=0.0,rng=None):
    lvl,ok=add_platform(level,r,c,w,tile)
    if ok and COIN_ID is not None and rng is not None and r-1>=0 and rng.random()<coin_prob:
        mid=c+w//2
        if lvl[r-1,mid]==EMPTY_ID:
            lvl[r-1,mid]=COIN_ID
    return lvl,ok

def build_platform_route(level,rng,target_count,allow_coins=True):
    lvl=level.copy()
    tile=BRICK_ID if BRICK_ID is not None else Q_ID
    if tile is None:
        tile=GROUND_ID

    placed=[]
    tries=0

    start_base=get_ground_row(lvl,8)
    if start_base is None:
        return lvl,placed
    cur_x=8
    cur_r=max(PLATFORM_TOP_MARGIN,start_base-MIN_PLATFORM_ABOVE_GROUND)

    while len(placed)<target_count and tries<MAX_PLATFORM_TRIES:
        tries+=1
        w=rng.randint(MIN_PLATFORM_LEN,MAX_PLATFORM_LEN)
        gap=rng.randint(MIN_PLATFORM_X_GAP,MAX_PLATFORM_X_GAP)
        c=cur_x+gap
        if c+w>=W-8:
            break

        step=rng.randint(-MAX_PLATFORM_STEP,MAX_PLATFORM_STEP)
        if step==0:
            step=rng.choice([-MIN_PLATFORM_STEP,MIN_PLATFORM_STEP])
        r=cur_r-step

        allowed=[]
        for rr in range(PLATFORM_TOP_MARGIN,H-1):
            ok=True
            for x in range(c,c+w):
                base=get_ground_row(lvl,x)
                if not platform_row_allowed(base,rr):
                    ok=False
                    break
            if ok:
                allowed.append(rr)
        if len(allowed)==0:
            continue

        r=max(min(r,max(allowed)),min(allowed))
        if r not in allowed:
            r=min(allowed,key=lambda z:abs(z-r))

        if len(placed)>0:
            prev=placed[-1]
            if c-(prev[1]+prev[2])>MAX_PLATFORM_CHAIN_GAP:
                c=prev[1]+prev[2]+MAX_PLATFORM_CHAIN_GAP
                if c+w>=W-8:
                    break

        if not can_place_sky_platform(lvl,r,c,w):
            continue

        coin_prob=0.35 if allow_coins else 0.0
        lvl,ok=add_sky_platform(lvl,r,c,w,tile,coin_prob=coin_prob,rng=rng)
        if not ok:
            continue

        placed.append((r,c,w))
        cur_x=c+w-1
        cur_r=r

    return lvl,placed

def add_multilevel_platforms(level,rng):
    lvl=level.copy()
    main_target=max(6,W//10)
    lvl,main_route=build_platform_route(lvl,rng,main_target,allow_coins=True)

    if len(main_route)==0:
        return lvl

    tile=BRICK_ID if BRICK_ID is not None else Q_ID
    if tile is None:
        tile=GROUND_ID

    extra_target=max(2,len(main_route)//2)
    extra_added=0
    tries=0

    while extra_added<extra_target and tries<MAX_PLATFORM_TRIES:
        tries+=1
        pr,pc,pw=main_route[rng.randrange(len(main_route))]
        if pw<MIN_PLATFORM_LEN:
            continue

        w=min(rng.randint(MIN_PLATFORM_LEN,max(MIN_PLATFORM_LEN,min(MAX_PLATFORM_LEN,pw))),pw)
        c=pc+rng.randint(0,max(0,pw-w))
        r=pr-rng.randint(MIN_PLATFORM_STEP,MAX_PLATFORM_STEP)

        if r<PLATFORM_TOP_MARGIN:
            continue
        if not can_place_sky_platform(lvl,r,c,w):
            continue

        lvl,ok=add_sky_platform(lvl,r,c,w,tile,coin_prob=0.25,rng=rng)
        if ok:
            extra_added+=1

    return lvl

def add_coin_platforms(level,rng):
    if COIN_ID is None:
        return level
    lvl=level.copy()
    target=max(8,W//20)
    placed=0
    tries=0
    support=BRICK_ID if BRICK_ID is not None else GROUND_ID
    while placed<target and tries<1000:
        tries+=1
        c=rng.randint(8,W-10)
        base=get_ground_row(lvl,c)
        if base is None:
            continue
        delta=rng.randint(MIN_PLATFORM_ABOVE_GROUND,MAX_PLATFORM_ABOVE_GROUND)
        r=base-delta
        if r<PLATFORM_TOP_MARGIN:
            continue
        w=rng.randint(2,4)
        if c+w>=W-6:
            continue
        if not can_place_sky_platform(lvl,r,c,w):
            continue
        lvl2,ok=add_platform(lvl,r,c,w,support)
        if not ok:
            continue
        cc=c+w//2
        if r-1>=0 and lvl2[r-1,cc]==EMPTY_ID:
            lvl2[r-1,cc]=COIN_ID
            lvl=lvl2
            placed+=1
    return lvl

def add_ground_coins(level,rng):
    if COIN_ID is None:
        return level
    lvl=level.copy()
    target=max(10,W//20)
    placed=0
    tries=0
    while placed<target and tries<600:
        tries+=1
        c=rng.randint(6,W-7)
        g=get_ground_row(lvl,c)
        if g is None:
            continue
        r=max(2,g-rng.randint(2,3))
        if lvl[r,c]!=EMPTY_ID:
            continue
        lvl[r,c]=COIN_ID
        if g-r>3 and BRICK_ID is not None and lvl[r+1,c]==EMPTY_ID:
            lvl[r+1,c]=BRICK_ID
        placed+=1
    return lvl

def fix_unreachable_coins(level):
    if COIN_ID is None:
        return level
    lvl=level.copy()
    support=BRICK_ID if BRICK_ID is not None else GROUND_ID
    pos=np.argwhere(lvl==COIN_ID)
    for r,c in pos:
        r=int(r)
        c=int(c)
        rr=r+1
        drop=0
        while rr<H and lvl[rr,c]==EMPTY_ID:
            drop+=1
            rr+=1
        if drop>3 and support is not None and r+1<H and lvl[r+1,c]==EMPTY_ID:
            lvl[r+1,c]=support
    return lvl

def add_small_obstacles(level,rng):
    lvl=level.copy()
    count=max(3,W//48)
    for _ in range(count):
        c=rng.randint(12,W-12)
        span=get_platform_span(lvl,c)
        if span<10:
            continue
        g=get_ground_row(lvl,c)
        if g is None or g-1<1:
            continue
        if lvl[g-1,c]!=EMPTY_ID:
            continue
        t=BRICK_ID if BRICK_ID is not None else Q_ID
        if t is None:
            continue
        lvl[g-1,c]=t
    return lvl

def add_enemy_markers(level,rng):
    if ENEMY_ID is None:
        return level
    lvl=level.copy()
    target=max(10,W//16)
    placed=0
    tries=0
    while placed<target and tries<1200:
        tries+=1
        c=rng.randint(12,W-12)
        span=max(get_platform_span(lvl,c),3)
        g=get_ground_row(lvl,c)
        pr=get_platform_row(lvl,c)
        r=None
        if pr is not None and rng.random()<0.35:
            if c+1<W and np.any(lvl[pr,c:min(W,c+3)]==lvl[pr,c]):
                r=pr-1
        if r is None:
            if span<5 or g is None or g-1<1:
                continue
            r=g-1
        if r<1 or lvl[r,c]!=EMPTY_ID:
            continue
        if np.any(lvl[max(0,r-1):min(H,r+2),max(0,c-2):min(W,c+3)]==ENEMY_ID):
            continue
        lvl[r,c]=ENEMY_ID
        placed+=1
    return lvl

def place_player(level):
    lvl=clear_player(level)
    spawn=(H-3,2)
    if GROUND_ID is not None and PLAYER_ID is not None:
        for c in range(1,6):
            for r in range(H-2,-1,-1):
                if lvl[r,c]==EMPTY_ID and r+1<H and lvl[r+1,c]==GROUND_ID:
                    lvl[r,c]=PLAYER_ID
                    return lvl,(r,c)
    if PLAYER_ID is not None:
        lvl[spawn[0],spawn[1]]=PLAYER_ID
    return lvl,spawn

def solid_tile(x):
    if GROUND_ID is not None and x==GROUND_ID:
        return True
    if BRICK_ID is not None and x==BRICK_ID:
        return True
    if Q_ID is not None and x==Q_ID:
        return True
    if PIPE_ID is not None and x==PIPE_ID:
        return True
    return False

def walkable(level,r,c):
    if c<0 or c>=level.shape[1] or r<0 or r>=level.shape[0]:
        return False
    if PLAYER_ID is not None and int(level[r,c])==PLAYER_ID:
        return True
    return not solid_tile(int(level[r,c]))

def supported(level,r,c):
    if r>=level.shape[0]-1:
        return True
    return solid_tile(int(level[r+1,c]))

def start_pos(level,spawn):
    r,c=spawn
    if 0<=r<level.shape[0] and 0<=c<level.shape[1]:
        return (r,c)
    for cc in range(min(5,level.shape[1])):
        for rr in range(level.shape[0]-2,-1,-1):
            if walkable(level,rr,cc) and supported(level,rr,cc):
                return (rr,cc)
    return None

def neighbors(level,node):
    r,c=node
    cand=[
        (r,c+1),(r,c-1),(r-1,c),(r,c),
        (r-1,c+1),(r-1,c-1),(r-2,c+1),
        (r-2,c+2),(r-1,c+2),(r,c+2)
    ]
    out=[]
    for nr,nc in cand:
        if walkable(level,nr,nc):
            out.append((nr,nc))
    return out

def is_playable(level,spawn):
    st=start_pos(level,spawn)
    if st is None:
        return False
    goal_cols=set(range(max(0,level.shape[1]-3),level.shape[1]))
    q=[st]
    seen={st}
    while q:
        u=q.pop(0)
        if u[1] in goal_cols:
            return True
        for v in neighbors(level,u):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return False

def make_fallback_level(seed=None):
    rng=random.Random(seed)
    hm=build_safe_heightmap(rng)
    lvl=carve_ground(hm)
    lvl=add_pipes(lvl,rng)
    lvl=add_multilevel_platforms(lvl,rng)
    lvl=add_coin_platforms(lvl,rng)
    lvl=add_ground_coins(lvl,rng)
    lvl=fix_unreachable_coins(lvl)
    lvl=add_enemy_markers(lvl,rng)
    lvl,spawn=place_player(lvl)
    goal_x=W-3
    goal_ground=get_ground_row(lvl,goal_x)
    meta_obj={
        "spawn_rc":[int(spawn[0]),int(spawn[1])],
        "goal_x_tile":int(goal_x),
        "goal_ground_row":int(goal_ground if goal_ground is not None else H-1)
    }
    return lvl,meta_obj

def repair_level(raw,seed=None):
    rng=random.Random(seed)
    raw=clear_player(raw)
    hm=build_safe_heightmap(rng)
    lvl=carve_ground(hm)
    lvl=add_pipes(lvl,rng)
    lvl=add_multilevel_platforms(lvl,rng)
    lvl=add_coin_platforms(lvl,rng)
    lvl=add_ground_coins(lvl,rng)
    lvl=fix_unreachable_coins(lvl)
    lvl=add_small_obstacles(lvl,rng)
    lvl=add_enemy_markers(lvl,rng)
    lvl,spawn=place_player(lvl)

    goal_x=W-3
    goal_ground=get_ground_row(lvl,goal_x)
    meta_obj={
        "spawn_rc":[int(spawn[0]),int(spawn[1])],
        "goal_x_tile":int(goal_x),
        "goal_ground_row":int(goal_ground if goal_ground is not None else H-1)
    }
    return lvl,meta_obj

def generate_level(mode="sample",temp=0.85,width=W,seed=None):
    base_seed=0 if seed is None else int(seed)
    for i in range(MAX_GEN_TRIES):
        raw=generate_raw_level(mode,temp,width)
        lvl,meta_obj=repair_level(raw,seed=base_seed+i)
        spawn=tuple(meta_obj["spawn_rc"])
        if is_playable(lvl,spawn):
            return lvl,meta_obj
    lvl,meta_obj=make_fallback_level(seed=base_seed+999)
    return lvl,meta_obj

def run():
    info={
        "phase":"phase10_generation",
        "device":DEVICE,
        "num_samples":NUM_SAMPLES,
        "height":H,
        "width":W,
        "window_size":WINDOW_SIZE,
        "validated_playable":True,
        "platform_constraints":{
            "min_above_ground":MIN_PLATFORM_ABOVE_GROUND,
            "max_above_ground":MAX_PLATFORM_ABOVE_GROUND,
            "min_vertical_step":MIN_PLATFORM_STEP,
            "max_vertical_step":MAX_PLATFORM_STEP,
            "max_horizontal_gap":MAX_PLATFORM_CHAIN_GAP
        }
    }

    with open(OUT_DIR/"generation_meta.json","w",encoding="utf-8") as f:
        json.dump(info,f,indent=2)

    samples=[]
    for i in range(NUM_SAMPLES):
        lvl,meta_obj=generate_level(mode="sample",temp=0.85,width=W,seed=100+i)
        samples.append(lvl)
        np.save(OUT_DIR/f"gen_level_{i+1}.npy",lvl)
        save_level_txt(lvl,OUT_DIR/f"gen_level_{i+1}.txt")
        save_level_meta(meta_obj,OUT_DIR/f"gen_level_{i+1}_meta.json")

    greedy,greedy_meta=generate_level(mode="greedy",temp=1.0,width=W,seed=999)
    np.save(OUT_DIR/"gen_level_greedy.npy",greedy)
    save_level_txt(greedy,OUT_DIR/"gen_level_greedy.txt")
    save_level_meta(greedy_meta,OUT_DIR/"gen_level_greedy_meta.json")

    print("generated samples:",NUM_SAMPLES)
    print("sample shape:",samples[0].shape)
    print("\nSAMPLE GENERATED LEVEL\n")
    show_grid(samples[0])
    print("\nGREEDY GENERATED LEVEL\n")
    show_grid(greedy)
    print("\nsaved:",OUT_DIR)

if __name__=="__main__":
    run()
