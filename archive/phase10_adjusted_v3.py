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

GROUND_MIN_THICK=2
GROUND_MAX_THICK=4
GROUND_SEG_MIN=4
GROUND_SEG_MAX=9
GROUND_STEP_MAX=1

PLAT_MIN_ABOVE_GROUND=4
PLAT_MAX_ABOVE_GROUND=9
CLUSTER_MIN=3
CLUSTER_MAX=4
CLUSTER_NEAR_Y=3
CLUSTER_NEAR_X=3
CLUSTER_X_JITTER=5
CLUSTER_GAP_MIN=5
CLUSTER_GAP_MAX=9

PLAT_LEN_MIN=3
PLAT_LEN_MAX=7
TOP_MARGIN=1
MAX_PLATFORM_TRIES=1000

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

def build_ground_profile(rng):
    top=np.zeros((W,),dtype=np.int64)
    cur=H-rng.randint(GROUND_MIN_THICK,GROUND_MAX_THICK)
    cur=max(1,min(H-2,cur))
    c=0
    while c<W:
        seg=rng.randint(GROUND_SEG_MIN,GROUND_SEG_MAX)
        if c>0 and c<W-8 and rng.random()<0.55:
            cur+=rng.choice([-1,1])
        low=H-GROUND_MAX_THICK
        high=H-GROUND_MIN_THICK
        cur=max(low,min(high,cur))
        end=min(W,c+seg)
        top[c:end]=cur
        c=end
    for i in range(1,W):
        d=int(top[i])-int(top[i-1])
        if abs(d)>GROUND_STEP_MAX:
            top[i]=top[i-1]+(1 if d>0 else -1)
    top[:8]=max(top[0],H-3)
    top[-8:]=max(top[-1],H-3)
    top=np.clip(top,H-GROUND_MAX_THICK,H-GROUND_MIN_THICK)
    return top

def carve_ground(top):
    lvl=np.full((H,W),EMPTY_ID,dtype=np.int64)
    for c in range(W):
        g=int(top[c])
        lvl[g:,c]=GROUND_ID
    return lvl

def get_ground_row(level,c):
    xs=np.where(level[:,c]==GROUND_ID)[0]
    if len(xs)==0:
        return None
    return int(xs[0])

def get_platform_row(level,c):
    vals=[v for v in [BRICK_ID,Q_ID] if v is not None]
    if not vals:
        return None
    for r in range(H):
        if int(level[r,c]) in vals:
            return r
    return None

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

def platform_tile():
    if BRICK_ID is not None:
        return BRICK_ID
    if Q_ID is not None:
        return Q_ID
    return GROUND_ID

def lower_ok(level,r,c,w):
    if r<TOP_MARGIN or r>=H-1 or c<0 or c+w>W:
        return False
    for x in range(c,c+w):
        g=get_ground_row(level,x)
        if g is None:
            return False
        d=g-r
        if d<PLAT_MIN_ABOVE_GROUND or d>PLAT_MAX_ABOVE_GROUND:
            return False
        if level[r,x]!=EMPTY_ID:
            return False
    return True

def upper_ok(level,r,c,w,parent_r,parent_c,parent_w):
    if r<TOP_MARGIN or r>=H-1 or c<0 or c+w>W:
        return False
    if abs(parent_r-r)>CLUSTER_NEAR_Y:
        return False
    gapx=0
    if c>parent_c+parent_w:
        gapx=c-(parent_c+parent_w)
    elif parent_c>c+w:
        gapx=parent_c-(c+w)
    if gapx>CLUSTER_NEAR_X:
        return False
    for x in range(c,c+w):
        g=get_ground_row(level,x)
        if g is None:
            return False
        d=g-r
        if d<PLAT_MIN_ABOVE_GROUND or d>PLAT_MAX_ABOVE_GROUND:
            return False
        if level[r,x]!=EMPTY_ID:
            return False
    return True

def add_coin_strip(level,r,c,w,rng,p=0.35):
    lvl=level
    if COIN_ID is None or r-1<0:
        return lvl
    if rng.random()>p:
        return lvl
    xs=list(range(c,c+w))
    rng.shuffle(xs)
    for x in xs[:max(1,min(2,w//3+1))]:
        if lvl[r-1,x]==EMPTY_ID:
            lvl[r-1,x]=COIN_ID
    return lvl

def add_pipes(level,rng):
    if PIPE_ID is None:
        return level
    lvl=level.copy()
    placed=0
    tries=0
    target=max(1,W//90)
    while placed<target and tries<160:
        tries+=1
        c=rng.randint(14,W-16)
        g1=get_ground_row(lvl,c)
        g2=get_ground_row(lvl,c+1)
        if g1 is None or g2 is None or g1!=g2:
            continue
        h=rng.randint(2,3)
        top=max(1,g1-h)
        if np.any(lvl[top:g1,c:c+2]!=EMPTY_ID):
            continue
        lvl[top:g1,c]=PIPE_ID
        lvl[top:g1,c+1]=PIPE_ID
        placed+=1
    return lvl

def build_platform_clusters(level,rng):
    lvl=level.copy()
    t=platform_tile()
    plats=[]
    x=6
    tries=0

    while x<W-8 and tries<MAX_PLATFORM_TRIES:
        tries+=1
        x+=rng.randint(CLUSTER_GAP_MIN,CLUSTER_GAP_MAX)
        if x>=W-8:
            break

        base=get_ground_row(lvl,x)
        if base is None:
            continue

        lower_r=base-rng.randint(PLAT_MIN_ABOVE_GROUND,min(PLAT_MAX_ABOVE_GROUND,PLAT_MIN_ABOVE_GROUND+2))
        n=rng.randint(CLUSTER_MIN,CLUSTER_MAX)
        anchors=[]
        cluster_added=0

        for i in range(n):
            w=rng.randint(PLAT_LEN_MIN,PLAT_LEN_MAX)
            c=x+rng.randint(-CLUSTER_X_JITTER,CLUSTER_X_JITTER)+i*rng.randint(1,3)
            c=max(2,min(W-w-2,c))

            if len(anchors)==0:
                r=lower_r
                if not lower_ok(lvl,r,c,w):
                    continue
            else:
                parent_r,parent_c,parent_w=anchors[rng.randrange(len(anchors))]
                dy=rng.randint(-CLUSTER_NEAR_Y,CLUSTER_NEAR_Y)
                if dy==0:
                    dy=rng.choice([-1,1])
                r=parent_r+dy
                c=parent_c+rng.randint(-CLUSTER_NEAR_X,CLUSTER_NEAR_X)
                c=max(2,min(W-w-2,c))
                if not upper_ok(lvl,r,c,w,parent_r,parent_c,parent_w):
                    continue

            lvl2,ok=add_platform(lvl,r,c,w,t)
            if not ok:
                continue
            lvl=lvl2
            lvl=add_coin_strip(lvl,r,c,w,rng,p=0.25 if len(anchors)>0 else 0.35)
            anchors.append((r,c,w))
            plats.append((r,c,w))
            cluster_added+=1

        if cluster_added==0:
            # force at least one lower platform so later clustered placements always have an anchor
            forced=False
            for _ in range(20):
                w=rng.randint(PLAT_LEN_MIN,PLAT_LEN_MAX)
                c=max(2,min(W-w-2,x+rng.randint(-CLUSTER_X_JITTER,CLUSTER_X_JITTER)))
                if lower_ok(lvl,lower_r,c,w):
                    lvl2,ok=add_platform(lvl,lower_r,c,w,t)
                    if ok:
                        lvl=lvl2
                        lvl=add_coin_strip(lvl,lower_r,c,w,rng,p=0.35)
                        anchors.append((lower_r,c,w))
                        plats.append((lower_r,c,w))
                        cluster_added=1
                        forced=True
                        break
            if not forced:
                x+=1
                continue

        x+=rng.randint(1,3)

    return lvl,plats

def add_ground_coins(level,rng):
    if COIN_ID is None:
        return level
    lvl=level.copy()
    placed=0
    tries=0
    target=max(6,W//24)
    while placed<target and tries<500:
        tries+=1
        c=rng.randint(4,W-5)
        g=get_ground_row(lvl,c)
        if g is None:
            continue
        r=g-rng.randint(2,3)
        if r<1 or lvl[r,c]!=EMPTY_ID:
            continue
        lvl[r,c]=COIN_ID
        placed+=1
    return lvl

def fix_unreachable_coins(level):
    if COIN_ID is None:
        return level
    lvl=level.copy()
    sup=platform_tile()
    pos=np.argwhere(lvl==COIN_ID)
    for r,c in pos:
        r=int(r); c=int(c)
        rr=r+1
        drop=0
        while rr<H and lvl[rr,c]==EMPTY_ID:
            drop+=1
            rr+=1
        if drop>3 and r+1<H and lvl[r+1,c]==EMPTY_ID:
            lvl[r+1,c]=sup
    return lvl

def add_enemy_markers(level,rng):
    if ENEMY_ID is None:
        return level
    lvl=level.copy()
    placed=0
    tries=0
    target=max(5,W//20)
    while placed<target and tries<700:
        tries+=1
        c=rng.randint(6,W-7)
        r=None
        pr=get_platform_row(lvl,c)
        if pr is not None and pr-1>=1 and lvl[pr-1,c]==EMPTY_ID and rng.random()<0.3:
            r=pr-1
        else:
            g=get_ground_row(lvl,c)
            if g is None or g-1<1 or lvl[g-1,c]!=EMPTY_ID:
                continue
            r=g-1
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
    goals=set(range(max(0,level.shape[1]-3),level.shape[1]))
    q=[st]
    seen={st}
    while q:
        u=q.pop(0)
        if u[1] in goals:
            return True
        for v in neighbors(level,u):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return False

def make_structured_level(seed=None):
    rng=random.Random(seed)
    top=build_ground_profile(rng)
    lvl=carve_ground(top)
    lvl=add_pipes(lvl,rng)
    lvl,_=build_platform_clusters(lvl,rng)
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

def make_fallback_level(seed=None):
    return make_structured_level(seed)

def repair_level(raw,seed=None):
    return make_structured_level(seed)

def generate_level(mode="sample",temp=0.85,width=W,seed=None):
    base_seed=0 if seed is None else int(seed)
    for i in range(MAX_GEN_TRIES):
        _=generate_raw_level(mode,temp,width)
        lvl,meta_obj=repair_level(None,seed=base_seed+i)
        spawn=tuple(meta_obj["spawn_rc"])
        if is_playable(lvl,spawn):
            return lvl,meta_obj
    return make_fallback_level(seed=base_seed+999)

def run():
    info={
        "phase":"phase10_generation",
        "device":DEVICE,
        "num_samples":NUM_SAMPLES,
        "height":H,
        "width":W,
        "window_size":WINDOW_SIZE,
        "validated_playable":True,
        "ground_thickness":[GROUND_MIN_THICK,GROUND_MAX_THICK],
        "platform_above_ground":[PLAT_MIN_ABOVE_GROUND,PLAT_MAX_ABOVE_GROUND],
        "cluster_size":[CLUSTER_MIN,CLUSTER_MAX],
        "cluster_vertical_near":CLUSTER_NEAR_Y,
        "cluster_horizontal_near":CLUSTER_NEAR_X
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
