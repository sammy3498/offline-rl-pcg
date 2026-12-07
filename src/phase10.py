"""Ground-first constrained generation with optional trained IQL actor reranking."""
import json
import random
from collections import deque
import numpy as np
from src.config import ROOT

PHASE2_DIR=ROOT/'outputs'/'phase2'
OUT_DIR=ROOT/'outputs'/'phase10'
OUT_DIR.mkdir(parents=True,exist_ok=True)
with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f:
    meta=json.load(f)
TILES=meta['tiles']; ID2TILE={int(v):k for k,v in TILES.items()}
H=int(meta['height']); W=int(meta['width'])
EMPTY_ID=TILES['-']; GROUND_ID=TILES['X']; BRICK_ID=TILES['B']
Q_ID=TILES.get('?'); PIPE_ID=TILES['|']; COIN_ID=TILES.get('o')
ENEMY_ID=TILES.get('E'); PLAYER_ID=TILES.get('S')
SOLID_IDS=frozenset(v for v in (GROUND_ID,BRICK_ID,Q_ID,PIPE_ID) if v is not None)
NUM_SAMPLES=5
GENERATOR_VERSION='ground_wall_iql_v2'
TILE_SIZE=32
MOVE_SPEED=3
GRAVITY=0.5
JUMP_SPEED=-10
GROUND_MIN_THICK=2
GROUND_MAX_THICK=4
PLATFORM_LEN_MIN=1
PLATFORM_LEN_MAX=5
PLATFORM_GAP_MIN=2
PLATFORM_GAP_MAX=3
MIN_GROUND_CLEARANCE=3  # empty rows, not top-to-top distance
TOP_MARGIN=2
WALL_MIN_HEIGHT=3
WALL_MAX_HEIGHT=5

def jump_height_px():
    v=float(JUMP_SPEED); rise=0
    while v+GRAVITY<0:
        v+=GRAVITY; rise-=int(v)
    return rise

JUMP_HEIGHT_PX=jump_height_px()
MAX_PLATFORM_STEP_Y=(JUMP_HEIGHT_PX-1)//TILE_SIZE

def decode_grid(g):
    return [''.join(ID2TILE[int(v)] for v in row) for row in g]

def show_grid(g): print('\n'.join(decode_grid(g)))

def save_level_txt(level,path):
    with open(path,'w',encoding='utf-8') as f: f.write('\n'.join(decode_grid(level)))

def save_level_meta(obj,path):
    with open(path,'w',encoding='utf-8') as f: json.dump(obj,f,indent=2)

def build_ground_profile(rng,width=W):
    top=np.empty(width,dtype=np.int64)
    # Start and finish on a flat two-block floor; change at most one row at a time.
    c=0; thickness=2
    while c<width:
        length=rng.randint(5,12)
        end=min(width,c+length)
        top[c:end]=H-thickness
        c=end
        if c<width-10:
            thickness=max(2,min(4,thickness+rng.choice([-1,0,1,1,-1])))
    top[:6]=H-2; top[-6:]=H-2
    for c in range(1,width):
        top[c]=np.clip(top[c],top[c-1]-1,top[c-1]+1)
    for c in range(width-2,-1,-1):
        top[c]=np.clip(top[c],top[c+1]-1,top[c+1]+1)
    return top

def carve_ground(top):
    return np.where(np.arange(H)[:,None]>=top[None,:],GROUND_ID,EMPTY_ID).astype(np.int64)

def get_ground_row(level,c):
    rows=np.flatnonzero(level[:,c]==GROUND_ID)
    return int(rows[0]) if len(rows) else None

def solid_tile(x): return int(x) in SOLID_IDS

def place_wall(level,top,c,height):
    g=int(top[c]); r=g-height
    if r<1 or not np.all(level[r:g,c]==EMPTY_ID): return None
    level[r:g,c]=PIPE_ID
    return (r,c,1,height)

def build_platforms(level,top,rng):
    """One x-disjoint sky route with varied heights; ground stays open below it.
    A first climbable wall gives access to the route. Later walls occupy selected
    gaps and do not project above the lower adjacent sky platform.
    """
    width=level.shape[1]; platforms=[]; walls=[]
    # This upper bound leaves >=3 air rows over even the highest terrain.
    low_limit=H-GROUND_MAX_THICK-MIN_GROUND_CLEARANCE-1
    if low_limit<TOP_MARGIN: raise ValueError('Level grid too short for sky clearance')
    c=9
    if width>=24:
        wall_c=7
        height=rng.choice([4,5]); first=place_wall(level,top,wall_c,height)
        if first: walls.append(first)
        prev_r=min(low_limit,int(top[wall_c])-height-1)
        prev_r=max(TOP_MARGIN,prev_r)
    else:
        c=4; prev_r=low_limit
    last_wall_c=walls[-1][1] if walls else -20
    wall_interval=rng.randint(23,36)
    goal_col=width-3
    target_r=TOP_MARGIN
    direction=-1
    while c<=goal_col-4:
        # 1..5 blocks, biased toward short islands for a ground-first layout.
        w=min(rng.choices([1,2,3,4,5],weights=[3,4,4,2,1])[0],goal_col-3-c)
        if w<1: break
        if not platforms:
            r=prev_r
        else:
            # Oscillating random walk, rather than always picking the previous row.
            if abs(prev_r-target_r)<=1 or rng.random()<0.13:
                direction=1 if direction<0 else -1
                target_r=low_limit if direction>0 else TOP_MARGIN
            rows=list(range(max(TOP_MARGIN,prev_r-MAX_PLATFORM_STEP_Y),min(low_limit,prev_r+MAX_PLATFORM_STEP_Y)+1))
            weights=[(4 if rr!=prev_r else 0.7)*(2.2 if (rr-prev_r)*direction>0 else 1) for rr in rows]
            r=rng.choices(rows,weights=weights,k=1)[0]
        assert np.all(level[r,c:c+w]==EMPTY_ID)
        level[r,c:c+w]=BRICK_ID
        p=(r,c,w); platforms.append(p)
        if len(platforms)>1:
            pr,pc,pw=platforms[-2]; gap=c-(pc+pw)
            # A wall in a three-column gap leaves one clear tile on both sides.
            if gap==3 and c-last_wall_c>=wall_interval:
                wc=pc+pw+1; g=int(top[wc]);
                hs=[h for h in range(WALL_MIN_HEIGHT,WALL_MAX_HEIGHT+1) if g-h>=max(pr,r)+1]
                if hs:
                    wall=place_wall(level,top,wc,rng.choice(hs))
                    if wall:
                        walls.append(wall); last_wall_c=wc; wall_interval=rng.randint(23,36)
        prev_r=r
        gap=rng.choices([2,3],weights=[2,3],k=1)[0]
        c+=w+gap
    return platforms,walls

def add_ground_obstacles(level,top,platforms,walls,rng):
    width=level.shape[1]; sky=np.full(width,-1,dtype=int)
    for r,c,w in platforms: sky[c:c+w]=r
    wall_cols=[c for _,c,_,_ in walls]; obstacles=[]
    c=12
    while c<width-10:
        w=rng.choice([1,1,2]); height=rng.choices([1,2],weights=[4,2])[0]
        g=int(top[c]); r=g-height
        if c+w<width-8 and np.all(top[c:c+w]==g) and all(abs(c-wc)>=4 for wc in wall_cols):
            # Keep standing and jump clearance. No ground obstacle under a low ceiling.
            cols=range(max(0,c-1),min(width,c+w+1))
            ceiling_ok=all(sky[x]<0 or r-sky[x]>=3 for x in cols)
            if ceiling_ok and np.all(level[r:g,c:c+w]==EMPTY_ID):
                level[r:g,c:c+w]=PIPE_ID
                obstacles.append((r,c,w,height)); c+=w+rng.randint(5,9); continue
        c+=1
    return obstacles

def add_entities(level,top,platforms,walls,rng):
    width=level.shape[1]; wall_cols=[c for _,c,_,_ in walls]
    # Most rewards and encounters are on the ground, not on the sky route.
    for c in range(5,width-5):
        r=int(top[c])-1
        if COIN_ID is not None and level[r,c]==EMPTY_ID and rng.random()<0.14:
            level[r,c]=COIN_ID
    for r,c,w in platforms:
        x=c+rng.randrange(w)
        if COIN_ID is not None and rng.random()<0.13 and level[r-1,x]==EMPTY_ID:
            level[r-1,x]=COIN_ID
    last=-10
    for c in range(10,width-9):
        r=int(top[c])-1
        if ENEMY_ID is None or c-last<5 or any(abs(c-wc)<3 for wc in wall_cols): continue
        if level[r,c]==EMPTY_ID and rng.random()<0.12:
            level[r,c]=ENEMY_ID; last=c
    for r,c,w in platforms:
        if ENEMY_ID is not None and w>=4 and rng.random()<0.08:
            x=c+w//2
            if level[r-1,x]==EMPTY_ID: level[r-1,x]=ENEMY_ID

def make_structured_level(seed=None,width=W):
    if width<24 or H<12: raise ValueError('Expected at least 12 rows and 24 columns')
    rng=random.Random(seed); top=build_ground_profile(rng,width); lvl=carve_ground(top)
    platforms,walls=build_platforms(lvl,top,rng)
    obstacles=add_ground_obstacles(lvl,top,platforms,walls,rng)
    add_entities(lvl,top,platforms,walls,rng)
    spawn=(int(top[2])-1,2)
    if PLAYER_ID is not None: lvl[spawn]=PLAYER_ID
    goal=width-3
    obj={'generator_version':GENERATOR_VERSION,'spawn_rc':list(spawn),'goal_x_tile':goal,'goal_ground_row':int(top[goal]),
         'sky_platforms':[list(p) for p in platforms],'walls':[list(p) for p in walls],
         'ground_obstacles':[list(p) for p in obstacles]}
    validate_layout(lvl,obj)
    return lvl,obj

def validate_layout(level,obj):
    """Check the actual grid, not only placement requests."""
    h,w=level.shape
    ground=np.argmax(level==GROUND_ID,axis=0)
    assert np.all(level[-1]==GROUND_ID)
    assert np.all((h-ground>=2)&(h-ground<=4))
    assert np.all(np.abs(np.diff(ground))<=1)
    assert np.array_equal(level==GROUND_ID,np.arange(h)[:,None]>=ground[None,:])
    expected=np.zeros_like(level,dtype=bool); prev=None
    for r,c,n in obj['sky_platforms']:
        assert 1<=n<=5 and r>=TOP_MARGIN and c>=0 and c+n<=w
        assert np.all(ground[c:c+n]-r-1>=MIN_GROUND_CLEARANCE)
        assert np.all(level[r,c:c+n]==BRICK_ID)
        assert not np.any(expected[r,c:c+n])
        if prev:
            pr,pc,pn=prev
            assert PLATFORM_GAP_MIN<=c-pc-pn<=PLATFORM_GAP_MAX
            assert abs(pr-r)*TILE_SIZE<JUMP_HEIGHT_PX
        expected[r,c:c+n]=True; prev=(r,c,n)
    assert np.array_equal(expected,level==BRICK_ID)
    greens=np.zeros_like(expected)
    for items,lo,hi in ((obj['walls'],3,5),(obj['ground_obstacles'],1,2)):
        for r,c,n,height in items:
            assert lo<=height<=hi and np.all(ground[c:c+n]==r+height)
            assert not np.any(greens[r:r+height,c:c+n])
            assert np.all(level[r:r+height,c:c+n]==PIPE_ID)
            greens[r:r+height,c:c+n]=True
    assert np.array_equal(greens,level==PIPE_ID)
    assert walkable(level,*obj['spawn_rc'])
    return True

def walkable(level,r,c):
    return 0<=r<level.shape[0] and 0<=c<level.shape[1] and not solid_tile(level[r,c])

def is_playable(level,spawn):
    # Legacy interface: only a coarse connected-air check, NOT physics validation.
    start=tuple(map(int,spawn)); h,w=level.shape
    if not walkable(level,*start): return False
    q=deque([start]); seen={start}
    while q:
        r,c=q.popleft()
        if c>=w-3: return True
        for n in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if n not in seen and walkable(level,*n): seen.add(n); q.append(n)
    return False

def make_fallback_level(seed=None): return make_structured_level(seed)

def repair_level(raw,seed=None): return make_structured_level(seed,raw.shape[1] if raw is not None else W)

# The original structural generator above is intentionally unchanged.
DEFAULT_CANDIDATES=8
_RANKER=None

def get_ranker():
    global _RANKER
    if _RANKER is None:
        from src.policy_ranker import PolicyRanker
        _RANKER=PolicyRanker()
    return _RANKER

def candidate_pool(seed,width=W,count=DEFAULT_CANDIDATES):
    if not 1<=count<=64: raise ValueError('Candidate count must be 1..64')
    seed=int(seed); rng=random.Random(seed)
    # Candidate zero exactly reproduces the former procedural generator.
    seeds=[seed]+[rng.randrange(2**63) for _ in range(count-1)]
    pool=[]
    for candidate_seed in seeds:
        lvl,obj=make_structured_level(candidate_seed,width)
        if not is_playable(lvl,obj['spawn_rc']): raise RuntimeError('Disconnected candidate')
        obj['candidate_seed']=candidate_seed
        pool.append((lvl,obj))
    return pool

def select_candidate(pool,scores,method,seed,ranker=None):
    if method=='procedural': index=0
    elif method=='iql':
        if ranker is None or len(scores)!=len(pool): raise ValueError('IQL requires policy scores for all candidates')
        index=int(np.argmax(scores))
    else: raise ValueError('Unknown method: '+method)
    lvl,obj=pool[index]; obj=dict(obj)
    obj.update(generation_method=method,generation_seed=int(seed),candidate_count=len(pool),selected_candidate=index)
    if scores is not None:
        obj['policy_logprob_per_tile']=float(scores[index]); obj['candidate_policy_scores']=[float(x) for x in scores]
    if ranker is not None: obj['policy_checkpoint']=ranker.label
    return lvl,obj

def generate_level(mode='sample',temp=0.85,width=W,seed=None,*,method='iql',candidates=DEFAULT_CANDIDATES):
    # Legacy mode/temp are retained for Phase 12 compatibility. Selection is
    # deterministic given the seed and checkpoint; no raw model samples are pasted.
    seed=random.SystemRandom().randrange(2**63) if seed is None else int(seed)
    pool=candidate_pool(seed,width,candidates if method=='iql' else 1)
    ranker=get_ranker() if method=='iql' else None
    scores=[ranker.score(lvl) for lvl,_ in pool] if ranker else None
    return select_candidate(pool,scores,method,seed,ranker)

def run():
    import argparse
    parser=argparse.ArgumentParser(description='Generate constrained game levels')
    parser.add_argument('--method',choices=['iql','procedural'],default='iql')
    parser.add_argument('--candidates',type=int,default=DEFAULT_CANDIDATES)
    args=parser.parse_args()
    for name,seed in [(f'gen_level_{i+1}',100+i) for i in range(NUM_SAMPLES)]+[('gen_level_greedy',999)]:
        lvl,obj=generate_level(seed=seed,method=args.method,candidates=args.candidates)
        np.save(OUT_DIR/f'{name}.npy',lvl); save_level_txt(lvl,OUT_DIR/f'{name}.txt'); save_level_meta(obj,OUT_DIR/f'{name}_meta.json')
        print(name,'| method:',obj['generation_method'],'| selected:',obj['selected_candidate'],'| platforms:',len(obj['sky_platforms']),'| walls:',len(obj['walls']),'| obstacles:',len(obj['ground_obstacles']),flush=True)
    save_level_meta({'phase':'phase10_generation','generator_version':GENERATOR_VERSION,'height':H,'width':W,'num_samples':NUM_SAMPLES,
        'generation_method':args.method,'candidate_count':args.candidates if args.method=='iql' else 1,
        'policy_checkpoint':get_ranker().label if args.method=='iql' else None,
        'playability_method':'layout assertions and coarse connected-air check, not full physics validation',
        'platform_length':[1,5],'horizontal_empty_tiles':[2,3],'max_platform_vertical_step':MAX_PLATFORM_STEP_Y,'jump_height_px':JUMP_HEIGHT_PX,
        'min_ground_clearance_empty_rows':MIN_GROUND_CLEARANCE,'wall_height':[3,5]},OUT_DIR/'generation_meta.json')
    print('saved:',OUT_DIR)

if __name__=='__main__': run()
