import json
import sys
import math
import numpy as np
import pygame
from src.config import ROOT
from src.phase10 import (generate_level, save_level_txt, is_playable,
                         GENERATOR_VERSION, TILE_SIZE, GRAVITY, MOVE_SPEED, JUMP_SPEED,
                         JUMP_HEIGHT_PX)

PHASE2_DIR=ROOT/"outputs"/"phase2"
PHASE10_DIR=ROOT/"outputs"/"phase10"

with open(PHASE2_DIR/"meta.json","r",encoding="utf-8") as f:
    meta=json.load(f)

TILES=meta["tiles"]
ID2TILE={int(v):k for k,v in TILES.items()}
H=meta["height"]
W=meta["width"]

EMPTY_ID=TILES["-"] if "-" in TILES else 0
GROUND_ID=TILES["X"] if "X" in TILES else None
BRICK_ID=TILES["B"] if "B" in TILES else None
Q_ID=TILES["?"] if "?" in TILES else None
PIPE_ID=TILES["|"] if "|" in TILES else None
COIN_ID=TILES["o"] if "o" in TILES else None
ENEMY_ID=TILES["E"] if "E" in TILES else None
PLAYER_ID=TILES["S"] if "S" in TILES else None

FPS=60
ENEMY_SPEED=1.2
FAST_ENEMY_SPEED=6.0
BULLET_SPEED=5.5
SHOOT_INTERVAL_MS=1500
SCREEN_W=1280
SCREEN_H=720
RESTART_DELAY_MS=700
YOFF=SCREEN_H-(H*TILE_SIZE)

# Celeste-style single-air-dash tuning.
DASH_SPEED=11.0
DASH_DURATION_FRAMES=10
DASH_COOLDOWN_MS=180
STAMINA_SECONDS=7.0
CLIMB_SPEED=2
WALL_SLIDE_SPEED=2
WALL_BOOST_HEIGHT=JUMP_HEIGHT_PX*0.5
WALL_BOOST_SPEED=math.sqrt(2*GRAVITY*WALL_BOOST_HEIGHT)+GRAVITY
TRAIL_LIFETIME_MS=300
TRAIL_INTERVAL_MS=32
TEXTURE_DIR=ROOT/"assets"/"textures"
TEXTURES={}
ANIMATIONS={}
CLOUDS=[]
TRAIL_SPRITES={}


def load_textures():
    def image(name):
        path=TEXTURE_DIR/(name+".png")
        if not path.is_file():
            raise FileNotFoundError(f"Missing texture: {path}. Copy the assets folder into the project root.")
        return pygame.image.load(str(path)).convert_alpha()

    for name in ("grass","dirt","brick","green_block","question"):
        TEXTURES[name]=pygame.transform.scale(image(name),(TILE_SIZE,TILE_SIZE))

    cloud=image("cloud")
    CLOUDS.clear()
    # 50% smaller than the previous textured build.
    for w,h in ((48,22),(72,33),(96,44)):
        sprite=pygame.transform.scale(cloud,(w,h))
        sprite.set_alpha(165)
        CLOUDS.append(sprite)

    specs={
        "player_idle":(26,28,1), "player_walk":(26,28,4),
        "player_jump":(26,28,1), "enemy_moving":(24,24,4),
        "enemy_fast":(24,24,4), "enemy_jump":(24,24,4),
        "enemy_shooter":(24,24,4), "coin":(24,24,6),
        "bullet":(10,10,2),
    }
    for name,(w,h,n) in specs.items():
        sheet=image(name)
        if sheet.get_size()!=(w*n,h):
            raise ValueError(f"Invalid sprite sheet dimensions for {name}: got {sheet.get_size()}, expected {(w*n,h)}")
        frames=[sheet.subsurface((i*w,0,w,h)).copy() for i in range(n)]
        ANIMATIONS[name]=(frames,[pygame.transform.flip(f,True,False) for f in frames])
    # Cyan-tinted silhouettes retain the actual alpha mask of the original art.
    TRAIL_SPRITES.clear()
    for flip in (False,True):
        original=ANIMATIONS["player_jump"][int(flip)][0]
        mask=pygame.mask.from_surface(original)
        trail=pygame.Surface(original.get_size(),pygame.SRCALPHA)
        mask.to_surface(surface=trail,setcolor=(57,193,235,255),unsetcolor=(0,0,0,0))
        TRAIL_SPRITES[flip]=trail



def draw_background(screen,camx):
    screen.fill((135,206,235))
    offset=int(camx*0.32)
    first=offset//190-1
    last=(offset+SCREEN_W)//190+2
    for i in range(first,last):
        x=i*190+((i*73+19)%61)-offset
        y=36+((i*91+31)%150)
        screen.blit(CLOUDS[i%len(CLOUDS)],(x,y))


def draw_sprite(screen,name,rect,camx,frame=0,flip=False):
    normal,mirrored=ANIMATIONS[name]
    frames=mirrored if flip else normal
    img=frames[frame%len(frames)]
    screen.blit(img,(rect.centerx-img.get_width()//2-camx,rect.bottom-img.get_height()))


def sy(y):
    return y+YOFF


def solid_id(x):
    return x in [GROUND_ID,BRICK_ID,Q_ID,PIPE_ID]


class Button:
    def __init__(self,x,y,w,h,text):
        self.rect=pygame.Rect(x,y,w,h)
        self.text=text
    def draw(self,screen,font,fill=(240,240,240),txt=(20,20,20)):
        pygame.draw.rect(screen,fill,self.rect,border_radius=12)
        pygame.draw.rect(screen,(40,40,40),self.rect,3,border_radius=12)
        surf=font.render(self.text,True,txt)
        screen.blit(surf,(self.rect.centerx-surf.get_width()//2,self.rect.centery-surf.get_height()//2))


class Player:
    def __init__(self,x,y):
        self.rect=pygame.Rect(x,y,TILE_SIZE-6,TILE_SIZE-4)
        self.vx=0.0; self.vy=0.0
        self.on_ground=False; self.coins=0; self.alive=True; self.win=False
        self.facing=1
        self.dash_available=True; self.dashing=False; self.dash_timer=0
        self.dash_vx=0.0; self.dash_vy=0.0; self.dash_cooldown_until=0
        self.grabbing=False; self.grab_side=0
        self.wall_boost_remaining=0.0; self.wall_boost_vy=0.0
        self.stamina=STAMINA_SECONDS; self.exhausted=False
        self.trail=[]; self.last_trail=-10000

    def move_and_collide(self,tiles):
        # Resolve each axis independently; movement never exceeds a tile per frame.
        # Sort only intersecting tiles to resolve the nearest face first.
        dx=int(self.vx); dy=int(self.vy)
        hit_x=hit_y=False
        self.rect.x+=dx
        if dx:
            hits=[t for t in tiles if self.rect.colliderect(t)]
            if hits:
                if dx>0: self.rect.right=min(t.left for t in hits)
                else: self.rect.left=max(t.right for t in hits)
                self.vx=0; hit_x=True
        self.rect.y+=dy
        if dy:
            hits=[t for t in tiles if self.rect.colliderect(t)]
            if hits:
                if dy>0: self.rect.bottom=min(t.top for t in hits)
                else: self.rect.top=max(t.bottom for t in hits)
                self.vy=0; hit_y=True
        # A one-pixel foot probe also preserves grounded state on zero-motion frames.
        self.on_ground=self.vy>=0 and any(self.rect.move(0,1).colliderect(t) for t in tiles)
        if self.on_ground: self.vy=0
        return hit_x,hit_y

    def wall_contact(self,tiles,preferred=0):
        # Only actual side faces: exclude surfaces under the feet.
        sides=(preferred,-preferred) if preferred in (-1,1) else (self.facing,-self.facing)
        for side in sides:
            probe=self.rect.inflate(0,-4).move(side*2,0)
            hits=[t for t in tiles if probe.colliderect(t) and
                  (t.left>=self.rect.right if side>0 else t.right<=self.rect.left)]
            if hits: return side
        return 0

    def refresh_resources(self):
        if self.on_ground and not self.grabbing and not self.dashing:
            self.dash_available=True
            self.stamina=STAMINA_SECONDS
            self.exhausted=False

    def release_grab(self):
        self.grabbing=False; self.grab_side=0
        self.wall_boost_remaining=0.0; self.wall_boost_vy=0.0

    def try_grab(self,tiles,preferred=0):
        if self.grabbing or self.dashing or self.exhausted or self.stamina<=0:
            return
        side=self.wall_contact(tiles,preferred)
        if side:
            self.grabbing=True; self.grab_side=side; self.facing=side
            self.vx=self.vy=0

    def update_grab(self,tiles,vertical,dt,jump_pressed=False):
        side=self.grab_side
        self.stamina=max(0.0,self.stamina-max(0,dt))
        if self.stamina<=1e-6:
            self.stamina=0; self.exhausted=True; self.release_grab()
            self.vx=0; self.vy=WALL_SLIDE_SPEED
            self.move_and_collide(tiles)
            return
        # A fresh SPACE press starts one upward boost. Holding SPACE cannot
        # restart it, and additional presses during an active boost are ignored.
        if jump_pressed and self.wall_boost_remaining<=0:
            self.wall_boost_remaining=WALL_BOOST_HEIGHT
            self.wall_boost_vy=-WALL_BOOST_SPEED
        self.vx=0
        boosting=self.wall_boost_remaining>0
        if boosting:
            self.wall_boost_vy=min(-1.0,self.wall_boost_vy+GRAVITY)
            self.vy=-min(self.wall_boost_remaining,max(1,-int(self.wall_boost_vy)))
        else:
            self.vy=vertical*CLIMB_SPEED
        old_y=self.rect.y
        moving_up=self.vy<0
        _,hit_y=self.move_and_collide(tiles)
        if boosting:
            self.wall_boost_remaining=max(0.0,self.wall_boost_remaining-max(0,old_y-self.rect.y))
            if hit_y or self.wall_boost_remaining<=0:
                self.wall_boost_remaining=0.0; self.wall_boost_vy=0.0; self.vy=0
        if self.wall_contact(tiles,side)==side: return
        # Step onto the wall lip when climbing or boosting past its top.
        if moving_up:
            for step in range(1,self.rect.w+1):
                candidate=self.rect.move(side*step,0)
                if any(candidate.colliderect(t) for t in tiles): break
                if any(candidate.move(0,1).colliderect(t) for t in tiles):
                    self.rect=candidate; self.on_ground=True; self.vy=0
                    self.release_grab(); self.refresh_resources(); return
            if any(self.rect.move(side*2,2).colliderect(t) for t in tiles): return
        self.release_grab()
        self.vy=0

    def emit_trail(self,now,force=False):
        if force or now-self.last_trail>=TRAIL_INTERVAL_MS:
            self.trail.append((self.rect.copy(),self.facing>0,now)); self.last_trail=now
            self.trail=self.trail[-12:]

    def start_dash(self,dx,dy,now):
        if self.dashing or not self.dash_available or now<self.dash_cooldown_until: return False
        if dx==0 and dy==0: dx=self.facing
        mag=math.hypot(dx,dy)
        self.release_grab()
        self.dashing=True; self.dash_available=False
        self.dash_timer=DASH_DURATION_FRAMES; self.dash_cooldown_until=now+DASH_COOLDOWN_MS
        self.dash_vx=DASH_SPEED*dx/mag; self.dash_vy=DASH_SPEED*dy/mag
        self.vx=self.dash_vx; self.vy=self.dash_vy
        if dx: self.facing=1 if dx>0 else -1
        self.emit_trail(now,True)
        return True

    def update_dash(self,tiles,now):
        self.vx=self.dash_vx; self.vy=self.dash_vy
        hit_x,hit_y=self.move_and_collide(tiles)
        self.emit_trail(now)
        self.dash_timer-=1
        if hit_x or hit_y or self.dash_timer<=0:
            self.dashing=False
            self.vx=0
            self.vy=0 if hit_y or self.vy>=0 else self.vy*0.4

    def update_movement(self,tiles,dx,dy,jump_pressed,dash_pressed,grab_held,now,dt):
        if self.grabbing and not grab_held:
            self.release_grab()
            self.vy=0
        self.refresh_resources()
        if dash_pressed: self.start_dash(dx,dy,now)
        if self.dashing:
            self.update_dash(tiles,now)
            return
        if grab_held: self.try_grab(tiles,dx)
        if self.grabbing:
            self.update_grab(tiles,dy,dt,jump_pressed)
            return
        self.vx=dx*MOVE_SPEED
        if dx: self.facing=dx
        if jump_pressed and self.on_ground and not dash_pressed:
            self.vy=JUMP_SPEED; self.on_ground=False
        self.vy=min(self.vy+GRAVITY,12)
        if self.exhausted and self.wall_contact(tiles) and self.vy>0:
            self.vy=min(self.vy,WALL_SLIDE_SPEED)
        self.move_and_collide(tiles)
        self.refresh_resources()
        # Holding M before reaching the wall catches it on contact, too.
        if grab_held: self.try_grab(tiles,dx)


class Bullet:
    def __init__(self,x,y,vx,vy):
        self.rect=pygame.Rect(int(x),int(y),10,10)
        self.x=float(x)
        self.y=float(y)
        self.vx=float(vx)
        self.vy=float(vy)
        self.alive=True
    def update(self,tiles):
        self.x+=self.vx
        self.y+=self.vy
        self.rect.x=int(self.x)
        self.rect.y=int(self.y)
        for t in tiles:
            if self.rect.colliderect(t):
                self.alive=False
                return
        if self.rect.right<0 or self.rect.left>W*TILE_SIZE or self.rect.bottom<0 or self.rect.top>SCREEN_H+300:
            self.alive=False


class Enemy:
    def __init__(self,x,y,etype="moving"):
        self.etype=etype
        self.rect=pygame.Rect(x+8,y+16,TILE_SIZE-16,TILE_SIZE-16)
        self.vx=0
        self.vy=0
        self.alive=True
        self.wait_until=0
        self.last_shot=0
        if etype=="moving":
            self.vx=-ENEMY_SPEED
        elif etype=="fast":
            self.vx=-FAST_ENEMY_SPEED
        elif etype in ("jump","shooter"):
            self.vx=0

    def update(self,tiles,now,player,bullets):
        if self.etype=="jump":
            self.vy=min(self.vy+GRAVITY,10)
            self.rect.y+=int(self.vy)
            on_ground=False
            for r in tiles:
                if self.rect.colliderect(r):
                    if self.vy>0:
                        self.rect.bottom=r.top
                        self.vy=0
                        on_ground=True
                    elif self.vy<0:
                        self.rect.top=r.bottom
                        self.vy=0
            if on_ground and now>=self.wait_until:
                self.vy=-11
                self.wait_until=now+1000
            return

        if self.etype=="shooter":
            if now-self.last_shot>=SHOOT_INTERVAL_MS:
                self.last_shot=now
                sx=self.rect.centerx
                sy0=self.rect.centery
                tx=player.rect.centerx
                ty=player.rect.centery
                dx=tx-sx
                dy=ty-sy0
                dist=max(1.0,math.hypot(dx,dy))
                bullets.append(Bullet(sx-5,sy0-5,BULLET_SPEED*dx/dist,BULLET_SPEED*dy/dist))
            return

        self.vy=min(self.vy+GRAVITY,10)
        self.rect.y+=int(self.vy)
        on_ground=False
        for r in tiles:
            if self.rect.colliderect(r):
                if self.vy>0:
                    self.rect.bottom=r.top
                    self.vy=0
                    on_ground=True
                elif self.vy<0:
                    self.rect.top=r.bottom
                    self.vy=0
        self.rect.x+=int(self.vx)
        hit=False
        for r in tiles:
            if self.rect.colliderect(r):
                hit=True
                if self.vx>0:
                    self.rect.right=r.left
                else:
                    self.rect.left=r.right
        if hit:
            self.vx*=-1
        if on_ground:
            probe=self.rect.move(int(np.sign(self.vx))*TILE_SIZE//2,2)
            supported=False
            for r in tiles:
                if probe.colliderect(r):
                    supported=True
                    break
            if not supported:
                self.vx*=-1


class Coin:
    def __init__(self,x,y):
        self.rect=pygame.Rect(x+4,y+4,TILE_SIZE-8,TILE_SIZE-8)
        self.collected=False


def save_runtime_level(level,meta_obj):
    np.save(PHASE10_DIR/"runtime_level.npy",level)
    save_level_txt(level,PHASE10_DIR/"runtime_level.txt")
    with open(PHASE10_DIR/"runtime_level_meta.json","w",encoding="utf-8") as f:
        json.dump(meta_obj,f,indent=2)


def ensure_playable_loaded_level():
    npy=PHASE10_DIR/"gen_level_greedy.npy"
    meta_p=PHASE10_DIR/"gen_level_greedy_meta.json"
    if not npy.exists():
        npy=PHASE10_DIR/"gen_level_1.npy"
        meta_p=PHASE10_DIR/"gen_level_1_meta.json"
    if npy.exists() and meta_p.exists():
        lvl=np.load(npy)
        with open(meta_p,"r",encoding="utf-8") as f:
            meta_obj=json.load(f)
        spawn=tuple(meta_obj.get("spawn_rc",[H-3,2]))
        if meta_obj.get("generator_version")==GENERATOR_VERSION and is_playable(lvl,spawn):
            return lvl,meta_obj
    lvl,meta_obj=generate_level()
    save_runtime_level(lvl,meta_obj)
    return lvl,meta_obj


def find_spawn(level,meta_obj):
    if PLAYER_ID is not None:
        pos=np.argwhere(level==PLAYER_ID)
        if len(pos)>0:
            r,c=pos[0]
            return c*TILE_SIZE,sy(r*TILE_SIZE)
    if "spawn_rc" in meta_obj:
        r,c=meta_obj["spawn_rc"]
        return c*TILE_SIZE,sy(r*TILE_SIZE)
    for c in range(min(5,level.shape[1])):
        for r in range(level.shape[0]-2,-1,-1):
            if int(level[r,c])==EMPTY_ID and solid_id(int(level[r+1,c])):
                return c*TILE_SIZE,sy(r*TILE_SIZE)
    return 0,sy(0)


def get_ground_row(level,c):
    xs=np.where(level[:,c]==GROUND_ID)[0]
    if len(xs)==0:
        return None
    return int(xs[0])


def get_platform_span(level,c,r=None):
    if r is None:
        g=get_ground_row(level,c)
        if g is None: return 1
        r=g-1
    if r+1>=level.shape[0] or not solid_id(int(level[r+1,c])): return 1
    def usable(x):
        return 0<=x<level.shape[1] and not solid_id(int(level[r,x])) and solid_id(int(level[r+1,x]))
    l=c; right=c
    while usable(l-1): l-=1
    while usable(right+1): right+=1
    return right-l+1


def choose_enemy_type(level,c,r=None):
    span=get_platform_span(level,c,r)
    if span<=2: return "moving"
    if span<=6: return np.random.choice(["moving","jump","shooter"],p=[0.45,0.30,0.25])
    return np.random.choice(["moving","fast","jump","shooter"],p=[0.35,0.25,0.20,0.20])


def rect_hits_any(rect,rects):
    return any(rect.colliderect(r) for r in rects)


def build_world(level,meta_obj):
    solid_tiles=[]
    enemies=[]
    coins=[]
    bullets=[]
    for r in range(level.shape[0]):
        for c in range(level.shape[1]):
            t=int(level[r,c])
            x=c*TILE_SIZE
            y=sy(r*TILE_SIZE)
            if solid_id(t):
                solid_tiles.append(pygame.Rect(x,y,TILE_SIZE,TILE_SIZE))
            elif COIN_ID is not None and t==COIN_ID:
                coins.append(Coin(x,y))
    jump_rects=[]
    shooter_rects=[]
    enemy_cells=np.argwhere(level==ENEMY_ID) if ENEMY_ID is not None else []
    for r,c in enemy_cells:
        x=int(c)*TILE_SIZE
        y=sy(int(r)*TILE_SIZE)
        etype=choose_enemy_type(level,int(c),int(r))
        span=get_platform_span(level,int(c),int(r))
        if etype=="fast" and span<8:
            etype="moving"
        e=Enemy(x,y,etype)
        if etype=="jump":
            if rect_hits_any(e.rect,jump_rects):
                continue
            jump_rects.append(e.rect.copy())
        if etype=="shooter":
            if rect_hits_any(e.rect,shooter_rects):
                continue
            shooter_rects.append(e.rect.copy())
        enemies.append(e)
    px,py=find_spawn(level,meta_obj)
    player=Player(px,py+4)
    player.on_ground=any(player.rect.move(0,1).colliderect(t) for t in solid_tiles)
    goal_x=int(meta_obj.get("goal_x_tile",level.shape[1]-3))*TILE_SIZE
    ground_row=int(meta_obj.get("goal_ground_row",level.shape[0]-2))
    goal_rect=pygame.Rect(goal_x,0,TILE_SIZE,sy(ground_row*TILE_SIZE))
    return player,solid_tiles,enemies,coins,bullets,goal_rect


def draw_level(screen,level,camx):
    first=max(0,int(camx)//TILE_SIZE)
    last=min(level.shape[1],(int(camx)+SCREEN_W)//TILE_SIZE+1)
    for r in range(level.shape[0]):
        for c in range(first,last):
            ch=ID2TILE[int(level[r,c])]
            if ch=="X":
                name="grass" if r==0 or int(level[r-1,c])!=GROUND_ID else "dirt"
            elif ch=="B":
                name="brick"
            elif ch=="?":
                name="question"
            elif ch=="|":
                name="green_block"
            else:
                continue
            screen.blit(TEXTURES[name],(c*TILE_SIZE-camx,sy(r*TILE_SIZE)))


def draw_goal(screen,goal_rect,camx):
    pole_x=goal_rect.x-camx+goal_rect.w//2
    pygame.draw.rect(screen,(240,240,240),(pole_x,goal_rect.y,6,goal_rect.h))
    pygame.draw.polygon(screen,(50,200,50),[(pole_x+6,goal_rect.y+12),(pole_x+42,goal_rect.y+24),(pole_x+6,goal_rect.y+36)])


def draw_entities(screen,player,enemies,coins,bullets,camx,font):
    now=pygame.time.get_ticks()
    # Facing is updated by movement, not by rendering. Original art faces left.
    # Draw older silhouettes first; fade independently of the camera.
    player.trail=[t for t in player.trail if now-t[2]<TRAIL_LIFETIME_MS]
    for rect,flip,born in player.trail:
        shadow=TRAIL_SPRITES[flip].copy()
        shadow.set_alpha(max(0,int(155*(1-(now-born)/TRAIL_LIFETIME_MS))))
        screen.blit(shadow,(rect.centerx-shadow.get_width()//2-camx,rect.bottom-shadow.get_height()))
    if player.dashing or player.grabbing:
        name,frame="player_jump",0
    elif not player.on_ground:
        name,frame="player_jump",0
    elif abs(player.vx)>0.1:
        name,frame="player_walk",now//120
    else:
        name,frame="player_idle",0
    if player.alive:
        draw_sprite(screen,name,player.rect,camx,frame,player.facing>0)
    for e in enemies:
        if not e.alive:
            continue
        if e.etype=="fast":
            name,frame,flip="enemy_fast",now//70,e.vx<0
        elif e.etype=="jump":
            name,flip="enemy_jump",False
            frame=0 if e.vy<-3 else (3 if e.vy>3 else (2 if abs(e.vy)<0.5 else 1))
        elif e.etype=="shooter":
            name,flip="enemy_shooter",player.rect.centerx<e.rect.centerx
            age=now-e.last_shot
            frame=min(3,age//65) if e.last_shot and age<260 else 0
        else:
            name,frame,flip="enemy_moving",now//130,e.vx<0
        draw_sprite(screen,name,e.rect,camx,frame,flip)
    for b in bullets:
        if b.alive:
            draw_sprite(screen,"bullet",b.rect,camx,now//90)
    for c in coins:
        if not c.collected:
            draw_sprite(screen,"coin",c.rect,camx,now//120)
    txt=font.render(f"coins: {player.coins}",True,(255,255,255))
    screen.blit(txt,(20,20))
    # Top-right stamina indicator; never part of world coordinates.
    bw,bh=210,18; bx=SCREEN_W-bw-22; by=46
    title=font.render(f"stamina {player.stamina:.1f}s",True,(255,255,255))
    screen.blit(title,(SCREEN_W-22-title.get_width(),12))
    pygame.draw.rect(screen,(29,46,64),(bx,by,bw,bh),border_radius=5)
    fill=int((bw-4)*max(0,min(1,player.stamina/STAMINA_SECONDS)))
    if fill: pygame.draw.rect(screen,(74,216,141) if player.stamina>2 else (248,105,85),(bx+2,by+2,fill,bh-4),border_radius=3)
    pygame.draw.rect(screen,(230,245,255),(bx,by,bw,bh),2,border_radius=5)
    dash=font.render("dash ready" if player.dash_available and not player.dashing else "dash used",True,(255,255,255))
    screen.blit(dash,(SCREEN_W-22-dash.get_width(),70))


def draw_overlay(screen,title,b1,b2,big_font,mid_font):
    overlay=pygame.Surface((SCREEN_W,SCREEN_H),pygame.SRCALPHA)
    overlay.fill((0,0,0,140))
    screen.blit(overlay,(0,0))
    surf=big_font.render(title,True,(255,255,255))
    screen.blit(surf,(SCREEN_W//2-surf.get_width()//2,180))
    b1.draw(screen,mid_font)
    b2.draw(screen,mid_font)


def draw_restart_text(screen,font):
    surf=font.render("hit by enemy - restarting...",True,(255,255,255))
    screen.blit(surf,(SCREEN_W//2-surf.get_width()//2,60))


def new_level():
    lvl,meta_obj=generate_level(mode="sample",temp=0.85)
    save_runtime_level(lvl,meta_obj)
    return lvl,meta_obj


def reset_world(level,meta_obj):
    player,tiles,enemies,coins,bullets,goal_rect=build_world(level,meta_obj)
    return player,tiles,enemies,coins,bullets,goal_rect,0


def direction_input(keys):
    return int(keys[pygame.K_d])-int(keys[pygame.K_a]), int(keys[pygame.K_s])-int(keys[pygame.K_w])


def run():
    pygame.init()
    screen=pygame.display.set_mode((SCREEN_W,SCREEN_H))
    load_textures()
    pygame.display.set_caption("offline rl mario level")
    clock=pygame.time.Clock()
    font=pygame.font.SysFont("arial",28)
    big_font=pygame.font.SysFont("arial",54,True)
    mid_font=pygame.font.SysFont("arial",34,True)

    level,level_meta=ensure_playable_loaded_level()
    player,tiles,enemies,coins,bullets,goal_rect,camx=reset_world(level,level_meta)

    next_btn=Button(SCREEN_W//2-120,300,240,60,"next level")
    quit_btn=Button(SCREEN_W//2-120,390,240,60,"quit")

    restarting=False
    restart_at=0
    running=True
    held_actions=set()
    action_keys={pygame.K_SPACE,pygame.K_l}

    while running:
        dt=clock.tick(FPS)/1000.0
        now=pygame.time.get_ticks()
        pressed=set()

        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                running=False
            elif event.type==pygame.MOUSEBUTTONDOWN and event.button==1 and player.win:
                if next_btn.rect.collidepoint(event.pos):
                    level,level_meta=new_level()
                    player,tiles,enemies,coins,bullets,goal_rect,camx=reset_world(level,level_meta)
                    restarting=False
                elif quit_btn.rect.collidepoint(event.pos):
                    running=False
            elif event.type==pygame.KEYDOWN and event.key in action_keys:
                if event.key not in held_actions:
                    held_actions.add(event.key); pressed.add(event.key)
            elif event.type==pygame.KEYUP:
                held_actions.discard(event.key)
            elif event.type==pygame.WINDOWFOCUSLOST:
                held_actions.clear()

        if restarting and now>=restart_at:
            player,tiles,enemies,coins,bullets,goal_rect,camx=reset_world(level,level_meta)
            restarting=False

        keys=pygame.key.get_pressed()

        if player.alive and not player.win and not restarting:
            dx,dy=direction_input(keys)
            player.update_movement(tiles,dx,dy,pygame.K_SPACE in pressed,pygame.K_l in pressed,
                                   bool(keys[pygame.K_m]),now,dt)
            # Prevent leaving the horizontal level boundaries.
            player.rect.left=max(0,player.rect.left)
            player.rect.right=min(level.shape[1]*TILE_SIZE,player.rect.right)

            for c in coins:
                if not c.collected and player.rect.colliderect(c.rect):
                    c.collected=True
                    player.coins+=1

            for e in enemies:
                if not e.alive:
                    continue
                e.update(tiles,now,player,bullets)
                if player.rect.colliderect(e.rect):
                    killable=(e.etype=="moving" or e.etype=="shooter")
                    if killable and player.vy>0 and player.rect.bottom-e.rect.top<18:
                        e.alive=False
                        player.vy=JUMP_SPEED*0.6
                    else:
                        player.alive=False
                        restarting=True
                        restart_at=now+RESTART_DELAY_MS

            for b in bullets:
                if b.alive:
                    b.update(tiles)
                    if b.alive and player.rect.colliderect(b.rect):
                        player.alive=False
                        restarting=True
                        restart_at=now+RESTART_DELAY_MS
                        b.alive=False

            bullets=[b for b in bullets if b.alive]

            if player.rect.top>SCREEN_H+200 and not restarting:
                player.alive=False
                restarting=True
                restart_at=now+RESTART_DELAY_MS

            if player.rect.colliderect(goal_rect):
                player.win=True

        world_w=level.shape[1]*TILE_SIZE
        camx=max(0,min(player.rect.centerx-SCREEN_W//2,max(0,world_w-SCREEN_W)))

        draw_background(screen,camx)
        draw_level(screen,level,camx)
        draw_goal(screen,goal_rect,camx)
        draw_entities(screen,player,enemies,coins,bullets,camx,font)

        if restarting:
            draw_restart_text(screen,font)
        if player.win:
            draw_overlay(screen,"level complete",next_btn,quit_btn,big_font,mid_font)

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__=="__main__":
    run()
