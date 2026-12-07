import json
import sys
import math
import numpy as np
import pygame
from src.config import ROOT
from src.phase10 import generate_level, save_level_txt, is_playable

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

TILE_SIZE=32
FPS=60
GRAVITY=0.5
MOVE_SPEED=4
JUMP_SPEED=-10
SUPER_JUMP_SPEED=-20
ENEMY_SPEED=1.2
FAST_ENEMY_SPEED=6.0
BULLET_SPEED=5.5
SHOOT_INTERVAL_MS=1500
SCREEN_W=1280
SCREEN_H=720
RESTART_DELAY_MS=700
YOFF=SCREEN_H-(H*TILE_SIZE)

COLORS={
    "-":(135,206,235),
    "X":(139,69,19),
    "B":(178,34,34),
    "?":(255,215,0),
    "|":(0,128,0),
    "o":(255,255,0),
    "E":(20,20,20),
    "S":(220,20,60)
}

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
        self.vx=0
        self.vy=0
        self.on_ground=False
        self.coins=0
        self.alive=True
        self.win=False
    def move_and_collide(self,tiles):
        self.rect.x+=int(self.vx)
        for r in tiles:
            if self.rect.colliderect(r):
                if self.vx>0:
                    self.rect.right=r.left
                elif self.vx<0:
                    self.rect.left=r.right
        self.rect.y+=int(self.vy)
        self.on_ground=False
        for r in tiles:
            if self.rect.colliderect(r):
                if self.vy>0:
                    self.rect.bottom=r.top
                    self.vy=0
                    self.on_ground=True
                elif self.vy<0:
                    self.rect.top=r.bottom
                    self.vy=0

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
        self.rect=pygame.Rect(x+8,y+8,TILE_SIZE-16,TILE_SIZE-16)
        self.vx=0
        self.vy=0
        self.alive=True
        self.wait_until=0
        self.last_shot=0
        if etype=="moving":
            self.vx=-ENEMY_SPEED
        elif etype=="fast":
            self.vx=-FAST_ENEMY_SPEED
        elif etype=="jump":
            self.vx=0
        elif etype=="shooter":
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
                vx=BULLET_SPEED*dx/dist
                vy=BULLET_SPEED*dy/dist
                bullets.append(Bullet(sx-5,sy0-5,vx,vy))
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
        if is_playable(lvl,spawn):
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
    while r+1<level.shape[1]:
        gr=get_ground_row(level,r+1)
        if gr is None or gr!=g:
            break
        if g-1>=0 and level[g-1,r+1]!=EMPTY_ID:
            break
        r+=1
    return r-l+1

def choose_enemy_type(level,c):
    span=get_platform_span(level,c)
    if span<=4:
        return "moving"
    if span<=6:
        return np.random.choice(["moving","jump","shooter"],p=[0.45,0.30,0.25])
    return np.random.choice(["moving","fast","jump","shooter"],p=[0.35,0.25,0.20,0.20])

def rect_hits_any(rect,rects):
    for r in rects:
        if rect.colliderect(r):
            return True
    return False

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
        etype=choose_enemy_type(level,int(c))
        span=get_platform_span(level,int(c))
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
    player=Player(px,py)
    goal_x=int(meta_obj.get("goal_x_tile",level.shape[1]-3))*TILE_SIZE
    ground_row=int(meta_obj.get("goal_ground_row",level.shape[0]-2))
    goal_rect=pygame.Rect(goal_x,0,TILE_SIZE,sy(ground_row*TILE_SIZE))
    return player,solid_tiles,enemies,coins,bullets,goal_rect

def draw_level(screen,level,camx):
    for r in range(level.shape[0]):
        for c in range(level.shape[1]):
            ch=ID2TILE[int(level[r,c])]
            if ch=="S":
                continue
            col=COLORS[ch] if ch in COLORS else (255,255,255)
            x=c*TILE_SIZE-camx
            y=sy(r*TILE_SIZE)
            if x+TILE_SIZE<0 or x>SCREEN_W:
                continue
            pygame.draw.rect(screen,col,(x,y,TILE_SIZE,TILE_SIZE))
            if ch=="o":
                pygame.draw.ellipse(screen,(255,240,0),(x+4,y+4,TILE_SIZE-8,TILE_SIZE-8))

def draw_goal(screen,goal_rect,camx):
    pole_x=goal_rect.x-camx+goal_rect.w//2
    pygame.draw.rect(screen,(240,240,240),(pole_x,goal_rect.y,6,goal_rect.h))
    pygame.draw.polygon(screen,(50,200,50),[(pole_x+6,goal_rect.y+12),(pole_x+42,goal_rect.y+24),(pole_x+6,goal_rect.y+36)])

def draw_entities(screen,player,enemies,coins,bullets,camx,font):
    pygame.draw.rect(screen,(220,20,60),(player.rect.x-camx,player.rect.y,player.rect.w,player.rect.h))
    for e in enemies:
        if not e.alive:
            continue
        if e.etype=="fast":
            col=(0,180,0)
        elif e.etype=="jump":
            col=(110,0,180)
        elif e.etype=="shooter":
            col=(30,30,140)
        else:
            col=(20,20,20)
        pygame.draw.rect(screen,col,(e.rect.x-camx,e.rect.y,e.rect.w,e.rect.h))
    for b in bullets:
        if b.alive:
            pygame.draw.rect(screen,(255,80,80),(b.rect.x-camx,b.rect.y,b.rect.w,b.rect.h))
    for c in coins:
        if not c.collected:
            pygame.draw.ellipse(screen,(255,255,0),(c.rect.x-camx,c.rect.y,c.rect.w,c.rect.h))
    txt=font.render(f"coins: {player.coins}",True,(255,255,255))
    screen.blit(txt,(20,20))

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

def run():
    pygame.init()
    screen=pygame.display.set_mode((SCREEN_W,SCREEN_H))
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

    while running:
        clock.tick(FPS)
        now=pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                running=False
            if event.type==pygame.MOUSEBUTTONDOWN and event.button==1 and player.win:
                if next_btn.rect.collidepoint(event.pos):
                    level,level_meta=new_level()
                    player,tiles,enemies,coins,bullets,goal_rect,camx=reset_world(level,level_meta)
                    restarting=False
                elif quit_btn.rect.collidepoint(event.pos):
                    running=False

        if restarting and now>=restart_at:
            player,tiles,enemies,coins,bullets,goal_rect,camx=reset_world(level,level_meta)
            restarting=False

        keys=pygame.key.get_pressed()

        if player.alive and not player.win and not restarting:
            player.vx=0
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                player.vx=-MOVE_SPEED
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                player.vx=MOVE_SPEED

            jump_pressed=keys[pygame.K_SPACE] or keys[pygame.K_UP]
            super_jump_pressed=jump_pressed and (keys[pygame.K_w] or keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])

            if player.on_ground:
                if super_jump_pressed:
                    player.vy=SUPER_JUMP_SPEED
                elif jump_pressed:
                    player.vy=JUMP_SPEED

            player.vy=min(player.vy+GRAVITY,12)
            player.move_and_collide(tiles)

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

        screen.fill((135,206,235))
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
