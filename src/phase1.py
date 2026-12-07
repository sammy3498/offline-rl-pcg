import os
import json
import numpy as np
import torch
from src.config import DATA_DIR,OUT_DIR

def get_txt_files(data_dir):
    fs=[]
    for root,dirs,files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith('.txt'):
                fs.append(os.path.join(root,f))
    fs.sort()
    return fs

def read_lvl_file(path):
    with open(path,'r',encoding='utf-8') as f:
        return [i.rstrip('\n') for i in f if i.rstrip('\n')!='']

files=get_txt_files(DATA_DIR)
if not files:
    raise ValueError(f'no txt files found in {DATA_DIR}')
raw=[read_lvl_file(p) for p in files]
CANVAS_HEIGHT=max(len(x) for x in raw)
CANVAS_WIDTH=max(len(r) for x in raw for r in x)
chars=sorted({ch for lvl in raw for row in lvl for ch in row})
if '-' not in chars:
    chars=['-']+chars
TILES={ch:i for i,ch in enumerate(chars)}
ID2TILE={v:k for k,v in TILES.items()}
NUM_TILE_TYPES=len(TILES)

def clean_lvl(lines,h=CANVAS_HEIGHT,w=CANVAS_WIDTH,pad='-'):
    lines=[str(i).rstrip('\n') for i in lines if str(i).strip()!='']
    out=[]
    for i in range(h):
        if i<len(lines):
            row=lines[i][:w]
            if len(row)<w:
                row=row+pad*(w-len(row))
        else:
            row=pad*w
        out.append(row)
    return out

def lvl2grid(lines):
    lines=clean_lvl(lines)
    g=np.zeros((CANVAS_HEIGHT,CANVAS_WIDTH),dtype=np.int64)
    for i in range(CANVAS_HEIGHT):
        for j in range(CANVAS_WIDTH):
            g[i,j]=TILES.get(lines[i][j],TILES['-'])
    return g

def grid2lvl(g):
    g=np.array(g)
    return [''.join(ID2TILE[int(x)] for x in row) for row in g]

def encode_lvl(lines):
    return torch.tensor(lvl2grid(lines),dtype=torch.long)

def decode_lvl(x):
    if isinstance(x,torch.Tensor):
        x=x.detach().cpu().numpy()
    return grid2lvl(x)

def onehot(x,n=NUM_TILE_TYPES):
    if isinstance(x,np.ndarray):
        x=torch.tensor(x,dtype=torch.long)
    return torch.nn.functional.one_hot(x,num_classes=n).permute(2,0,1).float()

def write_lvl_file(lines,path):
    with open(path,'w',encoding='utf-8') as f:
        f.write('\n'.join(clean_lvl(lines)))

def show_lvl(lines):
    print('\n'.join(clean_lvl(lines)))

def run():
    meta={'data_dir':str(DATA_DIR),'num_files':len(files),'height':CANVAS_HEIGHT,'width':CANVAS_WIDTH,'tiles':TILES,'num_tile_types':NUM_TILE_TYPES,'sample_file':os.path.basename(files[0])}
    with open(OUT_DIR/'tile_vocab.json','w',encoding='utf-8') as f:
        json.dump(meta,f,indent=2)
    sample=read_lvl_file(files[0]); x=encode_lvl(sample); y=decode_lvl(x); oh=onehot(x)
    print('sample file:',files[0]); print('height:',CANVAS_HEIGHT,'width:',CANVAS_WIDTH)
    print('tiles:',TILES); print('shape:',x.shape); print('onehot shape:',oh.shape)
    show_lvl(y)
    write_lvl_file(y,OUT_DIR/'sample_level.txt')
    print('saved:',OUT_DIR)

if __name__=='__main__':
    run()
