import os
import json
import numpy as np
from src.config import DATA_DIR,ROOT
from src.phase1 import read_lvl_file,encode_lvl,CANVAS_HEIGHT,CANVAS_WIDTH,TILES,NUM_TILE_TYPES,get_txt_files

OUT_DIR=ROOT/'outputs'/'phase2'
OUT_DIR.mkdir(parents=True,exist_ok=True)

def split_ids(n,tr=0.8,va=0.1,seed=42):
    ids=np.arange(n); rng=np.random.default_rng(seed); rng.shuffle(ids)
    a=int(n*tr); b=int(n*(tr+va))
    return ids[:a],ids[a:b],ids[b:]

def build_dataset(data_dir=DATA_DIR,out_dir=OUT_DIR,seed=42):
    files=get_txt_files(data_dir)
    if not files:
        raise ValueError(f'no txt files found in {data_dir}')
    levels=[]; names=[]; raw_shapes=[]
    for p in files:
        lines=read_lvl_file(p)
        raw_shapes.append([len(lines),max((len(r) for r in lines),default=0)])
        levels.append(encode_lvl(lines).numpy()); names.append(os.path.basename(p))
    arr=np.stack(levels)
    tr,va,te=split_ids(len(arr),seed=seed)
    train,val,test=arr[tr],arr[va],arr[te]
    for name,a in [('train',train),('val',val),('test',test)]:
        np.save(out_dir/f'{name}.npy',a)
    meta={'data_dir':str(data_dir),'num_levels':len(arr),'height':CANVAS_HEIGHT,'width':CANVAS_WIDTH,'tiles':TILES,'num_tile_types':NUM_TILE_TYPES,'train_count':len(train),'val_count':len(val),'test_count':len(test),'files':names,'raw_shapes':raw_shapes}
    with open(out_dir/'meta.json','w',encoding='utf-8') as f:
        json.dump(meta,f,indent=2)
    print('total levels:',len(arr)); print('height:',CANVAS_HEIGHT,'width:',CANVAS_WIDTH); print('num tile types:',NUM_TILE_TYPES)
    print('train:',len(train),'val:',len(val),'test:',len(test)); print('saved in:',out_dir)
    return {'train':train,'val':val,'test':test,'meta':meta}

def run():
    res=build_dataset()
    for name in ('train','val','test'):
        print(name,'shape:',res[name].shape)

if __name__=='__main__':
    run()
