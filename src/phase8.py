import json
import torch
import torch.nn.functional as F
from src.config import ROOT
from src.rl_models import (DEVICE,BATCH_SIZE,EMBED_DIM,HID_DIM,GAMMA,EXPECTILE,TEMP,LR,RLDS,Enc,QNet,VNet,PolicyNet,expectile_loss,norm_rewards,make_models,make_loaders)
PHASE2_DIR=ROOT/'outputs'/'phase2'; PHASE4_DIR=ROOT/'outputs'/'phase4'; PHASE6_DIR=ROOT/'outputs'/'phase6'
OUT_DIR=ROOT/'outputs'/'phase8'; OUT_DIR.mkdir(parents=True,exist_ok=True)

def run():
    with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f: meta=json.load(f)
    train_dl,val_dl,reward_mean,reward_std=make_loaders(PHASE4_DIR,PHASE6_DIR)
    H=meta['height']; NUM_TILE_TYPES=meta['num_tile_types']; WINDOW_SIZE=train_dl.dataset.s.shape[2]
    q1,q2,v,pi=make_models(NUM_TILE_TYPES,H,WINDOW_SIZE)
    models=dict(q1=q1,q2=q2,v=v,pi=pi)
    opts={k+'_opt':torch.optim.Adam(m.parameters(),lr=LR) for k,m in models.items()}
    s,a,r,ns,d=[x.to(DEVICE) for x in next(iter(train_dl))]
    with torch.no_grad():
        tgt=(r+GAMMA*(1.0-d)*v(ns).clamp(-10.0,10.0)).clamp(-10.0,10.0)
        q1_pred=q1(s,a); q2_pred=q2(s,a); vq=v(s); qmin=torch.min(q1_pred,q2_pred); adv=qmin-vq; lp=pi.log_prob(s,a); elogits=pi(s)
        q1_loss=F.mse_loss(q1_pred,tgt); q2_loss=F.mse_loss(q2_pred,tgt); v_loss=expectile_loss(qmin-vq); pi_loss=-(torch.exp(adv/TEMP).clamp(max=20.0)*lp).mean()
    arch_meta={'phase':'phase8_offline_rl_architecture','device':DEVICE,'num_tile_types':NUM_TILE_TYPES,'height':H,'window_size':WINDOW_SIZE,'embed_dim':EMBED_DIM,'hidden_dim':HID_DIM,'batch_size':BATCH_SIZE,'gamma':GAMMA,'expectile':EXPECTILE,'temperature':TEMP,'learning_rate':LR,'reward_mean':reward_mean,'reward_std':reward_std,'models':['q1','q2','v','policy'],'algorithm_style':'iql_like_stabilized'}
    with open(OUT_DIR/'arch_meta.json','w',encoding='utf-8') as f: json.dump(arch_meta,f,indent=2)
    torch.save({**{k:m.state_dict() for k,m in models.items()},**{k:o.state_dict() for k,o in opts.items()},'meta':arch_meta},OUT_DIR/'phase8_init.pt')
    print('device:',DEVICE,'policy logits shape:',elogits.shape)
    print('sample losses:',*[float(x.item()) for x in (q1_loss,q2_loss,v_loss,pi_loss)]); print('saved:',OUT_DIR)

if __name__=='__main__': run()
