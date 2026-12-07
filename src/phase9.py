import os
import math
import time
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from src.config import ROOT
from src.rl_models import (DEVICE,BATCH_SIZE,GAMMA,EXPECTILE,TEMP,LR,RLDS,Enc,QNet,VNet,PolicyNet,expectile_loss,make_models,make_loaders)
PHASE2_DIR=ROOT/'outputs'/'phase2'; PHASE4_DIR=ROOT/'outputs'/'phase4'; PHASE6_DIR=ROOT/'outputs'/'phase6'; PHASE8_DIR=ROOT/'outputs'/'phase8'
OUT_DIR=ROOT/'outputs'/'phase9'; OUT_DIR.mkdir(parents=True,exist_ok=True)
EPOCHS=int(os.environ.get('RL_EPOCHS','40'))
PATIENCE=int(os.environ.get('RL_PATIENCE','5'))
GRAD_CLIP=1.0
NAMES=('q1','q2','v','pi')
LOG_KEYS=('epoch','train_q1','train_q2','train_v','train_pi','val_q1','val_q2','val_v','val_pi')

def clip_step(opt,model):
    torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP); opt.step()

def epoch(dl,models,opts=None):
    q1,q2,v,pi=models; training=opts is not None
    for model in models: model.train(training)
    totals=np.zeros(4); n=0
    with torch.set_grad_enabled(training):
        for batch_no,(s,a,r,ns,d) in enumerate(dl,1):
            s,a,r,ns,d=[x.to(DEVICE) for x in (s,a,r,ns,d)]
            with torch.no_grad(): tgt=(r+GAMMA*(1.0-d)*v(ns).clamp(-10.0,10.0)).clamp(-10.0,10.0)
            q1_loss=F.mse_loss(q1(s,a),tgt); q2_loss=F.mse_loss(q2(s,a),tgt)
            if training:
                for loss,opt,model in zip((q1_loss,q2_loss),opts[:2],models[:2]): opt.zero_grad(); loss.backward(); clip_step(opt,model)
            with torch.no_grad(): qmin=torch.min(q1(s,a),q2(s,a)).clamp(-10.0,10.0)
            v_loss=expectile_loss(qmin-v(s),EXPECTILE)
            if training: opts[2].zero_grad(); v_loss.backward(); clip_step(opts[2],v)
            with torch.no_grad(): weight=torch.exp((qmin-v(s))/TEMP).clamp(max=20.0)
            pi_loss=-(weight*pi.log_prob(s,a)).mean()
            if training: opts[3].zero_grad(); pi_loss.backward(); clip_step(opts[3],pi)
            bs=s.size(0); totals+=np.array([x.item() for x in (q1_loss,q2_loss,v_loss,pi_loss)])*bs; n+=bs
            if training and batch_no % 2000 == 0:
                print(f'  Training batch {batch_no:,}/{len(dl):,}',flush=True)
    if not n: raise ValueError('Empty dataset split')
    return tuple(float(x) for x in totals/n)

def train_epoch(): return epoch(train_dl,models,opts)
def eval_epoch(): return epoch(val_dl,models)

def atomic_write(path,writer):
    """Keep the previous complete file if writing is interrupted."""
    tmp=path.with_name(path.name+'.tmp')
    try:
        with open(tmp,'wb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()


def save_checkpoint(path,checkpoint):
    atomic_write(path,lambda f: torch.save(checkpoint,f))


def save_logs(hist):
    data=json.dumps(hist,indent=2,allow_nan=False).encode('utf-8')
    atomic_write(OUT_DIR/'train_log.json',lambda f: f.write(data))
    arr=np.array([[row[k] for k in LOG_KEYS] for row in hist],dtype=np.float32).reshape(-1,len(LOG_KEYS))
    atomic_write(OUT_DIR/'train_log.npy',lambda f: np.save(f,arr))


def select_checkpoint():
    override=os.environ.get('RL_RESUME_FROM','').strip()
    if override:
        path=Path(override).expanduser()
        if not path.is_absolute(): path=ROOT/path
        if not path.is_file(): raise FileNotFoundError(path)
        return path
    for path in (OUT_DIR/'last_iql_model.pt',OUT_DIR/'best_iql_model.pt',
                 ROOT/'backups'/'epoch_7'/'best_iql_model.pt'):
        if path.is_file(): return path
    return PHASE8_DIR/'phase8_init.pt'


def verify_metadata(checkpoint,expected):
    actual=checkpoint.get('meta',{})
    for key in ('height','window_size','num_tile_types','embed_dim','hidden_dim','tiles',
                'train_count','val_count','reward_mean','reward_std'):
        if key not in actual: continue  # legacy checkpoints have fewer fields
        value=expected[key]
        ok=math.isclose(float(actual[key]),float(value),rel_tol=1e-6,abs_tol=1e-9) if key in ('reward_mean','reward_std') else actual[key]==value
        if not ok: raise ValueError(f'Checkpoint mismatch: {key}: {actual[key]} != {value}. Do not change the dataset or architecture when resuming.')


def legacy_history(completed):
    path=OUT_DIR/'train_log.json'
    if not path.is_file(): return []
    with open(path,encoding='utf-8') as f: rows=json.load(f)
    return [row for row in rows if all(k in row for k in LOG_KEYS) and 1<=int(row['epoch'])<=completed]


def run():
    global train_dl,val_dl,models,opts
    if EPOCHS<1 or PATIENCE<0: raise ValueError('RL_EPOCHS must be positive; RL_PATIENCE must be nonnegative')
    with open(PHASE2_DIR/'meta.json',encoding='utf-8') as f: meta=json.load(f)
    with open(PHASE8_DIR/'arch_meta.json',encoding='utf-8') as f: arch=json.load(f)
    reward_mean=arch['reward_mean']; reward_std=arch['reward_std']
    train_dl,val_dl,_,_=make_loaders(PHASE4_DIR,PHASE6_DIR,reward_mean,reward_std,eps=1e-6)
    H=meta['height']; NUM_TILE_TYPES=meta['num_tile_types']; WINDOW_SIZE=train_dl.dataset.s.shape[2]
    models=make_models(NUM_TILE_TYPES,H,WINDOW_SIZE,arch['embed_dim'],arch['hidden_dim'])
    opts=tuple(torch.optim.Adam(m.parameters(),lr=LR) for m in models)
    base_meta={'device':DEVICE,'height':H,'window_size':WINDOW_SIZE,'num_tile_types':NUM_TILE_TYPES,
               'reward_mean':reward_mean,'reward_std':reward_std,'embed_dim':arch['embed_dim'],
               'hidden_dim':arch['hidden_dim'],'tiles':meta['tiles'],
               'train_count':len(train_dl.dataset),'val_count':len(val_dl.dataset)}
    path=select_checkpoint()
    # Load only tensor/primitive checkpoint data, not arbitrary pickled objects.
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    verify_metadata(ckpt,base_meta)
    for k,m in zip(NAMES,models): m.load_state_dict(ckpt[k])
    saved=ckpt.get('meta',{})
    fresh=path.resolve()==(PHASE8_DIR/'phase8_init.pt').resolve()
    completed=0 if fresh else int(saved.get('epoch',saved.get('epochs',-1)))
    if completed<0: raise ValueError('Checkpoint has no valid completed epoch')
    hist=[] if fresh else ckpt.get('history',None)
    if hist is None: hist=legacy_history(completed)
    hist=[row for row in hist if int(row['epoch'])<=completed]
    best_val=float('inf') if fresh else float(saved.get('best_val',float('inf')))
    best_ep=0 if fresh else int(saved.get('best_epoch',completed))
    stale=0 if fresh else int(saved.get('epochs_without_improvement',0))
    # A best-only legacy file contains the weights, but not Adam moments.
    has_optimizers=not fresh and all(k+'_opt' in ckpt for k in NAMES)
    if has_optimizers:
        for k,opt in zip(NAMES,opts): opt.load_state_dict(ckpt[k+'_opt'])
    if not fresh and 'torch_rng_state' in ckpt:
        torch.set_rng_state(ckpt['torch_rng_state'].cpu())
        cuda_states=ckpt.get('cuda_rng_states',[])
        if DEVICE=='cuda' and len(cuda_states)==torch.cuda.device_count():
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
    print('Device:',DEVICE,'| checkpoint:',path,flush=True)
    if fresh:
        print('Starting from Phase 8 initialization.',flush=True)
    else:
        print(f'Resuming after saved epoch {completed}; best epoch {best_ep}.',flush=True)
        if not has_optimizers: print('Legacy checkpoint: Adam optimizer states unavailable; initialized new Adam optimizers.',flush=True)
        missing=completed-len({int(row['epoch']) for row in hist})
        if missing>0: print(f'{missing} previous epoch(s) have no saved loss history; these will not be reconstructed.',flush=True)
    print(f'Target: epoch {EPOCHS} | early stopping patience: {PATIENCE or "disabled"}',flush=True)

    def snapshot(ep):
        return {**{k:m.state_dict() for k,m in zip(NAMES,models)},
                **{k+'_opt':o.state_dict() for k,o in zip(NAMES,opts)},
                'meta':{**base_meta,'epoch':ep,'epochs':ep,'target_epochs':EPOCHS,
                        'best_epoch':best_ep,'best_val':best_val,'epochs_without_improvement':stale},
                'history':list(hist),'torch_rng_state':torch.get_rng_state(),
                'cuda_rng_states':torch.cuda.get_rng_state_all() if DEVICE=='cuda' else []}

    # Migrate the legacy best-only checkpoint before doing any more training.
    # If the latest save was interrupted before its best-file write, repair it.
    if completed>0:
        baseline=snapshot(completed)
        if best_ep==completed:
            save_checkpoint(OUT_DIR/'best_iql_model.pt',baseline)
        elif not (OUT_DIR/'best_iql_model.pt').exists():
            raise FileNotFoundError('Best checkpoint missing; restore best_iql_model.pt before continuing.')
        save_checkpoint(OUT_DIR/'last_iql_model.pt',baseline)
        save_logs(hist)
        del baseline
    del ckpt
    if completed>=EPOCHS:
        print(f'Already at epoch {completed}; increase RL_EPOCHS to train further.',flush=True)
        return
    if PATIENCE and stale>=PATIENCE:
        print('Early stopping already reached. Set RL_PATIENCE=0 or increase patience to continue.',flush=True)
        return
    try:
        for ep in range(completed+1,EPOCHS+1):
            started=time.monotonic()
            print(f'\nStarting epoch {ep}/{EPOCHS}',flush=True)
            tr=train_epoch(); va=eval_epoch()
            if not all(math.isfinite(x) for x in (*tr,*va)):
                raise FloatingPointError('Non-finite loss; previous completed checkpoint preserved.')
            row={'epoch':ep,**dict(zip(LOG_KEYS[1:5],tr)),**dict(zip(LOG_KEYS[5:],va))}
            hist.append(row)
            score=sum(va)
            improved=score<best_val
            if improved:
                best_val=score; best_ep=ep; stale=0
            else: stale+=1
            state=snapshot(ep)
            # Latest checkpoint is the authoritative training history. Save it
            # before ancillary files, and repair those on restart if interrupted.
            save_checkpoint(OUT_DIR/'last_iql_model.pt',state)
            completed=ep
            if improved: save_checkpoint(OUT_DIR/'best_iql_model.pt',state)
            save_logs(hist)
            del state
            print('ep',ep,'| train',*[round(x,4) for x in tr],'| val',*[round(x,4) for x in va],flush=True)
            print(f'  Saved epoch {ep} | best epoch {best_ep} | elapsed {(time.monotonic()-started)/60:.1f} min | no improvement {stale}',flush=True)
            if PATIENCE and stale>=PATIENCE:
                print(f'Early stopping after epoch {ep}. Best epoch: {best_ep}.',flush=True)
                break
    except KeyboardInterrupt:
        print(f'\nTraining interrupted. Resume from the latest complete checkpoint in {OUT_DIR}. Partial epochs are not saved.',flush=True)
        raise SystemExit(130)
    print('best epoch:',best_ep,'best val:',best_val,'last completed epoch:',completed,'saved:',OUT_DIR,flush=True)


if __name__=='__main__': run()
