"""Read-only inference from Phase 8/9. No optimizer or training data needed."""
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from src.config import ROOT
from src.rl_models import PolicyNet

class PolicyRanker:
    def __init__(self, checkpoint=None):
        self.path=Path(checkpoint or ROOT/'outputs'/'phase9'/'best_iql_model.pt')
        with open(ROOT/'outputs'/'phase2'/'meta.json',encoding='utf-8') as f: meta=json.load(f)
        with open(ROOT/'outputs'/'phase8'/'arch_meta.json',encoding='utf-8') as f: arch=json.load(f)
        with open(ROOT/'outputs'/'phase3'/'mdp_spec.json',encoding='utf-8') as f: spec=json.load(f)
        self.h=int(meta['height']); self.n=int(meta['num_tile_types']); self.window=int(arch['window_size']); self.pad=int(spec['pad_id'])
        if spec['window_size']!=self.window or spec['height']!=self.h or arch['height']!=self.h or arch['num_tile_types']!=self.n:
            raise ValueError('Phase 2/3/8 architecture mismatch')
        if self.pad!=meta['tiles']['-']: raise ValueError('Unexpected training padding ID')
        if not self.path.is_file(): raise FileNotFoundError(f'Missing checkpoint: {self.path}. Restore it or explicitly use --method procedural.')
        # Use CPU on this laptop; small batches and few threads avoid oversubscription.
        torch.set_num_threads(min(4,torch.get_num_threads()))
        ckpt=torch.load(self.path,map_location='cpu',weights_only=True)
        cm=ckpt.get('meta',{})
        expected={'height':self.h,'window_size':self.window,'num_tile_types':self.n,'tiles':meta['tiles'],'embed_dim':arch['embed_dim'],'hidden_dim':arch['hidden_dim']}
        for k,v in expected.items():
            if k in cm and cm[k]!=v: raise ValueError(f'Checkpoint metadata mismatch: {k}')
        self.model=PolicyNet(self.n,int(arch['embed_dim']),int(arch['hidden_dim']),self.h,self.window)
        self.model.load_state_dict(ckpt['pi'],strict=True); self.model.eval()
        self.epoch=cm.get('epoch',cm.get('epochs'))
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.label={'checkpoint':str(self.path),'sha256':self.sha256,'epoch':self.epoch,'window_size':self.window}

    @torch.inference_mode()
    def score(self,level):
        """Mean log probability per tile of the candidate's actual actions.
        The state is the preceding window, never the current/future column.
        """
        level=np.asarray(level,dtype=np.int64)
        if level.ndim!=2 or level.shape[0]!=self.h or level.min()<0 or level.max()>=self.n: raise ValueError('Invalid candidate shape or tile ID')
        w=level.shape[1]
        padded=np.pad(level,((0,0),(self.window,0)),constant_values=self.pad)
        states=np.lib.stride_tricks.sliding_window_view(padded,self.window,axis=1)[:,:w,:].transpose(1,0,2)
        total=0.0
        for i in range(0,w,128):
            s=torch.from_numpy(np.array(states[i:i+128],copy=True)); a=torch.from_numpy(np.ascontiguousarray(level[:,i:i+128].T))
            total+=self.model.log_prob(s,a).double().sum().item()
        score=total/(w*self.h)
        if not np.isfinite(score): raise FloatingPointError('Policy gave a non-finite score')
        return score
