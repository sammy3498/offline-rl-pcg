"""Shared IQL architecture, matching the original Phase 8/9 checkpoint keys."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader

EMBED_DIM=32; HID_DIM=128; BATCH_SIZE=64; GAMMA=0.99; EXPECTILE=0.7; TEMP=3.0; LR=3e-4
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

class RLDS(Dataset):
    def __init__(self,s,a,r,ns,d):
        self.s=s; self.a=a; self.r=r; self.ns=ns; self.d=d
    def __len__(self): return len(self.s)
    def __getitem__(self,i):
        return (torch.tensor(self.s[i],dtype=torch.long),torch.tensor(self.a[i],dtype=torch.long),torch.tensor(self.r[i],dtype=torch.float32),torch.tensor(self.ns[i],dtype=torch.long),torch.tensor(self.d[i],dtype=torch.float32))

class Enc(nn.Module):
    def __init__(self,n_tiles,emb,hid,h,w):
        super().__init__(); self.emb=nn.Embedding(n_tiles,emb)
        self.net=nn.Sequential(nn.Linear(h*w*emb,hid),nn.ReLU(),nn.Linear(hid,hid),nn.ReLU())
    def forward(self,x):
        z=self.emb(x); return self.net(z.reshape(x.size(0),-1))

class QNet(nn.Module):
    def __init__(self,n_tiles,emb,hid,h,w):
        super().__init__(); self.enc=Enc(n_tiles,emb,hid,h,w); self.aemb=nn.Embedding(n_tiles,emb)
        self.head=nn.Sequential(nn.Linear(hid+h*emb,hid),nn.ReLU(),nn.Linear(hid,1)); self.h=h; self.embd=emb
    def forward(self,s,a):
        z=self.enc(s); ae=self.aemb(a).reshape(a.size(0),self.h*self.embd)
        return self.head(torch.cat([z,ae],dim=1)).squeeze(1)

class VNet(nn.Module):
    def __init__(self,n_tiles,emb,hid,h,w):
        super().__init__(); self.enc=Enc(n_tiles,emb,hid,h,w)
        self.head=nn.Sequential(nn.Linear(hid,hid),nn.ReLU(),nn.Linear(hid,1))
    def forward(self,s): return self.head(self.enc(s)).squeeze(1)

class PolicyNet(nn.Module):
    def __init__(self,n_tiles,emb,hid,h,w):
        super().__init__(); self.enc=Enc(n_tiles,emb,hid,h,w)
        self.head=nn.Sequential(nn.Linear(hid,hid),nn.ReLU(),nn.Linear(hid,h*n_tiles)); self.h=h; self.n_tiles=n_tiles
    def forward(self,s): return self.head(self.enc(s)).view(s.size(0),self.h,self.n_tiles)
    def log_prob(self,s,a): return F.log_softmax(self.forward(s),dim=-1).gather(2,a.unsqueeze(-1)).squeeze(-1).sum(dim=1)
    @torch.no_grad()
    def act(self,s): return torch.argmax(self.forward(s),dim=-1)

def expectile_loss(diff,exp=EXPECTILE): return (torch.where(diff>0,exp,1.0-exp)*diff.square()).mean()

def norm_rewards(r,vr):
    m=float(r.mean()); s=float(r.std())+1e-6
    return ((r-m)/s).astype(np.float32),((vr-m)/s).astype(np.float32),m,s

def make_models(n,h,w,emb=EMBED_DIM,hid=HID_DIM):
    args=(n,emb,hid,h,w)
    return tuple(cls(*args).to(DEVICE) for cls in (QNet,QNet,VNet,PolicyNet))

def make_loaders(phase4,phase6,mean=None,std=None,eps=0.0):
    arrays=[]
    for split in ('train','val'):
        s,a,ns,d=[np.load(phase4/f'{split}_{k}.npy',mmap_mode='r') for k in ('states','actions','next_states','dones')]
        r=np.load(phase6/f'{split}_rewards.npy')
        arrays.append((s,a,r,ns,d))
    if mean is None: mean=float(arrays[0][2].mean()); std=float(arrays[0][2].std())+1e-6
    loaders=[]
    for i,(s,a,r,ns,d) in enumerate(arrays):
        ds=RLDS(s,a,((r-mean)/(std+eps)).astype(np.float32),ns,d)
        loaders.append(DataLoader(ds,batch_size=BATCH_SIZE,shuffle=(i==0)))
    return loaders[0],loaders[1],mean,std
