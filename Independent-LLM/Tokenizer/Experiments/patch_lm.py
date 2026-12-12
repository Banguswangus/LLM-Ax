"""One global MLP call per patch and one local categorical prediction per byte."""
import argparse, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data import corpus,save,OUT
from ..Entropy_Patching.patch import patch
from ..Quantized_Latents.vq import blocks,nearest

def features(raw,mode,entropy,centers):
    width={'byte':1,'fixed8':8}.get(mode,4)
    groups=patch(raw,entropy if mode=='entropy' else None,width=width)
    # The global state uses only the last four bytes of the preceding completed patch.
    history=np.full((len(groups),4),256,np.int64)
    for i,segment in enumerate(groups[:-1]):
        tail=list(segment[-4:])
        history[i+1,-len(tail):]=tail
    if mode=='vq' and len(groups)>1:
        x=history[1:].astype(np.uint8)
        history[1:]=centers[nearest(x,centers)]
    lengths=np.array(list(map(len,groups)))
    which=np.repeat(np.arange(len(groups)),lengths)
    offsets=np.arange(len(raw))-np.repeat(np.cumsum(lengths)-lengths,lengths)
    y=np.frombuffer(raw,np.uint8).astype(np.int64)
    prev=np.roll(y,1)
    prev[offsets==0]=256
    return history,which,offsets,prev,y

def combine(rows):
    arrays=[[] for _ in range(5)]
    offset=0
    for h,w,pos,prev,y in rows:
        for dest,src in zip(arrays,(h,w+offset,pos,prev,y)):
            dest.append(src)
        offset+=len(h)
    return [torch.tensor(np.concatenate(a),device='cuda') for a in arrays]

class PatchLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(257,128)
        self.body=nn.Sequential(nn.Linear(512,1792),nn.GELU(),nn.Linear(1792,128))
        self.pos=nn.Embedding(12,128)
        self.norm=nn.LayerNorm(128)
        self.head=nn.Linear(128,256)
    def forward(self,h,w,pos,prev):
        global_states=self.body(self.emb(h).flatten(1))
        return self.head(self.norm(global_states[w]+self.pos(pos)+self.emb(prev)))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--modes',nargs='+',choices=['byte','fixed','fixed8','entropy','vq'],default=['byte','fixed','fixed8','entropy','vq'])
    args=parser.parse_args()
    docs,val,_=corpus()
    entropy=np.array(json.loads((OUT/'entropy.json').read_text()))
    centers=np.array(json.loads((OUT/'codebook.json').read_text()),np.uint8)
    rng=np.random.default_rng(122)
    data=b''.join(docs)
    starts=rng.integers(0,len(data)-64,size=(150,12))
    torch.set_float32_matmul_precision('high')
    for mode in args.modes:
        torch.manual_seed(612)
        net=PatchLM().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        curve=[]
        patches=0
        start=time.perf_counter()
        for i,indices in enumerate(starts):
            h,w,pos,prev,y=combine([features(data[t:t+64],mode,entropy,centers) for t in indices])
            patches+=len(h)
            z=net(h,w,pos,prev)
            loss=F.cross_entropy(z,y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i in (0,24,49,99,149):
                curve.append([i+1,loss.item()])
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        results={}
        with torch.inference_mode():
            for domain,raw in val.items():
                nll=0.
                for i in range(0,len(raw),64):
                    h,w,pos,prev,y=combine([features(raw[i:i+64],mode,entropy,centers)])
                    nll+=F.cross_entropy(net(h,w,pos,prev),y,reduction='sum').item()
                results[domain]=nll/math.log(2)/len(raw)
        nbytes=starts.size*64
        save('patch-'+mode+'.json',dict(mode=mode,seed=612,steps=150,bytes=nbytes,patches=patches,
            params=sum(p.numel() for p in net.parameters()),train_s=seconds,curve=curve,bpb=results,
            train_dense_flops_est=6*(patches*1792*(512+128)+nbytes*128*256)))
        print(mode,results,flush=True)
if __name__=='__main__':
    main()
