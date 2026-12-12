import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .vq import blocks
from ..Error_Correction.hamming import bits,integer
from ..Experiments.data import corpus,save,OUT

class BinaryAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(32,96),nn.GELU(),nn.Linear(96,8))
        self.decoder=nn.Sequential(nn.Linear(8,96),nn.GELU(),nn.Linear(96,32))

    def forward(self,x):
        p=self.encoder(x).sigmoid()
        q=(p>.5).float()
        return q,self.decoder(p+(q-p).detach())

def main():
    torch.manual_seed(118)
    device='cuda'
    docs,valid,_=corpus()
    train=torch.tensor(blocks(b''.join(docs)).copy(),device=device)
    lookup=torch.tensor(bits(np.arange(256),8),device=device,dtype=torch.float32)
    net=BinaryAE().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    curve=[]
    for i in range(400):
        batch=train[torch.randint(len(train),(512,),device=device)].long()
        x=lookup[batch].flatten(1)
        _,z=net(x)
        loss=F.binary_cross_entropy_with_logits(z,x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (0,49,99,199,399):
            curve.append([i+1,loss.item()])
    rows={}
    with torch.inference_mode():
        for domain,raw in valid.items():
            x=lookup[torch.tensor(blocks(raw).astype(int),device=device)].flatten(1)
            q,z=net(x)
            pred=integer((z>0).cpu().numpy().reshape(-1,8)).astype(np.uint8)[:len(raw)]
            rows[domain]=dict(byte_accuracy=float((pred==np.frombuffer(raw,np.uint8)).mean()),
                patch_exact=float(((z>0)==x).all(1).float().mean()),active_codes=len(np.unique(integer(q.cpu().numpy().astype(int)))),
                exact=pred.tobytes()==raw)
    torch.save(net.cpu().state_dict(),OUT/'binary-ae.pt')
    save('binary-ae.json',dict(curve=curve,domains=rows,seed=118,params=sum(p.numel() for p in net.parameters())))
if __name__=='__main__':
    main()
