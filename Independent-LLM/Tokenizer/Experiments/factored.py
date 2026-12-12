"""Exact token likelihood via the chain rule. High group first, then low byte."""
import argparse,json,math,time
import torch
from torch import nn
from torch.nn import functional as F
from .heads import Predictor,V,D,H,B,STEPS,windows,sync
from .data import OUT,corpus,save
from ..BPE_Baseline.codec import Codec

class Factored(Predictor):
    def __init__(self):
        super().__init__(384)
        self.conditional_bias=nn.Parameter(torch.zeros(128,256))
    def loss(self,z,y):
        group=y>>8
        return F.cross_entropy(z[:,:128],group)+F.cross_entropy(z[:,128:]+self.conditional_bias[group],y%256)
    def full(self,z):
        high=z[:,:128].log_softmax(1)
        low=(z[:,None,128:]+self.conditional_bias).log_softmax(2)
        return (high[:,:,None]+low).flatten(1)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--extended-only',action='store_true')
    args=parser.parse_args()
    torch.set_float32_matmul_precision('high')
    docs,valid,_=corpus()
    codec=Codec(json.loads((OUT/'merges.json').read_text()))
    train=windows(docs,codec)
    val={k:windows([v],codec) for k,v in valid.items()}
    macs=5*D*H+D*384
    for seed,steps in [(s,STEPS) for s in (913,914,915)]+[(913,round(STEPS*(5*D*H+D*V)/macs))]:
        if args.extended_only and steps==STEPS:
            continue
        torch.manual_seed(seed)
        net=Factored().cuda()
        gen=torch.Generator(device='cuda').manual_seed(seed+1)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        curve=[]
        sync()
        start=time.perf_counter()
        for i in range(steps):
            batch=train[torch.randint(len(train),(B,),device='cuda',generator=gen)]
            loss=net.loss(net(batch[:,:4]),batch[:,4])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i in (0,9,39,79,119,steps-1):
                curve.append([i+1,loss.item()])
        sync()
        metrics={}
        elapsed=time.perf_counter()-start
        with torch.inference_mode():
            for domain,data in val.items():
                nll=correct=byte_count=greedy=0
                for batch in data.split(64):
                    y=batch[:,4]
                    z=net(batch[:,:4])
                    group=z[:,:128].argmax(1)
                    ids=group*256+(z[:,128:]+net.conditional_bias[group]).argmax(1)
                    greedy+=int((ids==y).sum())
                    nll+=len(y)*net.loss(z,y).item()
                    full=net.full(z)
                    assert torch.allclose(full.logsumexp(1),torch.zeros_like(y,dtype=z.dtype),atol=1e-5)
                    correct+=int((full.argmax(1)==y).sum())
                    byte_count+=sum(len(codec.vocab[t]) for t in y.tolist())
                metrics[domain]=dict(n=len(data),nll=nll,nbytes=byte_count,correct=correct,greedy=greedy,canonical_bits_per_byte=nll/math.log(2)/byte_count)
        save(f'factored-{seed}-{steps}.json',dict(mode='factored',seed=seed,steps=steps,batch=B,params=sum(p.numel() for p in net.parameters()),train_s=elapsed,
            train_dense_flops_est=6*macs*B*steps,loss_curve=curve,val=metrics))
        print(seed,steps,flush=True)
if __name__=='__main__':
    main()
