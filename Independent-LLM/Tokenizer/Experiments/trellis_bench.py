import json, math, statistics, time
import numpy as np
import torch
from torch.nn import functional as F
from .heads import Predictor,windows,sync,B
from .data import OUT,corpus,save
from ..Error_Correction.hamming import Hamming
from ..Error_Correction.trellis import SyndromeTrellis
from ..BPE_Baseline.codec import Codec

def main():
    h=Hamming()
    torch.manual_seed(613)
    rows=[]
    for device in ('cpu','cuda'):
        table=torch.tensor(h.encode(np.arange(32768)),device=device,dtype=torch.float32)
        dp=SyndromeTrellis(h,device)
        for batch in (1,32,256):
            z=torch.randn(batch,20,device=device,requires_grad=True)
            exhaustive=z@table.T
            ref=exhaustive.logsumexp(1)
            value=dp.log_partition(z)
            grad1,=torch.autograd.grad(ref.sum(),z)
            grad2,=torch.autograd.grad(value.sum(),z)
            assert torch.allclose(grad1,grad2,atol=2e-5)
            assert torch.allclose(value,ref,atol=1e-5)
            assert torch.equal(dp.best(z),exhaustive.argmax(1))
            assert (dp.best(torch.zeros_like(z))==0).all()
            result=dict(batch=batch,device=device,logZ_error=(ref-value).abs().max().item(),
                        gradient_error=(grad1-grad2).abs().max().item())
            with torch.inference_mode():
                for name,fn in [('enum_logZ',lambda:(z@table.T).logsumexp(1)),('dp_logZ',lambda:dp.log_partition(z)),
                        ('enum_map',lambda:(z@table.T).argmax(1)),('dp_map',lambda:dp.best(z))]:
                    times=[]
                    for _ in range(12):
                        if device=='cuda':
                            sync()
                        start=time.perf_counter_ns()
                        fn()
                        if device=='cuda':
                            sync()
                        times.append((time.perf_counter_ns()-start)/1e6)
                    result[name+'_ms']=statistics.median(times[2:])
            rows.append(result)
    save('trellis-kernels.json',rows)
    docs,valid,_=corpus()
    c=Codec(json.loads((OUT/'merges.json').read_text()))
    train=windows(docs,c)
    val={k:windows([v],c) for k,v in valid.items()}
    torch.set_float32_matmul_precision('high')
    dp=SyndromeTrellis(h,'cuda')
    for seed in (913,914,915):
        torch.manual_seed(seed)
        net=Predictor(20).cuda()
        gen=torch.Generator(device='cuda').manual_seed(seed+1)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        curve=[]
        sync()
        tic=time.perf_counter()
        for i in range(120):
            b=train[torch.randint(len(train),(B,),device='cuda',generator=gen)]
            y=b[:,4]
            z=net(b[:,:4])
            loss=(dp.log_partition(z)-(z*table[y]).sum(1)).mean()/20
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i in (0,9,39,79,119):
                curve.append([i+1,loss.item()*20])
        sync()
        elapsed=time.perf_counter()-tic
        output={}
        with torch.inference_mode():
            for domain,data in val.items():
                nll=correct=nbytes=0
                for b in data.split(256):
                    z=net(b[:,:4])
                    y=b[:,4]
                    nll+=(dp.log_partition(z)-(z*table[y]).sum(1)).sum().item()
                    correct+=int((dp.best(z)==y).sum())
                    nbytes+=sum(len(c.vocab[t]) for t in y.tolist())
                output[domain]=dict(nll=nll,nbytes=nbytes,correct=correct,n=len(data),canonical_bits_per_byte=nll/math.log(2)/nbytes)
        save(f'trellis-{seed}.json',dict(mode='ecc-conditional',seed=seed,steps=120,batch=B,params=sum(p.numel() for p in net.parameters()),
            val=output,loss_curve=curve,train_s=elapsed,train_dense_flops_est=6*(5*128*1024+128*20)*B*120))
if __name__=='__main__':
    torch.set_num_threads(6)
    main()
