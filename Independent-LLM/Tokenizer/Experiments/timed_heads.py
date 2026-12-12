"""Paired, warmed, three-second training intervals. Rotate execution order across seeds."""
import json, math, time
import numpy as np
import torch
from torch.nn import functional as F
from .heads import Predictor,windows,sync,Monitor,B,V
from .factored import Factored
from .data import OUT,corpus,save
from ..Error_Correction.hamming import Hamming,bits
from ..BPE_Baseline.codec import Codec

def main():
    docs,valid,_=corpus()
    c=Codec(json.loads((OUT/'merges.json').read_text()))
    train=windows(docs,c)
    val={k:windows([v],c) for k,v in valid.items()}
    torch.set_float32_matmul_precision('high')
    tables={k:torch.tensor(x,device='cuda',dtype=torch.float32) for k,x in
            [('binary',bits(np.arange(V),15)),('ecc',Hamming().encode(np.arange(V)))]}
    modes=['tied','binary','ecc','factored']
    for seed in [913,914,915]:
        for mode in modes[seed%4:]+modes[:seed%4]:
            def setup():
                torch.manual_seed(seed)
                net=Factored() if mode=='factored' else Predictor({'tied':V,'ecc':20,'binary':15}[mode])
                net=net.cuda()
                return net,torch.optim.AdamW(net.parameters(),lr=.001),torch.Generator(device='cuda').manual_seed(seed+1)
            def step():
                batch=train[torch.randint(len(train),(B,),device='cuda',generator=gen)]
                y=batch[:,4]
                z=net(batch[:,:4])
                if mode=='factored':
                    loss=net.loss(z,y)
                elif mode=='tied':
                    loss=F.cross_entropy(z,y)
                else:
                    loss=F.binary_cross_entropy_with_logits(z,tables[mode][y])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net,opt,gen=setup()
            for _ in range(12):
                step()
            sync()
            del net,opt,gen
            net,opt,gen=setup()
            steps=0
            torch.cuda.reset_peak_memory_stats()
            mon=Monitor()
            mon.thread.start()
            sync()
            start=time.perf_counter()
            while True:
                for _ in range(4):
                    step()
                steps+=4
                sync()
                elapsed=time.perf_counter()-start
                if elapsed>=3:
                    break
            peak=torch.cuda.max_memory_allocated()
            mon.stop.set()
            mon.thread.join()
            ds={}
            with torch.inference_mode():
                for domain,data in val.items():
                    nll=0.
                    count=0
                    for batch in data.split(64):
                        y=batch[:,4]
                        z=net(batch[:,:4])
                        if mode=='factored':
                            nll+=len(y)*net.loss(z,y).item()
                        else:
                            scores=z if mode=='tied' else z@tables[mode].T
                            nll+=F.cross_entropy(scores,y,reduction='sum').item()
                        count+=sum(len(c.vocab[t]) for t in y.tolist())
                    ds[domain]=dict(nll=nll,nbytes=count)
            text=[v for k,v in ds.items() if k!='random']
            record=dict(mode=mode,seed=seed,steps=steps,train_s=elapsed,domains=ds,
                text_bpb=sum(x['nll'] for x in text)/math.log(2)/sum(x['nbytes'] for x in text),
                peak_train_vram=peak,peak_system_used_sample=max(mon.ram),gpu_util_samples=mon.util)
            save(f'timed-{mode}-{seed}.json',record)
            print(mode,seed,steps,record['text_bpb'],flush=True)
if __name__=='__main__':
    main()
