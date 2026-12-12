"""A four-token causal MLP isolates the projection from attention and routing."""
import json, math, os, sys, threading, subprocess, time
from importlib.metadata import version
import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from .data import OUT, corpus, save
from ..BPE_Baseline.codec import Codec
from ..Error_Correction.hamming import Hamming, bits, integer

V, D, H, B, STEPS = 32768,128,1024,256,120
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class Predictor(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.emb = nn.Embedding(V,D)
        nn.init.normal_(self.emb.weight,std=.04)
        self.body = nn.Sequential(nn.Linear(4*D,H),nn.GELU(),nn.Linear(H,D),nn.LayerNorm(D))
        self.proj = nn.Linear(D,width) if width != V else None

    def forward(self,x):
        state = self.body(self.emb(x).flatten(1))
        return self.proj(state) if self.proj is not None else F.linear(state,self.emb.weight)

def windows(docs,codec):
    ids = [torch.tensor(codec.encode(d)) for d in docs if d]
    return torch.cat([x.unfold(0,5,1) for x in ids if len(x)>=5]).to(DEVICE)

def sync():
    if DEVICE=='cuda':
        torch.cuda.synchronize()

class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.util, self.ram = [], []
        self.thread = threading.Thread(target=self.poll,daemon=True)
    def poll(self):
        while not self.stop.is_set():
            self.ram.append(psutil.virtual_memory().used)
            if DEVICE=='cuda':
                result = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
                if result.returncode==0:
                    self.util.append(int(result.stdout.splitlines()[0]))
            self.stop.wait(.15)

def run(mode,seed,train,val,codec,extended=False):
    width = {'tied':V,'binary':15,'ecc':20}[mode]
    torch.manual_seed(seed)
    net = Predictor(width).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    code = Hamming()
    arr = code.encode(np.arange(V)) if mode=='ecc' else bits(np.arange(V),15)
    table = torch.tensor(arr,device=DEVICE,dtype=torch.float32)
    gen = torch.Generator(device=DEVICE).manual_seed(seed+1)
    macs = 5*D*H+D*width
    steps = round(STEPS*(5*D*H+D*V)/macs) if extended else STEPS
    if DEVICE=='cuda':
        torch.cuda.reset_peak_memory_stats()
    monitor = Monitor()
    monitor.thread.start()
    curve = []
    sync()
    start = time.perf_counter()
    for i in range(steps):
        batch = train[torch.randint(len(train),(B,),generator=gen,device=DEVICE)]
        y = batch[:,4]
        z = net(batch[:,:4])
        loss = F.cross_entropy(z,y) if mode=='tied' else F.binary_cross_entropy_with_logits(z,table[y])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (0,9,39,79,119,steps-1):
            curve.append([i+1,loss.item()])
    sync()
    train_s = time.perf_counter()-start
    monitor.stop.set()
    monitor.thread.join()
    metrics = {}
    with torch.inference_mode():
        for domain,data in val.items():
            totals = dict(n=0,nbytes=0,nll=0.,correct=0,raw=0,hard=0,bit=0.,invalid=0)
            sync()
            start = time.perf_counter()
            for batch in data.split(256):
                y = batch[:,4]
                z = net(batch[:,:4])
                if mode=='tied':
                    scores = z
                else:
                    pred = (z>0).cpu().numpy().astype(np.uint8)
                    target = arr[y.cpu().numpy()]
                    totals['raw'] += int((pred==target).all(1).sum())
                    totals['bit'] += float((pred==target).sum())
                    hard = code.hard(pred) if mode=='ecc' else integer(pred)
                    totals['hard'] += int((hard==y.cpu().numpy()).sum())
                    totals['invalid'] += int((hard==-1).sum())
                    scores = z @ table.T
                totals['nll'] += F.cross_entropy(scores,y,reduction='sum').item()
                totals['correct'] += int((scores.argmax(1)==y).sum())
                totals['n'] += len(y)
                totals['nbytes'] += sum(len(codec.vocab[t]) for t in y.tolist())
            sync()
            n = totals['n']
            metrics[domain] = dict(**totals,canonical_bits_per_byte=totals['nll']/math.log(2)/totals['nbytes'],
                top1=totals['correct']/n,eval_s=time.perf_counter()-start)
            if mode!='tied':
                metrics[domain].update(bit_accuracy=totals['bit']/(n*width),word_before=totals['raw']/n,
                    word_after=totals['hard']/n)
    # Decode latency includes converting the same host input to BPE and rendering one next token.
    example = b'def example(x): return x + 1'
    latencies = []
    with torch.inference_mode():
        for _ in range(40):
            sync()
            tic = time.perf_counter_ns()
            ctx = torch.tensor([codec.encode(example)[-4:]],device=DEVICE)
            z = net(ctx)
            if mode=='tied':
                idx = z.argmax().item()
            elif mode=='binary':
                idx = integer((z>0).cpu().numpy())[0]
            else:
                idx = code.hard((z>0).cpu().numpy().astype(np.uint8))[0]
            output = codec.decode([idx]) if idx>=0 else b''
            latencies.append((time.perf_counter_ns()-tic)/1e6)
    record = dict(mode=mode,seed=seed,steps=steps,batch=B,params=sum(p.numel() for p in net.parameters()),
        train_s=train_s,loss_curve=curve,train_dense_flops_est=6*macs*B*steps,infer_dense_flops_per_token_est=2*macs,
        hard_decode_pipeline_ms_median=float(np.median(latencies[5:])),val=metrics,device=DEVICE,torch=torch.__version__,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if DEVICE=='cuda' else None,
        sampled_system_used_peak=max(monitor.ram),process_peak_working_set=psutil.Process().memory_info().peak_wset,
        gpu_util_samples=monitor.util)
    save(f"heads-{mode}-{seed}-{steps}.json",record)
    print(mode,seed,steps,round(train_s,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('high')
    docs,valid,_ = corpus()
    codec = Codec(json.loads((OUT/'merges.json').read_text()))
    training = windows(docs,codec)
    validation = {k:windows([v],codec) for k,v in valid.items()}
    for seed in (913,914,915):
        for mode in ('tied','binary','ecc'):
            run(mode,seed,training,validation,codec)
    for mode in ('binary','ecc'):
        run(mode,913,training,validation,codec,True)
