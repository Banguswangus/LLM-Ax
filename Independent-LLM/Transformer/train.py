"""Phase 1. Train from scratch, selecting checkpoints by validation loss only."""
from dataclasses import asdict
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from .model import Ax,Config
from .aviation import OUT, save, sha
from Tokenizer.BPE_Baseline.codec import Codec
from Tokenizer.Experiments.heads import Monitor

CFG = Config()
SEED = 1977
BATCH = 8
EPOCHS = 3

def corpus():
    docs = json.loads((OUT/"corpus.json").read_text())["documents"]
    codec = Codec(json.loads((OUT/"merges.json").read_text()))
    groups = {}
    with np.load(OUT/"tokens.npz") as tokens:
        for split,items in docs.items():
            groups[split] = {}
            for name,meta in items.items():
                seq = tokens[name].astype(np.int64)
                if sha(codec.decode(seq))!=meta["sha256"]:
                    raise ValueError(name)
                groups[split][name] = seq
    return groups,codec

def windows(docs):
    rows = []
    for seq in docs.values():
        padded = np.pad(seq,(0,-len(seq)%CFG.context),constant_values=-100)
        rows.append(padded.reshape(-1,CFG.context))
    return torch.tensor(np.concatenate(rows),device="cuda")

def shift(y):
    x = torch.full_like(y,CFG.vocab)
    x[:,1:] = y[:,:-1].masked_fill(y[:,:-1]<0,CFG.vocab)
    return x

def loss(model,y,reduction="mean"):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits = model(shift(y))
        return F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction=reduction)

@torch.no_grad()
def evaluate(model,data,total_bytes):
    nll = torch.stack([loss(model,b,"sum") for b in data.split(BATCH)]).sum()
    return nll.item()/math.log(2)/total_bytes

def main(cfg=CFG):
    if (OUT/"best.pt").exists():
        raise FileExistsError("Use a new AX_TRANSFORMER_OUT directory for another run")
    torch.manual_seed(SEED)
    groups,codec = corpus()
    training = windows(groups["train"])
    valid = windows(groups["validation"])
    nbytes = sum(len(codec.decode(x)) for x in groups["validation"].values())
    model = Ax(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0006,betas=(.9,.95),weight_decay=.1,fused=True)
    steps = math.ceil(len(training)/BATCH)*EPOCHS
    run = dict(config=asdict(cfg),seed=SEED,epochs=EPOCHS,batch=BATCH,steps=steps,
               torch=torch.__version__,device=torch.cuda.get_device_name(),precision="bf16 autocast",
               params=sum(p.numel() for p in model.parameters()),curve=[],validation=[])
    run["initial_bpb"] = evaluate(model,valid,nbytes)
    print("initial",run["params"],run["initial_bpb"],flush=True)
    best = math.inf
    step = 0
    monitor = Monitor()
    monitor.thread.start()
    torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(1,EPOCHS+1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            rolling = []
            for indices in torch.randperm(len(training),device="cuda").split(BATCH):
                step += 1
                lr = .0006*min(step/75,1)*(.55+.45*math.cos(math.pi*step/steps))
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                value = loss(model,training[indices])
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                rolling.append(value.detach())
                if step%50==0 or step==steps:
                    mean = torch.stack(rolling).mean().item()
                    if not math.isfinite(mean):
                        raise FloatingPointError(step)
                    run["curve"].append(dict(step=step,loss_nats=mean,lr=lr))
                    rolling.clear()
                    if step%250==0:
                        print(step,mean,flush=True)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            bpb = evaluate(model,valid,nbytes)
            run["validation"].append(dict(epoch=epoch,bpb=bpb,training_seconds=seconds))
            if bpb<best:
                best = bpb
                run["best_epoch"] = epoch
                tmp = OUT/"checkpoint.tmp"
                torch.save(dict(config=asdict(cfg),weights=model.state_dict(),epoch=epoch,
                                merges_sha256=sha((OUT/"merges.json").read_bytes())),tmp)
                tmp.replace(OUT/"best.pt")
            print(epoch,bpb,seconds,flush=True)
            save("training.json",run)
    finally:
        monitor.stop.set()
        monitor.thread.join()
    run.update(peak_allocated=torch.cuda.max_memory_allocated(),gpu_util=monitor.util,
               peak_system_used=max(monitor.ram),checkpoint_sha256=sha((OUT/"best.pt").read_bytes()))
    save("training.json",run)

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",choices=["10m","49m"],default="10m")
    size = parser.parse_args().size
    main(CFG if size=="10m" else Config(width=512,layers=16,heads=8,kv_heads=4,ff=1408))
