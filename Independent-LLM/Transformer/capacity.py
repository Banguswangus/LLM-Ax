"""Short disposable optimizer probes on random IDs. No weights are retained."""
import json
import statistics
import time
import gc
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Ax,Config

CASES = [
    (Config(),8),
    (Config(width=512,layers=16,heads=8,kv_heads=4,ff=1408),8),
    (Config(width=768,layers=18,heads=12,kv_heads=6,ff=2048),8),
    (Config(width=1024,layers=28,heads=16,kv_heads=8,ff=2816),4),
    (Config(width=1792,layers=28,heads=28,kv_heads=14,ff=4864),2),
    (Config(width=2048,layers=26,heads=32,kv_heads=16,ff=5504),1),
]
LARGE = [(CASES[4][0],4),(Config(width=2048,layers=32,heads=32,kv_heads=16,ff=5504),1)]

def probe(cfg,batch):
    torch.manual_seed(333)
    torch.cuda.reset_peak_memory_stats()
    free,total = torch.cuda.mem_get_info()
    with torch.device("meta"):
        count = sum(p.numel() for p in Ax(cfg).parameters())
    info = dict(config=asdict(cfg),params=count,batch=batch,free_bytes=free)
    if free < count*16 + 6*2**30:
        return dict(info,skipped="Insufficient headroom for optimizer probe")
    model = Ax(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=1e-5,fused=True,betas=(.9,.95))
    sample = torch.randint(cfg.vocab,(batch,cfg.context+1),device="cuda")
    times = []
    for step in range(10):
        torch.cuda.synchronize()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits = model(sample[:,:-1])
            loss = F.cross_entropy(logits.flatten(0,1),sample[:,1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite loss")
    return dict(info,times=times,tokens_s=batch*cfg.context/statistics.median(times[3:]),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--large",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,seed=333,runs=[])
    for cfg,batch in (LARGE if args.large else CASES):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            row = probe(cfg,batch)
        except torch.cuda.OutOfMemoryError as exc:
            row = dict(config=asdict(cfg),batch=batch,error=str(exc))
        report["runs"].append(row)
        path = args.out
        path.write_text(json.dumps(report,indent=2),encoding="utf8",newline="\n")
        print(row.get("params"),row.get("tokens_s"),row.get("peak_allocated",0)/2**30,flush=True)
        if "error" in row:
            break
