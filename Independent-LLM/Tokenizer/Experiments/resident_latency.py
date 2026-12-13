"""Measure continuous warmed lookup without CPU reference work between calls."""
from statistics import median
import time
import torch
import numpy as np
from .fast_memory import datasets, samples, gpu_pair, Compact, Resident, retrieve, save

def timed(fn):
    for _ in range(15):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(21):
        start = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter_ns()-start)/1e6)
    return dict(median=median(values),p90=float(np.percentile(values,90)))

def main():
    raw,_,tests,codec = datasets()
    report = {}
    for mode,c,vocab in [("byte",None,256),("bpe",codec,4096)]:
        resident = Resident(Compact(*samples(raw,c),vocab))
        for domain,text in tests["fresh"].items():
            for size in (64,16384):
                pair = samples(text[:size],c)
                device = gpu_pair(pair)
                report[f"{mode}-{domain}-{size}"] = dict(mode=mode,domain=domain,bytes=size,
                    lookup=timed(lambda:resident(*device)),
                    features=timed(lambda:retrieve(resident,device)),
                    transfer_features=timed(lambda:retrieve(resident,gpu_pair(pair))))
    save("resident_latency",report)

if __name__=="__main__":
    main()
