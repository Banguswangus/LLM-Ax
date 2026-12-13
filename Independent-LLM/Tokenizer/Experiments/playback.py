"""LLM Ax A+C. Paired fixed-exposure replay and batched conditional scoring."""
import math
import time
import json
import statistics
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .boundaries import SEEDS, STEPS, BATCH, Tied, token_arrays, batches, patch_arrays
from .patch_lm import PatchLM
from .retrieval import ROOT, Memory, confidence, save, splits
from ..BPE_Baseline.codec import Codec

class Wide(PatchLM):
    """Retain the old patch state and add a small causal eight-byte branch."""
    def __init__(self):
        super().__init__()
        self.local = nn.Embedding(257, 16)
        self.mix = nn.Sequential(nn.Linear(128,128), nn.GELU(), nn.Linear(128,128))

    def forward(self, hist, which, pos, prev, context):
        state = self.body(self.emb(hist).flatten(1))[which]
        local = self.mix(self.local(context).flatten(1))
        return self.head(self.norm(state + self.pos(pos) + self.emb(prev) + local))

def context_rows(raw):
    data = np.frombuffer(raw, np.uint8).astype(np.int64).reshape(-1,64)
    padded = np.pad(data, ((0,0),(8,0)), constant_values=256)
    return np.lib.stride_tricks.sliding_window_view(padded, 8, axis=1)[:,:64].copy()

def prepare(raw, order, mode, codec):
    if mode == "Ax-00":
        return batches(token_arrays(raw, codec), order, True)
    arrays, _ = patch_arrays(raw, "fixed8", None, None, None)
    result = batches(arrays, order, False)
    if mode == "Ax-01":
        return result
    contexts = torch.tensor(context_rows(raw)[order].reshape(-1,8), device="cuda")
    return [(*batch[:-1], ctx, batch[-1]) for batch,ctx in zip(result,contexts.split(BATCH*64))]

def train_model(mode, seed, training):
    cls = {"Ax-00":Tied, "Ax-01":PatchLM, "Ax-02":Wide}[mode]
    torch.manual_seed(seed)
    model = cls().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(training))
    curve = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(STEPS):
        if i%len(training) == 0:
            rng.shuffle(order)
        batch = training[order[i%len(training)]]
        loss = F.cross_entropy(model(*batch[:-1]), batch[-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i+1)%128 == 0:
            curve.append([i+1,loss.item()])
    torch.cuda.synchronize()
    return model.eval(), dict(parameters=sum(p.numel() for p in model.parameters()),
                              curve=curve, train_seconds=time.perf_counter()-start)

def memory_features(memory, raw):
    p, stats = memory.lookup(raw)
    features = np.column_stack([confidence(p), p.max(1), np.log1p(stats[:,0]), stats[:,1]/8])
    return torch.tensor(p,device="cuda"), torch.tensor(features,device="cuda",dtype=torch.float32)

@torch.no_grad()
def neural(model, prepared):
    return torch.cat([model(*batch[:-1]).softmax(1) for batch in prepared])

def fit_gate(model, calibration):
    features, pm, pn = [], [], []
    for prepared, (memory, x) in calibration:
        y = torch.cat([b[-1] for b in prepared])[:,None]
        features.append(x)
        pm.append(memory.gather(1,y))
        pn.append(neural(model,prepared).gather(1,y))
    x, pm, pn = map(torch.cat, (features, pm, pn))
    gate = nn.Linear(4,1,device="cuda")
    nn.init.zeros_(gate.weight)
    nn.init.zeros_(gate.bias)
    opt = torch.optim.Adam(gate.parameters(),lr=.05)
    for _ in range(200):
        w = gate(x).sigmoid()
        loss = -(w*pm+(1-w)*pn).log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return gate

def route_plan(prepared, features, threshold=.5):
    """Precompute compact input lists and omit any wholly bypassed patch."""
    plan = []
    for batch,x in zip(prepared, features.split(BATCH*64)):
        hist, which, pos, prev, ctx, _ = batch
        keep = torch.where(x[:,0]>threshold)[0]
        unique, remap = torch.unique(which[keep], return_inverse=True)
        plan.append((keep,(hist[unique],remap,pos[keep],prev[keep],ctx[keep])))
    return plan

def score(p, y, nbytes):
    return dict(bpb=float(-p.gather(1,y[:,None]).double().log2().sum()/nbytes),
                top1=float((p.argmax(1)==y).float().mean()))

@torch.inference_mode()
def predict(mode, model, prepared, memory, features, gate, plan):
    if mode == "Ax-05":
        outputs = []
        for (keep,args), pm in zip(plan, memory.split(BATCH*64)):
            out = pm.clone()
            if len(keep):
                out[keep] = model(*args).softmax(1)
            outputs.append(out)
        return torch.cat(outputs)
    pred = neural(model, prepared)
    if mode == "Ax-04":
        weight = gate(features).sigmoid()
        return weight*memory + (1-weight)*pred
    return pred

def measure(fn):
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    return result, statistics.median(times[1:])

def main():
    torch.set_float32_matmul_precision("high")
    data, extra = splits()
    raw = b"".join(train for train,_ in data.values())
    codec = Codec(json.loads((ROOT/"v2/tokenizer.json").read_text())["merges"])
    memory = Memory(raw)
    calibration = [(prepare(text,np.arange(len(text)//64),"Ax-02",codec), memory_features(memory,text))
                   for text in extra.values()]
    order = np.random.default_rng(991).permuted(np.arange(len(raw)//64).reshape(4,-1),axis=1).T.ravel()
    for mode in ("Ax-00","Ax-01","Ax-02"):
        training = prepare(raw,order,mode,codec)
        tests = {}
        for name,(_,test) in data.items():
            indices = np.arange(len(test)//64)
            prepared, prep_ms = measure(lambda:prepare(test,indices,mode,codec))
            tests[name] = prepared, prep_ms
        for seed in SEEDS:
            model, metadata = train_model(mode,seed,training)
            gate = fit_gate(model,calibration) if mode=="Ax-02" else None
            cases = [mode,"Ax-04","Ax-05"] if gate is not None else [mode]
            logs = {case:{} for case in cases}
            if gate is not None:
                metadata["gate_weights"] = gate.weight.tolist()
                metadata["gate_bias"] = gate.bias.tolist()
            for name,(_,test) in data.items():
                prepared, prep_ms = tests[name]
                y = torch.cat([b[-1] for b in prepared])
                mem = features = plan = None
                lookup_ms = plan_ms = 0.
                if gate is not None:
                    start = time.perf_counter()
                    mem, features = memory_features(memory,test)
                    torch.cuda.synchronize()
                    lookup_ms = (time.perf_counter()-start)*1000
                    plan, plan_ms = measure(lambda:route_plan(prepared,features))
                for case in cases:
                    p, ms = measure(lambda:predict(case,model,prepared,mem,features,gate,plan))
                    assert torch.allclose(p.sum(1),torch.ones(len(y),device="cuda"),atol=1e-5)
                    row = score(p,y,len(test))
                    row.update(forward_ms=ms, prepare_ms=prep_ms, retrieval_ms=lookup_ms if case in ("Ax-04","Ax-05") else 0.,
                               route_ms=plan_ms if case=="Ax-05" else 0.)
                    if case=="Ax-05":
                        row["byte_skip"] = 1-sum(len(k) for k,_ in plan)/len(y)
                        row["patch_skip"] = 1-sum(len(args[0]) for _,args in plan)/(len(y)//8)
                    logs[case][name] = row
            for case,metrics in logs.items():
                mean = statistics.mean(row["bpb"] for row in metrics.values())
                save(f"{case}-{seed}",dict(mode=case,seed=seed,training=metadata,languages=metrics,mean=mean))
                print(case,seed,round(mean,5),flush=True)

if __name__=="__main__":
    main()
