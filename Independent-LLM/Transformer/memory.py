"""Phase 2. Fit only a retrieval gate, and compare on identical token targets."""
from time import perf_counter
import json
import math
import numpy as np
import torch
from .aviation import save, OUT, sha
from .train import CFG, BATCH, shift, windows, corpus
from .model import Ax, Config
from Tokenizer.Ngram_Compatibility.compact import Compact
from Tokenizer.Ngram_Compatibility.gpu import Resident
from Tokenizer.Experiments.fast_memory import retrieve
from Tokenizer.Experiments.playback import measure

def load_model():
    path = OUT/"best.pt"
    run = json.loads((OUT/"training.json").read_text())
    assert sha(path.read_bytes())==run["checkpoint_sha256"]
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    assert checkpoint["merges_sha256"]==sha((OUT/"merges.json").read_bytes())
    cfg = Config(**checkpoint["config"])
    assert (cfg.vocab,cfg.context)==(CFG.vocab,CFG.context)
    model = Ax(cfg)
    model.load_state_dict(checkpoint["weights"])
    return model.cuda().eval().requires_grad_(False)

def build_index(docs):
    ids = np.concatenate(list(docs.values())).astype(np.int32)
    offsets = np.concatenate([np.arange(len(x),dtype=np.int32)%CFG.context for x in docs.values()])
    return Compact(ids,offsets,CFG.vocab,depth=8)

def fit_gate(x,pm,pn):
    gate = torch.nn.Linear(4,1,device="cuda")
    torch.nn.init.zeros_(gate.weight)
    torch.nn.init.zeros_(gate.bias)
    opt = torch.optim.Adam(gate.parameters(),lr=.05)
    for _ in range(200):
        w = gate(x).sigmoid().flatten()
        loss = -(w*pm+(1-w)*pn).log().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return gate.eval().requires_grad_(False)

@torch.no_grad()
def model_probs(model,inputs):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits = model(inputs)
    return logits.flatten(0,1).float().softmax(1)

def pair(y):
    ids = y.flatten().clamp_min(0).int()
    offset = torch.arange(len(ids),device="cuda",dtype=torch.int32)%CFG.context
    return ids,offset

@torch.no_grad()
def collect(model,index,docs,gate=None):
    examples = []
    for y in windows(docs).split(BATCH):
        valid = y.flatten()>=0
        neural = model_probs(model,shift(y))[valid]
        p,x,_ = retrieve(index,pair(y))
        pm,x = p[valid],x[valid]
        targets = y.flatten()[valid,None]
        values = [x,pm.gather(1,targets),neural.gather(1,targets)]
        if gate is not None:
            w = gate(x).sigmoid()
            mixed = w*pm+(1-w)*neural
            assert torch.allclose(mixed.sum(1),torch.ones(len(mixed),device="cuda"),atol=1e-5)
            values.extend([w,mixed.gather(1,targets),neural.argmax(1,keepdim=True)==targets,
                           mixed.argmax(1,keepdim=True)==targets])
        examples.append(torch.cat(values,dim=1))
    return torch.cat(examples)

def main():
    model = load_model()
    docs,codec = corpus()
    start = perf_counter()
    cpu = build_index(docs["train"])
    index = Resident(cpu)
    torch.cuda.synchronize()
    report = dict(contexts=len(cpu.keys),index_bytes=sum(a.nbytes for a in cpu.arrays()),
                  build_seconds=perf_counter()-start,documents={})
    print("index",report,flush=True)
    cal = collect(model,index,docs["validation"])
    gate = fit_gate(cal[:,:4],cal[:,4],cal[:,5])
    report.update(weights=gate.weight.tolist(),bias=gate.bias.tolist())
    all_rows = []
    size = 0
    def metrics(rows,nbytes):
        def bits(p):
            return float(-p.double().log2().sum()/nbytes)
        return dict(bytes=nbytes,tokens=len(rows),neural=bits(rows[:,5]),memory=bits(rows[:,4]),
                    half=bits((rows[:,4]+rows[:,5])/2),blend=bits(rows[:,7]),
                    mean_memory_weight=float(rows[:,6].mean()),neural_accuracy=float(rows[:,8].mean()),
                    blend_accuracy=float(rows[:,9].mean()))
    for name,seq in docs["test"].items():
        rows = collect(model,index,{name:seq},gate)
        nbytes = len(codec.decode(seq))
        report["documents"][name] = metrics(rows,nbytes)
        all_rows.append(rows)
        size += nbytes
    report["overall"] = metrics(torch.cat(all_rows),size)
    y = windows(docs["test"])
    y = y[(y>=0).all(1)][:BATCH]
    inputs,lookup = shift(y),pair(y)
    def hybrid():
        q = model_probs(model,inputs)
        p,x,_ = retrieve(index,lookup)
        w = gate(x).sigmoid()
        return w*p+(1-w)*q
    report["benchmark_tokens"] = y.numel()
    for _ in range(5):
        hybrid()
    _,report["neural_ms"] = measure(lambda:model_probs(model,inputs))
    _,report["blend_ms"] = measure(hybrid)
    save("retrieval.json",report)
    print(report["overall"],flush=True)

if __name__=="__main__":
    main()
