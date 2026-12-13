"""Paired byte and tied-BPE memory controls, plus causal whole-patch bypass."""
from time import perf_counter
import numpy as np
import torch
from .fast_memory import datasets, inputs, gpu_pair, retrieve, save
from .playback import prepare, train_model, fit_gate, measure, SEEDS
from ..Ngram_Compatibility.compact import Compact, samples
from ..Ngram_Compatibility.gpu import Resident
from ..Ngram_Compatibility.whole_patch import WholePatch, subset

def combined_batch(batches, byte):
    cols = [torch.cat(parts) for parts in zip(*batches)]
    if byte:
        cols[1] = torch.arange(len(cols[0]),device="cuda").repeat_interleave(8)
    return cols

def bpb(prob, nbytes):
    return float(-prob.double().log2().sum()/nbytes)

def target(p,y):
    return p.gather(1,y[:,None]).squeeze(1)

@torch.no_grad()
def detailed(model, batch, gate, index, pair):
    y = batch[-1]
    p,x,_ = retrieve(index,pair)
    q = model(*batch[:-1]).softmax(1)
    w = gate(x).sigmoid()
    return p,q,w*p+(1-w)*q

@torch.no_grad()
def bypass(model,batch,gate,index,pair,bank,policy):
    p,x,nodes = retrieve(index,pair)
    words,skip = bank.propose(nodes,*policy)
    y = batch[-1]
    actual = y.view(-1,8)
    mem = target(p,y).view(-1,8)
    # A skipped patch is a joint distribution: empirical candidate plus a
    # normalized memory-only escape. Score in log space to protect tiny tails.
    log_escape = mem.double().log2().sum(1)-1
    correct = (words==actual).all(1)
    log_joint = torch.where(correct,torch.log2(.5+log_escape.exp2()),log_escape)
    args = subset(batch,~skip)
    if len(args[0]):
        q = model(*args).softmax(1)
        neural = target(q,actual[~skip].flatten()).view(-1,8)
        w = gate(x).sigmoid().view(-1,8)[~skip]
        mixed = w*mem[~skip]+(1-w)*neural
        log_joint[~skip] = mixed.double().log2().sum(1)
    return -log_joint.sum()/len(y),skip,correct

def run(kind,raw,calibration,tests,codec):
    byte = codec is None
    whole = kind=="byte"
    mode = "Ax-02" if byte else "Ax-00"
    train = samples(raw,codec)
    index = Compact(*train,256 if byte else 4096,depth=7 if kind=="byte7" else 8)
    resident = Resident(index)
    if whole:
        bank = WholePatch(index,raw,train)
        save("patch_index",dict(bytes=bank.table.numel()*4+bank.text.numel()+bank.columns.numel()*8))
    order = np.random.default_rng(991).permuted(np.arange(len(raw)//64).reshape(4,-1),axis=1).T.ravel()
    training = prepare(raw,order,mode,codec)
    policies = [(1,0.),(2,.5),(3,.8)]
    for seed in SEEDS:
        model,meta = train_model(mode,seed,training)
        for cap in ([False] if byte else [False,True]):
            label = "bpe-span8" if cap else kind
            cal = []
            for text in calibration.values():
                groups = prepare(text,np.arange(len(text)//64),mode,codec)
                p,x,_ = retrieve(resident,gpu_pair(inputs(text,codec,cap)))
                cal.append((groups,(p,x)))
            gate = fit_gate(model,cal)
            del cal
            log = dict(seed=seed,model=label,training=meta,weights=gate.weight.tolist(),
                       index_bytes=sum(a.nbytes for a in index.arrays()),
                       bias=gate.bias.tolist(),splits={})
            for split,domains in tests.items():
                rows = {}
                for name,text in domains.items():
                    start = perf_counter()
                    groups = prepare(text,np.arange(len(text)//64),mode,codec)
                    batch = combined_batch(groups,byte)
                    pair = gpu_pair(inputs(text,codec,cap))
                    torch.cuda.synchronize()
                    prep_ms = (perf_counter()-start)*1000
                    y = batch[-1]
                    assert torch.equal(pair[0],y)
                    p,q,mix = detailed(model,batch,gate,resident,pair)
                    row = dict(memory=bpb(target(p,y),len(text)),neural=bpb(target(q,y),len(text)),
                               blend=bpb(target(mix,y),len(text)),half=bpb(target((p+q)/2,y),len(text)),
                               prepare_ms=prep_ms,positions=len(y))
                    del p,q,mix
                    @torch.no_grad()
                    def dense_score():
                        pm,features,_ = retrieve(resident,pair)
                        pn = model(*batch[:-1]).softmax(1)
                        w = gate(features).sigmoid().flatten()
                        prob = w*target(pm,y)+(1-w)*target(pn,y)
                        return -prob.double().log2().sum()/len(text)
                    check,row["blend_ms"] = measure(dense_score)
                    assert abs(float(check)-row["blend"])<1e-5
                    if whole:
                        row["patches"] = []
                        for policy in policies:
                            (loss,skip,correct),ms = measure(lambda:bypass(
                                model,batch,gate,resident,pair,bank,policy))
                            row["patches"].append(dict(min_hits=policy[0],min_share=policy[1],
                                bpb=float(loss),ms=ms,total=len(skip),skipped=int(skip.sum()),
                                exact=int((correct&skip).sum())))
                    rows[name] = row
                log["splits"][split] = rows
                print(label,seed,split,round(np.mean([r["blend"] for r in rows.values()]),5),flush=True)
            save(f"{label}-{seed}",log)

if __name__=="__main__":
    torch.set_float32_matmul_precision("high")
    raw,calibration,tests,codec = datasets()
    run("byte",raw,calibration,tests,None)
    run("bpe",raw,calibration,tests,codec)
    run("byte7",raw,calibration,tests,None)
