"""v4 timing harness. All indexing and fitting use frozen v2 training windows."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .retrieval import Memory, splits, ROOT
from .boundary_data import fetch
from .playback import measure
from ..BPE_Baseline.codec import Codec
from ..Ngram_Compatibility.compact import Compact, samples
from ..Ngram_Compatibility.gpu import Resident

OUT = Path(os.environ.get("AX_FAST_OUT", ROOT/"v4"))

def save(name, obj):
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT/(name+".json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2),encoding="utf8",newline="\n")
    temp.replace(path)

def datasets():
    data, calibration = splits()
    fresh = {}
    for name in data:
        train = set(fetch((name,"train"))[0])
        test = fetch((name,"test"))[0]
        text = b"\n".join(line for line in test if line not in train)
        start = text.index(b"\n",16384)+1
        fresh[name] = text[start:start+16384]
        assert len(fresh[name])==16384
    codec = Codec(json.loads((ROOT/"v2/tokenizer.json").read_text())["merges"])
    return b"".join(x for x,_ in data.values()),calibration,dict(
        replay={k:v[1] for k,v in data.items()},fresh=fresh),codec

def inputs(text, codec, cap=False):
    y, offset = samples(text,codec)
    if cap:
        # Admit only complete previous tokens fitting within eight raw bytes.
        length = np.array([len(x) for x in codec.vocab],dtype=np.int32)[y]
        used = np.zeros_like(y)
        valid = np.zeros_like(y)
        for d in range(1,9):
            used[d:] += length[:-d]
            valid += (used<=8)&(offset>=d)
        offset = valid
    return y,offset

def gpu_pair(pair):
    return tuple(torch.as_tensor(a,device="cuda") for a in pair)

def retrieve(index,pair):
    p,stats = index(*pair)
    features = torch.stack((-(p*p.log2()).sum(1),p.amax(1),
                            stats[:,0].float().log1p(),stats[:,1]/8),1)
    return p,features,stats[:,2]

def main():
    raw,_,tests,codec = datasets()
    result = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                  fresh_sha256={k:hashlib.sha256(v).hexdigest() for k,v in tests["fresh"].items()})
    for name,c,vocab in [("byte",None,256),("bpe",codec,4096)]:
        train = samples(raw,c)
        start = perf_counter()
        idx = Compact(*train,vocab)
        info = dict(build_s=perf_counter()-start,contexts=len(idx.keys),edges=len(idx.weight),
                    array_bytes=sum(a.nbytes for a in idx.arrays()),hash_capacity=len(idx.slots),
                    max_probes=idx.probes,domains={})
        resident = Resident(idx)
        old = Memory(raw) if c is None else None
        for domain,text in tests["fresh"].items():
            pair = inputs(text,c)
            device = gpu_pair(pair)
            cpu,cpu_ms = measure(lambda:idx.cpu(*pair))
            (p,stats),gpu_ms = measure(lambda:resident(*device))
            _,features_ms = measure(lambda:retrieve(resident,device))
            _,host_ms = measure(lambda:retrieve(resident,gpu_pair(pair)))
            error = float(np.abs(cpu[0]-p.cpu().numpy()).max())
            assert error<2e-6 and torch.allclose(p.sum(1),torch.ones(len(p),device="cuda"),atol=2e-6)
            np.testing.assert_array_equal(stats[:,:2].cpu().numpy(),np.column_stack(cpu[1:]))
            row = dict(cpu_ms=cpu_ms,resident_ms=gpu_ms,with_features_ms=features_ms,
                       host_to_features_ms=host_ms,max_error=error,positions=len(p))
            if old:
                ref,row["python_ms"] = measure(lambda:old.lookup(text))
                row["python_error"] = float(np.abs(ref[0]-p.cpu().numpy()).max())
                assert row["python_error"]<2e-6
            info["domains"][domain] = row
            print(name,domain,row,flush=True)
        result[name] = info
        save("timings",result)

if __name__=="__main__":
    main()
