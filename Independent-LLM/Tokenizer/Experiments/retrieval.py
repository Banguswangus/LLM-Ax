"""Training-only variable-order byte counts with interpolated backoff."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import psutil
from .boundary_data import corpus, fetch

ROOT = Path(__file__).resolve().parents[1] / "Benchmarks"
OUT = Path(os.environ.get("AX_OUTPUT", ROOT / "v3"))
ORDER = 8

def save(name, record):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf8", newline="\n")
    tmp.replace(path)

def splits():
    data, manifest = corpus()
    if manifest != json.loads((ROOT/"v2/sources.json").read_text()):
        raise ValueError("The pinned v2 files or byte slices changed")
    # Skip the sentence straddling the original training prefix.
    calibration = {}
    for name, (train, test) in data.items():
        sentences, _ = fetch((name, "train"))
        full = b"\n".join(sentences)
        start = full.index(b"\n", len(train))+1
        calibration[name] = full[start:start+4096]
        assert len(calibration[name]) == 4096
    return data, calibration

class Memory:
    def __init__(self, raw, order=ORDER):
        self.order = order
        self.counts = {}
        for i, target in enumerate(raw):
            for n in range(min(i%64, order)+1):
                key = raw[i-n:i]
                row = self.counts.get(key)
                if row is None:
                    row = Counter()
                    self.counts[key] = row
                row[target] += 1

    def lookup(self, raw):
        """Rows are conditional distributions, built without reading the target."""
        prob = np.empty((len(raw), 256), np.float32)
        features = np.zeros((len(raw), 2), np.int32)
        cache = {}
        def distribution(key):
            if key in cache:
                return cache[key]
            row = self.counts.get(key)
            if row is None:
                return distribution(key[1:])
            total = sum(row.values())
            base = distribution(key[1:])[0] if key else np.full(256, 1/256, np.float32)
            mass = len(row)
            result = base * (mass/(mass+total))
            for byte, count in row.items():
                result[byte] += count/(total+mass)
            cache[key] = result, total, len(key)
            return cache[key]
        for i in range(len(raw)):
            key = raw[i-min(i%64,self.order):i]
            p, support, length = distribution(key)
            prob[i] = p
            features[i] = support, length
        return prob, features

def confidence(p):
    return -(p*np.log2(p)).sum(1)

def main():
    data, calibration = splits()
    raw = b"".join(train for train,_ in data.values())
    proc = psutil.Process()
    before = proc.memory_info().rss
    start = time.perf_counter()
    memory = Memory(raw)
    result = dict(build_seconds=time.perf_counter()-start, contexts=len(memory.counts),
                  rss_delta=proc.memory_info().rss-before, max_context=ORDER,
                  calibration_hashes={name:hashlib.sha256(x).hexdigest() for name,x in calibration.items()},
                  languages={})
    for name, (_,test) in data.items():
        start = time.perf_counter()
        p, stats = memory.lookup(test)
        seconds = time.perf_counter()-start
        y = np.frombuffer(test,np.uint8)
        assert np.allclose(p.sum(1), 1, atol=1e-6)
        h = confidence(p)
        hit = p.argmax(1)==y
        result["languages"][name] = dict(bpb=float(-np.log2(p[np.arange(len(y)),y]).mean()),
            top1=float(hit.mean()), lookup_seconds=seconds, mean_context=float(stats[:,1].mean()),
            thresholds=[dict(bits=t, coverage=float((h<=t).mean()),
                             accuracy=float(hit[h<=t].mean()) if (h<=t).any() else None)
                        for t in (.25,.5,1,2,3)])
        print(name, result["languages"][name]["bpb"], flush=True)
    save("memory", result)

if __name__ == "__main__":
    main()
