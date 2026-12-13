"""Ablate the gate on the same Ax-02 model, with a context-mismatch diagnostic."""
import json
import numpy as np
import torch
from .retrieval import Memory, OUT, save, splits
from .playback import SEEDS, prepare, train_model, neural, memory_features, score

def main():
    torch.set_float32_matmul_precision("high")
    data, _ = splits()
    raw = b"".join(pair[0] for pair in data.values())
    memory = Memory(raw)
    order = np.random.default_rng(991).permuted(np.arange(len(raw)//64).reshape(4,-1),axis=1).T.ravel()
    training = prepare(raw, order, "Ax-02", None)
    for seed in SEEDS:
        model, _ = train_model("Ax-02", seed, training)
        original = json.loads((OUT/f"Ax-02-{seed}.json").read_text())
        results = {}
        for name,(_,test) in data.items():
            batch = prepare(test, np.arange(len(test)//64), "Ax-02", None)
            y = torch.cat([b[-1] for b in batch])
            p = neural(model,batch)
            m, _ = memory_features(memory,test)
            delta = abs(score(p,y,len(test))["bpb"] - original["languages"][name]["bpb"])
            assert delta < 1e-5
            # For a causal negative control use the preceding window's prefix at the
            # same offset, with an uninformative first window. Never wrap the tail.
            wrong = torch.cat((torch.full_like(m[:64],1/256), m[:-64]))
            results[name] = dict(replay_error=delta,
                uniform_mix=score((m+p)/2,y,len(test)),
                stale_mix=score((wrong+p)/2,y,len(test)))
        save(f"controls-{seed}",results)

if __name__ == "__main__":
    main()
