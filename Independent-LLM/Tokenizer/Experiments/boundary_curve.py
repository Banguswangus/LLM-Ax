"""Paired checkpoint replay with precomputed schedules from the v2 trial."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from .boundaries import BATCH, SEEDS, PatchLM, batches, evaluate, patch_arrays
from .boundary_data import OUT, corpus, save

def main():
    torch.set_float32_matmul_precision("high")
    data, manifest = corpus()
    assert manifest == json.loads((OUT/"sources.json").read_text())
    config = json.loads((OUT/"config.json").read_text())
    entropy = np.array(json.loads((OUT/"tokenizer.json").read_text())["entropy"])
    raw = b"".join(pair[0] for pair in data.values())
    order = np.random.default_rng(991).permuted(np.arange(len(raw)//64).reshape(4,-1), axis=1).T.ravel()
    for mode in ("fixed8", "high", "random", "low"):
        boundary_rng = np.random.default_rng(12345)
        def encode(text, indices):
            arrays, _ = patch_arrays(text, mode, entropy, config, boundary_rng)
            return batches(arrays, indices, False)
        training = encode(raw, order)
        validation = {name:encode(test, np.arange(len(test)//64)) for name,(_,test) in data.items()}
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = PatchLM().cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=.001)
            rng = np.random.default_rng(seed)
            indices = rng.permutation(len(training))
            curve = {}
            for i in range(2048):
                if i % len(training) == 0:
                    rng.shuffle(indices)
                batch = training[indices[i % len(training)]]
                loss = F.cross_entropy(net(*batch[:-1]), batch[-1])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if i+1 in (128, 256, 512, 768, 1024, 1536, 2048):
                    curve[i+1] = evaluate(net, validation)
            prior = json.loads((OUT/f"{mode}-{seed}.json").read_text())
            ref = prior["checkpoints"]["equal_bytes"]["scores"]["mean"]
            save(f"curve-{mode}-{seed}", dict(curve=curve, replay_error=abs(ref-curve[512]["mean"])))
            print(mode, seed, round(abs(ref-curve[512]["mean"]), 6), flush=True)

if __name__ == "__main__":
    main()
