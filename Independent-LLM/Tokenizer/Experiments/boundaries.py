"""Paired GPU study. Exactly two patches per 16 bytes, with a causal interior cut."""
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .boundary_data import corpus, save, OUT
from .patch_lm import PatchLM
from .heads import Monitor
from ..BPE_Baseline.codec import Codec, train
from ..Entropy_Patching.patch import fit_entropy

SEEDS = [913, 914, 915]
STEPS = 512
SECONDS = 3.0
BATCH = 32
VOCAB = 4096
MODES = ["fixed8", "high", "random", "low", "tied-bpe"]

def cuts(blocks, entropy, threshold, direction):
    # At cut j only bytes through j-1 have arrived. Stop at the first trigger.
    scores = entropy[blocks[:, 5:9]]
    hit = scores >= threshold if direction == "high" else scores <= threshold
    return np.where(hit.any(1), 6 + hit.argmax(1), 10)

def calibrate(blocks, entropy, direction):
    # Balance the first and second segment lengths without looking at test data.
    levels = np.unique(entropy[blocks[:, 5:9]])
    candidates = np.quantile(levels, np.linspace(0, 1, 65))
    return float(min(candidates, key=lambda t: abs(cuts(blocks, entropy, t, direction).mean()-8)))

def patch_arrays(raw, mode, entropy, config, rng):
    y = np.frombuffer(raw, np.uint8).reshape(-1, 64).astype(np.int64)
    blocks = y.reshape(-1, 16)
    if mode == "fixed8":
        split = np.full(len(blocks), 8)
    elif mode == "random":
        split = rng.choice(np.arange(6, 11), size=len(blocks), p=config["probabilities"])
    else:
        split = cuts(blocks, entropy, config[mode], mode)
    starts = np.empty((len(y), 8), dtype=np.int64)
    starts[:, ::2] = np.arange(0, 64, 16)
    starts[:, 1::2] = starts[:, ::2] + split.reshape(-1, 4)
    idx = np.arange(64)[None, :]
    which = (starts[:, :, None] <= idx[:, None, :]).sum(1)-1
    pos = idx - np.take_along_axis(starts, which, axis=1)
    prev = np.where(pos == 0, 256, np.roll(y, 1, axis=1))
    hist = y[np.arange(len(y))[:, None, None], starts[:, :, None] - np.arange(4, 0, -1)]
    hist[:, 0] = 256
    return (hist, which, pos, prev, y), np.bincount(split, minlength=11)[6:].tolist()

class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB+1, 128)
        nn.init.normal_(self.embedding.weight, std=.04)
        self.body = nn.Sequential(nn.Linear(512, 1080), nn.GELU(),
                                  nn.Linear(1080, 128), nn.LayerNorm(128))

    def forward(self, x):
        hidden = self.body(self.embedding(x).flatten(1))
        return F.linear(hidden, self.embedding.weight[:VOCAB])

def token_arrays(raw, codec):
    # Pad only the context. All targets are genuine canonical tokens.
    rows = []
    for i in range(0, len(raw), 64):
        ids = codec.encode(raw[i:i+64])
        rows.append(np.lib.stride_tricks.sliding_window_view([VOCAB]*4 + ids, 5))
    return rows

def batches(arrays, order, bpe):
    result = []
    for indices in order.reshape(-1, BATCH):
        if bpe:
            tokens = np.concatenate([arrays[i] for i in indices])
            batch = (tokens[:, :4], tokens[:, 4])
        else:
            hist, which, pos, prev, y = [a[indices] for a in arrays]
            which += np.arange(BATCH)[:, None]*8
            batch = (hist.reshape(-1, 4), which.ravel(), pos.ravel(), prev.ravel(), y.ravel())
        result.append(tuple(torch.as_tensor(x, device="cuda", dtype=torch.long) for x in batch))
    return result

@torch.inference_mode()
def evaluate(model, validation):
    result = {}
    for name, batches_for_language in validation.items():
        losses = [F.cross_entropy(model(*batch[:-1]), batch[-1], reduction="sum")
                  for batch in batches_for_language]
        result[name] = torch.stack(losses).sum().item() / (16384*math.log(2))
    result["mean"] = float(np.mean(list(result.values())))
    return result

def trial(mode, seed, training, validation):
    bpe = mode == "tied-bpe"
    def init():
        torch.manual_seed(seed)
        model = (Tied() if bpe else PatchLM()).cuda()
        return model, torch.optim.AdamW(model.parameters(), lr=.001)

    def update(batch):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(*batch[:-1]), batch[-1])
        loss.backward()
        opt.step()
        return loss

    net, opt = init()
    for batch in training[:20]:
        update(batch)
    torch.cuda.synchronize()
    del net, opt
    net, opt = init()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(training))
    monitor = Monitor()
    monitor.thread.start()
    torch.cuda.reset_peak_memory_stats()
    steps = targets = 0
    curve = []
    checkpoints = {}
    elapsed = 0.
    try:
        while len(checkpoints) < 2:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(8):
                index = steps % len(training)
                if index == 0:
                    rng.shuffle(order)
                batch = training[order[index]]
                loss = update(batch)
                targets += batch[-1].numel()
                steps += 1
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            if steps % 128 == 0:
                curve.append([steps, loss.item()])
            for key, reached in (("equal_bytes", steps == STEPS), ("equal_time", elapsed >= SECONDS)):
                if reached and key not in checkpoints:
                    macs = targets*(640*1080 + 128*VOCAB) if bpe else steps*BATCH*(8*640*1792 + 64*128*256)
                    checkpoints[key] = dict(steps=steps, seconds=elapsed, bytes=steps*BATCH*64,
                                            targets=targets, dense_train_flops=6*macs,
                                            scores=evaluate(net, validation))
    finally:
        monitor.stop.set()
        monitor.thread.join()
    record = dict(mode=mode, seed=seed, parameters=sum(p.numel() for p in net.parameters()),
                  checkpoints=checkpoints, training_loss=curve, gpu_util=monitor.util,
                  peak_allocated=torch.cuda.max_memory_allocated(), system_used_peak=max(monitor.ram))
    save(f"{mode}-{seed}", record)
    print(mode, seed, [(key, round(v["scores"]["mean"], 4), v["steps"])
                        for key,v in checkpoints.items()], flush=True)

def main():
    torch.set_float32_matmul_precision("high")
    data, manifest = corpus()
    if (OUT/"sources.json").exists():
        assert json.loads((OUT/"sources.json").read_text()) == manifest
    save("sources", manifest)
    docs = [pair[0] for pair in data.values()]
    raw = b"".join(docs)
    entropy = fit_entropy(docs)
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 16)
    config = {mode:calibrate(blocks, entropy, mode) for mode in ("high", "low")}
    split = cuts(blocks, entropy, config["high"], "high")
    config["probabilities"] = (np.bincount(split, minlength=11)[6:]/len(split)).tolist()
    merges = train([raw[i:i+64] for i in range(0, len(raw), 64)], VOCAB)
    codec = Codec(merges)
    assert len(codec.vocab) == VOCAB
    save("tokenizer", dict(merges=merges, entropy=entropy.tolist()))
    config.update(seeds=SEEDS, steps=STEPS, seconds=SECONDS, batch=BATCH, modes=MODES,
                  torch=torch.__version__, device=torch.cuda.get_device_name(), prep={})
    # Every batch has eight 64-byte windows per language.
    order = np.random.default_rng(991).permuted(np.arange(len(raw)//64).reshape(4,-1), axis=1).T.ravel()
    prepared = {}
    for mode in MODES:
        rng = np.random.default_rng(12345)
        is_bpe = mode == "tied-bpe"
        def prepare(text):
            if is_bpe:
                return token_arrays(text, codec), None
            return patch_arrays(text, mode, entropy, config, rng)
        tic = time.perf_counter()
        arrays, counts = prepare(raw)
        seconds = time.perf_counter()-tic
        train_batches = batches(arrays, order, is_bpe)
        validation = {}
        for name, (_, test) in data.items():
            test_arrays, _ = prepare(test)
            validation[name] = batches(test_arrays, np.arange(len(test)//64), is_bpe)
        prepared[mode] = train_batches, validation
        config["prep"][mode] = dict(seconds=seconds, cut_counts=counts)
    save("config", config)
    for i,seed in enumerate(SEEDS):
        modes = MODES[2*i:] + MODES[:2*i]
        for mode in modes:
            trial(mode, seed, *prepared[mode])

if __name__ == "__main__":
    main()
