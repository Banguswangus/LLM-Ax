"""Compare frozen dense checkpoints on unseen explanatory aerospace prose."""
import json
import os
from pathlib import Path
import torch
import numpy as np
from .aero_data import REPORT, CACHE,sha
from .train import evaluate, windows, corpus, OUT
from .model import Ax,Config

def main():
    pilot = Path(os.environ["LOCALAPPDATA"])/"LLM-Ax-Civil-Aviation"/"ax49m-pilot"
    docs,codec = corpus()
    texts = {}
    for page in json.loads(REPORT.read_text()):
        if "file" in page:
            raw = (CACHE/page["file"]).read_bytes()
            assert sha(raw)==page["sha256"]
            ids = codec.encode(raw)
            assert codec.decode(ids)==raw
            texts[page["file"]] = np.array(ids,dtype=np.int64)
    results = {}
    for run in (OUT,pilot):
        for filename in ("tokens.npz","merges.json"):
            assert sha((run/filename).read_bytes())==sha((OUT/filename).read_bytes())
        metadata = json.loads((run/"training.json").read_text())
        assert metadata["checkpoint_sha256"]==sha((run/"best.pt").read_bytes())
        state = torch.load(run/"best.pt",weights_only=True,map_location="cpu")
        model = Ax(Config(**state["config"]))
        model.load_state_dict(state["weights"])
        model = model.cuda().eval()
        row = {}
        for name,group in [("NASA",texts),("original",docs["test"])]:
            nbytes = sum(len(codec.decode(seq)) for seq in group.values())
            row[name] = dict(documents=len(group),bytes=nbytes,tokens=sum(map(len,group.values())),
                             bpb=evaluate(model,windows(group),nbytes))
        results[metadata["params"]] = row
        print(metadata["params"],row,flush=True)
    Path(__file__).with_name("transfer.json").write_text(json.dumps(results,indent=2),encoding="utf8",newline="\n")

if __name__=="__main__":
    main()
