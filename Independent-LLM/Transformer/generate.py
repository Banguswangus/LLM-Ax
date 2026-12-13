"""Short local completion with the trained model and optional training-only retrieval."""
import argparse
import json
import torch
from .memory import load_model,model_probs,build_index,Resident,retrieve
from .train import CFG,OUT,corpus

@torch.inference_mode()
def complete(prompt,count,memory=True,seed=1977):
    torch.manual_seed(seed)
    model = load_model()
    docs,codec = corpus()
    ids = codec.encode(prompt.encode("utf8"))
    if memory:
        index = Resident(build_index(docs["train"]))
        params = json.loads((OUT/"retrieval.json").read_text())
        weights = torch.tensor(params["weights"],device="cuda")
        bias = torch.tensor(params["bias"],device="cuda")
    result = []
    for _ in range(count):
        history = ids[-(CFG.context-1):]
        x = torch.tensor([[CFG.vocab]+history],device="cuda")
        p = model_probs(model,x)[-1]
        if memory:
            tail = history[-8:]
            query = torch.tensor(tail+[0],device="cuda",dtype=torch.int32)
            offset = torch.arange(len(query),device="cuda",dtype=torch.int32)
            pm,features,_ = retrieve(index,(query,offset))
            w = (weights@features[-1]+bias).sigmoid()
            p = w*pm[-1]+(1-w)*p
        values,indices = p.topk(20)
        token = indices[torch.multinomial(values,1)].item()
        result.append(token)
        ids.append(token)
    return codec.decode(result)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--tokens",type=int,default=40)
    parser.add_argument("--dense",action="store_true")
    args = parser.parse_args()
    print(complete(args.prompt,args.tokens,not args.dense).decode("utf8",errors="replace"))
