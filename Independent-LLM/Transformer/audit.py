"""Recheck exact token windows across document splits without hash collisions."""
import numpy as np
from .train import corpus
from .aviation import save

def overlap(groups,width):
    # Search byte strings aligned to uint16 token boundaries.
    def spans(group):
        for seq in group.values():
            encoded = seq.astype("<u2").tobytes()
            for i in range(0,len(encoded)-width*2+1,2):
                yield encoded[i:i+width*2]
    reference = set(spans(groups["train"]))
    rows = {}
    for name in ("validation","test"):
        matches = total = 0
        for span in spans(groups[name]):
            matches += span in reference
            total += 1
        rows[name] = dict(matches=matches,windows=total)
    return rows

if __name__=="__main__":
    groups,_ = corpus()
    result = {w:overlap(groups,w) for w in (32,128)}
    print(result)
    save("overlap.json",result)
