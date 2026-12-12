import time
from .data import corpus, save
from ..BPE_Baseline.codec import train

if __name__ == '__main__':
    docs, val, manifest = corpus()
    start = time.perf_counter()
    merges = train(docs,32768)
    save("merges.json",merges)
    save("corpus.json",dict(files=manifest,train_bytes=sum(map(len,docs)),validation_bytes={k:len(v) for k,v in val.items()},fit_seconds=time.perf_counter()-start,vocab=256+len(merges)))
    print('vocabulary',256+len(merges))
