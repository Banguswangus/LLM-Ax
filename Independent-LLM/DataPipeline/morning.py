"""Reproduce the pinned build before comparing merge prefixes on validation."""
from datetime import date
from statistics import median
from time import perf_counter
from DataPipeline import build as b

def texts(root, split):
    with (root/(split+".jsonl")).open(encoding="utf8") as f:
        return [b.json.loads(line)["text"].encode() for line in f]

def measure(codec, docs, repeats=5):
    speeds = []
    size = sum(map(len,docs))
    for i in range(repeats+1):
        start = perf_counter()
        encoded = [codec.encode(raw) for raw in docs]
        elapsed = perf_counter()-start
        if i:
            speeds.append(size/elapsed)
        b.require(all(codec.decode(ids)==raw for raw,ids in zip(docs,encoded)),"round trip")
    width = (len(codec.vocab)-1).bit_length()
    return dict(achieved=len(codec.vocab),validation_bytes=size,
                tokens=sum(map(len,encoded)),bytes_per_token=size/sum(map(len,encoded)),
                id_bits=width,packed_bytes=sum((len(ids)*width+7)//8 for ids in encoded),
                uint16_bytes=2*sum(map(len,encoded)),round_trips=len(docs),
                median_bytes_per_second=median(speeds),samples=speeds)

def main():
    summary = b.verify(b.DEFAULT)
    with b.TemporaryDirectory() as temp:
        root = b.Path(temp)/"rebuild"
        b.require(b.run(root)==summary,"summary differs")
        checks = b.read(root/"checksums.json")
        b.require(checks==b.read(b.DEFAULT/"checksums.json"),"rebuild differs")
        merges = b.train(texts(root,"train"),32768)
        b.require([list(p) for p in merges[:3840]]==b.read(root/"merges.json"),"control changed")
        docs = texts(root,"validation")
        rows = {n:measure(b.Codec(merges[:n-256]),docs) for n in (4096,8192,16384,32768)}
    dest = b.HERE/f"vocab-{date.today().isoformat()}.json"
    with dest.open("x",encoding="utf8") as f:
        b.json.dump(dict(checksums=checks,summary=summary,rows=rows),f,indent=2)
    print(dest,rows)

if __name__=="__main__":
    main()
