import json, math, statistics, time
import numpy as np
from tokenizers import Tokenizer, models
from ..BPE_Baseline.codec import Codec, chunks
from ..Error_Correction.hamming import Hamming
from ..Entropy_Patching.patch import fit_entropy,patch
from ..Binary_Encoding.groups import encode,decode
from ..Quantized_Latents.vq import blocks,nearest,fit,pack,unpack
from ..Ngram_Compatibility.probe import probe
from ..Experiments.data import OUT,corpus,save

def timed(fn):
    times = []
    for _ in range(3):
        start = time.perf_counter()
        value = fn()
        times.append(time.perf_counter()-start)
    return value,statistics.median(times)

def main():
    docs, valid,_ = corpus()
    merges = json.loads((OUT/'merges.json').read_text())
    entropy = fit_entropy(docs)
    centers = fit(docs)
    save('codebook.json',centers.tolist())
    save('entropy.json',entropy.tolist())
    rows,grams = [],{}
    for domain,data in valid.items():
        def bench(name,enc,dec,wire,positions=len):
            ids,e = timed(lambda:enc(data))
            raw,d = timed(lambda:dec(ids))
            size = wire(ids)
            rows.append(dict(domain=domain,method=name,bytes=len(data),positions=positions(ids),
                bytes_per_position=len(data)/positions(ids),wire_bytes=size,raw_over_wire=len(data)/size,
                exact=raw==data,enc_MB_s=len(data)/e/1e6,dec_MB_s=len(data)/d/1e6,roundtrip_ms=(e+d)*1000))
            assert raw==data
            return ids
        for width in (1,4,8,12):
            bench(f'group-{width}',lambda x:encode(x,width),lambda p:decode(p[0],width,p[1]),
                lambda p:8+math.ceil(len(p[0])*width/8),lambda p:len(p[0]))
        for v in (4096,8192,16384,32768):
            codec = Codec(merges[:v-256])
            wire = lambda ids:8+math.ceil(len(ids)*(v-1).bit_length()/8)
            ids = bench(f'bpe-{v}',codec.encode,codec.decode,wire)
            names = [w.decode('latin1') for w in codec.vocab]
            hf = Tokenizer(models.BPE(dict(zip(names,range(v))),[(names[a],names[b]) for a,b in merges[:v-256]]))
            ref = bench(f'reference-{v}',lambda x:hf.encode([s.decode('latin1') for s in chunks(x)],is_pretokenized=True).ids,
                lambda seq:''.join(hf.id_to_token(i) for i in seq).encode('latin1'),wire)
            assert ref==ids
        for method,ent in [('fixed',None),('entropy',entropy)]:
            bench(method,lambda x:patch(x,ent),b''.join,lambda p:len(data))
        bench('vq-escape',lambda x:pack(x,centers),lambda x:unpack(x,centers),len,lambda _:math.ceil(len(data)/4))
        vx = blocks(data)
        vi = nearest(vx,centers)
        rec = centers[vi].tobytes()[:len(data)]
        rows.append(dict(domain=domain,method='vq-lossy',positions=len(vi),exact=rec==data,
            byte_accuracy=sum(a==b for a,b in zip(data,rec))/len(data),bytes_per_position=len(data)/len(vi),
            raw_over_wire=len(data)/(8+math.ceil(len(vi)*7/8))))
        short = data[:4096]
        for method,fn in [('bytes',list),('bpe',codec.encode),('12-bit',lambda x:encode(x,12)[0]),
            ('vq',lambda x:nearest(blocks(x),centers)),('entropy',lambda x:patch(x,entropy))]:
            grams[domain+'-'+method] = probe(fn(short),fn(b'!'+short))
    save('standalone.json',rows)
    save('ngrams.json',grams)
    h = Hamming()
    rng = np.random.default_rng(907)
    channel = []
    for p in (0,.01,.05,.1):
        ids = rng.integers(32768,size=20000)
        words = h.encode(ids)
        noisy = words ^ (rng.random(words.shape)<p)
        hard = h.hard(noisy)
        channel.append(dict(flip_probability=p,word_before=float((words==noisy).all(1).mean()),
            word_after=float((hard==ids).mean()),flagged=float((hard==-1).mean()),
            predicted_success=(1-p)**20+20*p*(1-p)**19))
    save('channel.json',channel)

if __name__=='__main__':
    main()
