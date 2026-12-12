"""Big-endian packed IDs, framed by an eight-byte little-endian symbol count."""
import numpy as np
from ..Experiments.data import OUT,corpus,save
from ..BPE_Baseline.codec import Codec
from ..Benchmarks.standalone import timed
import json

def serialize(ids,width):
    x=np.array(ids,dtype=np.int64)
    if not 1<=width<=16 or ((x<0)|(x>=2**width)).any():
        raise ValueError('IDs exceed wire width')
    digits=((x[:,None]>>np.arange(width-1,-1,-1))&1).astype(np.uint8)
    return len(x).to_bytes(8,'little')+np.packbits(digits).tobytes()

def deserialize(blob,width):
    if len(blob)<8 or not 1<=width<=16:
        raise ValueError('Invalid frame')
    n=int.from_bytes(blob[:8],'little')
    if len(blob)!=8+(n*width+7)//8:
        raise ValueError('Invalid payload length')
    digits=np.unpackbits(np.frombuffer(blob[8:],np.uint8))
    if digits[n*width:].any():
        raise ValueError('Nonzero padding')
    return (digits[:n*width].reshape(n,width)@(1<<np.arange(width-1,-1,-1))).tolist()

def main():
    _,data,_=corpus()
    merges=json.loads((OUT/'merges.json').read_text())
    rows=[]
    for width in (12,13,14,15):
        c=Codec(merges[:2**width-256])
        for domain,raw in data.items():
            blob,e=timed(lambda:serialize(c.encode(raw),width))
            recon,d=timed(lambda:c.decode(deserialize(blob,width)))
            assert recon==raw
            rows.append(dict(domain=domain,vocab=2**width,wire_bytes=len(blob),raw_bytes=len(raw),encode_MB_s=len(raw)/e/1e6,
                decode_MB_s=len(raw)/d/1e6,ratio=len(raw)/len(blob),exact=True))
    save('wire.json',rows)
if __name__=='__main__':
    main()
