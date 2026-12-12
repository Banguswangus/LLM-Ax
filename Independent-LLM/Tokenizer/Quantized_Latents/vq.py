"""CPU Lloyd codebook for four-byte patches; a raw escape makes a lossless transport."""
import numpy as np

def blocks(data):
    return np.frombuffer(data + b'\0' * (-len(data)%4),dtype=np.uint8).reshape(-1,4)

def nearest(x, centers):
    centers = centers.astype(np.float32)
    norm = (centers**2).sum(1)
    return np.concatenate([np.argmin(norm - 2*part.astype(np.float32)@centers.T,axis=1)
                           for part in np.array_split(x,max(1,(len(x)+511)//512))])

def fit(docs,k=128):
    rng = np.random.default_rng(911)
    x = blocks(b''.join(docs))
    x = x[rng.choice(len(x),32768,replace=False)]
    centers = x[rng.choice(len(x),k,replace=False)].copy()
    for _ in range(8):
        ids = nearest(x,centers)
        for i in range(k):
            group = x[ids==i]
            if len(group):
                centers[i] = np.rint(group.mean(0))
    return centers

def pack(data,centers):
    x = blocks(data)
    ids = nearest(x,centers)
    exact = (x==centers[ids]).all(1)
    stream = bytearray(len(data).to_bytes(8,'little'))
    for row,i,ok in zip(x,ids,exact):
        stream.append(int(i) if ok else 255)
        if not ok:
            stream.extend(row.tobytes())
    return bytes(stream)

def unpack(stream,centers):
    length = int.from_bytes(stream[:8],'little')
    out = bytearray()
    i = 8
    while i<len(stream):
        code = stream[i]
        i += 1
        if code == 255:
            out.extend(stream[i:i+4])
            i += 4
        else:
            out.extend(centers[code].tobytes())
    return bytes(out[:length])
