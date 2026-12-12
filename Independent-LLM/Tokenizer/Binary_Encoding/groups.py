import numpy as np

def encode(data,width):
    if not 1 <= width <= 16:
        raise ValueError("width must be in 1..16")
    stream = np.unpackbits(np.frombuffer(data,dtype=np.uint8))
    pad = (-len(stream)) % width
    words = np.pad(stream,(0,pad)).reshape(-1,width)
    return words @ (1 << np.arange(width-1,-1,-1)), len(data)

def decode(ids,width,length):
    stream = ((np.asarray(ids)[:,None] >> np.arange(width-1,-1,-1)) & 1).astype(np.uint8)
    return np.packbits(stream.ravel()[:8*length]).tobytes()
