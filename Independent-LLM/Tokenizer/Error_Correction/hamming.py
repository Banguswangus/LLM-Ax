import numpy as np

def bits(values, width):
    values = np.asarray(values, dtype=np.int64)
    return ((values[...,None] >> np.arange(width)) & 1).astype(np.uint8)

def integer(words):
    return words @ (1 << np.arange(words.shape[-1]))

def distance(a, b):
    return np.count_nonzero(np.asarray(a) != b, axis=-1)

class Hamming:
    def __init__(self, k=15):
        r = 1
        while 2**r < k + r + 1:
            r += 1
        self.k, self.n = k, k+r
        pos = np.arange(1,self.n+1)
        self.H = bits(pos,r).T
        self.parity = np.array([2**i-1 for i in range(r)])
        self.data = np.flatnonzero((pos & (pos-1)) != 0)

    def encode(self, ids):
        data = bits(ids,self.k)
        out = np.zeros((*data.shape[:-1],self.n), dtype=np.uint8)
        out[...,self.data] = data
        out[...,self.parity] = (out @ self.H.T) % 2
        return out

    def hard(self, received):
        out = np.asarray(received,dtype=np.uint8).reshape(-1,self.n).copy()
        syndrome = integer((out @ self.H.T)%2)
        rows = np.flatnonzero((syndrome>0) & (syndrome<=self.n))
        out[rows,syndrome[rows]-1] ^= 1
        ids = integer(out[:,self.data])
        ids[syndrome>self.n] = -1
        return ids.reshape(received.shape[:-1])

    def soft(self, logits):
        table = self.encode(np.arange(2**self.k)).astype(np.float32)
        return np.argmax(np.asarray(logits) @ table.T, axis=-1)
