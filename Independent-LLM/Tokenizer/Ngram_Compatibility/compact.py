"""Static reverse trie and sparse interpolation counts for byte or token windows."""
import numpy as np

def samples(raw, codec=None):
    if len(raw)%64:
        raise ValueError("Expected complete 64-byte windows")
    if codec is None:
        y = np.frombuffer(raw,np.uint8).astype(np.int32)
        return y, np.arange(len(y),dtype=np.int32)%64
    windows = [codec.encode(raw[i:i+64]) for i in range(0,len(raw),64)]
    lengths = np.array(list(map(len, windows)))
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths)-lengths,lengths)
    return np.concatenate(windows).astype(np.int32), offsets.astype(np.int32)

def mix(keys, mask):
    x = keys.astype(np.uint64)
    x ^= x >> 30
    x *= np.uint64(0xbf58476d1ce4e5b9)
    x ^= x >> 27
    x *= np.uint64(0x94d049bb133111eb)
    return ((x ^ (x >> 31)) & mask).astype(np.int64)

def insert(keys):
    capacity = 1 << int(np.ceil(np.log2(max(2,len(keys)/.68))))
    slots = np.zeros(capacity, np.int32)
    idx = np.arange(1,len(keys)+1,dtype=np.int32)
    pos = mix(keys,capacity-1)
    probes = 0
    while len(idx):
        probes += 1
        # Only one new node may claim a free bucket in each round.
        free = slots[pos]==0
        slots[pos[free]] = idx[free]
        missed = slots[pos]!=idx
        idx = idx[missed]
        pos = (pos[missed]+1)&(capacity-1)
    return slots,probes

class Compact:
    def __init__(self, y, offsets, vocab, depth=8):
        self.vocab, self.depth = vocab,depth
        nodes = np.zeros(len(y),np.int64)
        keys = [np.array([-1],np.int64)]
        edges = []
        counts = []
        size = 1
        for d in range(depth+1):
            valid = np.flatnonzero(offsets>=d)
            if d:
                codes = nodes[valid]*vocab+y[valid-d]
                unique, inv = np.unique(codes,return_inverse=True)
                keys.append(unique)
                nodes[valid] = size+inv
                size += len(unique)
            edge, freq = np.unique(nodes[valid]*vocab+y[valid],return_counts=True)
            edges.append(edge)
            counts.append(freq)
        self.keys = np.concatenate(keys)
        self.slots,self.probes = insert(self.keys[1:])
        edge = np.concatenate(edges)
        freq = np.concatenate(counts)
        source = edge//vocab
        degree = np.bincount(source,minlength=size)
        self.ptr = np.r_[0,degree.cumsum()].astype(np.int32)
        self.total = np.bincount(source,weights=freq,minlength=size).astype(np.int32)
        self.symbol = (edge%vocab).astype(np.int16)
        self.weight = (freq/(self.total[source]+degree[source])).astype(np.float32)
        self.back = (degree/(self.total+degree)).astype(np.float32)

    def arrays(self):
        return (self.keys,self.slots,self.ptr,self.symbol,self.weight,self.back,self.total)

    def paths(self, y, offsets):
        paths = np.zeros((self.depth+1,len(y)),np.int32)
        active = np.arange(len(y))
        for d in range(1,self.depth+1):
            active = active[offsets[active]>=d]
            wanted = paths[d-1,active].astype(np.int64)*self.vocab+y[active-d]
            pos = mix(wanted,len(self.slots)-1)
            remaining = np.arange(len(active))
            while len(remaining):
                node = self.slots[pos]
                matches = self.keys[node]==wanted[remaining]
                paths[d,active[remaining[matches]]] = node[matches]
                again = (node!=0)&~matches
                remaining = remaining[again]
                pos = (pos[again]+1)&(len(self.slots)-1)
            active = active[paths[d,active]!=0]
        return paths

    def cpu(self, y, offsets):
        paths = self.paths(y,offsets)
        result = np.full((len(y),self.vocab),self.back[0]/self.vocab,np.float32)
        result[:,self.symbol[:self.ptr[1]]] += self.weight[:self.ptr[1]]
        for nodes in paths[1:]:
            rows = np.flatnonzero(nodes)
            n = nodes[rows]
            result[rows] *= self.back[n,None]
            length = self.ptr[n+1]-self.ptr[n]
            starts = self.ptr[n] - (length.cumsum()-length)
            edge = np.repeat(starts,length)+np.arange(length.sum())
            result[np.repeat(rows,length),self.symbol[edge]] += self.weight[edge]
        return result, self.total[paths.max(0)], (paths!=0).sum(0)
