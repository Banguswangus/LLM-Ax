"""Byte BPE. Freeze whitespace boundaries identically in fit and transform."""
from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
import re

def chunks(data):
    return re.findall(rb'\s+|[^\s]+', data)

def replace(seq, pair, new):
    out = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)

def counts(seq):
    return Counter(zip(seq, seq[1:]))

def train(records, size):
    weights = Counter(word for data in records for word in chunks(data))
    seqs = {w: tuple(w) for w in weights}
    owners = defaultdict(set)
    total = Counter()
    for w, seq in seqs.items():
        for p, n in counts(seq).items():
            owners[p].add(w)
            total[p] += weights[w] * n
    heap = [(-n, p) for p,n in total.items()]
    heapify(heap)
    merges = []
    while heap and len(merges) + 256 < size:
        neg, pair = heappop(heap)
        if -neg != total[pair] or neg == 0:
            continue
        touched = set()
        for w in list(owners[pair]):
            old = seqs[w]
            new = replace(old, pair, 256 + len(merges))
            before, after = counts(old), counts(new)
            for p in before.keys() | after.keys():
                delta = after[p] - before[p]
                if delta:
                    total[p] += weights[w] * delta
                    touched.add(p)
                if after[p]:
                    owners[p].add(w)
                else:
                    owners[p].discard(w)
            seqs[w] = new
        merges.append(pair)
        for p in touched:
            if total[p]:
                heappush(heap, (-total[p],p))
    return merges

class Codec:
    def __init__(self, merges):
        self.rank = {tuple(p): i+256 for i,p in enumerate(merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a,b in merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])

    def encode(self, data):
        result = []
        for word in chunks(data):
            seq = tuple(word)
            while len(seq) > 1:
                pair = min(zip(seq,seq[1:]), key=lambda p: self.rank.get(p, float('inf')))
                if pair not in self.rank:
                    break
                seq = replace(seq,pair,self.rank[pair])
            result.extend(seq)
        return result

    def decode(self, ids):
        return b''.join(self.vocab[t] for t in ids)
