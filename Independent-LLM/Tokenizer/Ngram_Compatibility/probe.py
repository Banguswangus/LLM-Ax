import hashlib, time

def probe(symbols,edited,buckets=4096):
    def grams(values):
        return list(zip(values,values[1:],values[2:]))
    def key(g):
        # Length-prefix each symbol so distinct tuples have distinct serialized keys.
        parts = [v if isinstance(v,bytes) else int(v).to_bytes(4,'little') for v in g]
        return b''.join(len(p).to_bytes(4,'little') + p for p in parts)
    start = time.perf_counter_ns()
    keys = [int.from_bytes(hashlib.blake2s(key(g),digest_size=8).digest(),'little')%buckets for g in grams(symbols)]
    hash_ns = (time.perf_counter_ns()-start)/max(1,len(keys))
    table = bytearray(buckets)
    start = time.perf_counter_ns()
    checksum = sum(table[k] for k in keys)
    lookup_ns = (time.perf_counter_ns()-start)/max(1,len(keys))
    a,b = set(grams(symbols)),set(grams(edited))
    occupied = len(set(keys))
    return dict(distinct=len(a),occupied=occupied,colliding_excess=len(a)-occupied,
                jaccard_insert=len(a&b)/max(1,len(a|b)),hash_ns=hash_ns,lookup_ns=lookup_ns,
                table_bytes=buckets,checksum=checksum)
