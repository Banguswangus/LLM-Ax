import numpy as np

def fit_entropy(docs):
    counts = np.ones(65536,dtype=np.float64)
    for doc in docs:
        a = np.frombuffer(doc,dtype=np.uint8).astype(np.int32)
        counts += np.bincount(256*a[:-1]+a[1:],minlength=65536)
    probs = counts.reshape(256,256)
    probs /= probs.sum(1,keepdims=True)
    return -(probs*np.log2(probs)).sum(1)

def patch(data,entropy=None,width=4,threshold=4.5,maximum=12):
    if entropy is None:
        return [data[i:i+width] for i in range(0,len(data),width)]
    start = 0
    out = []
    for i in range(1,len(data)):
        age = i-start
        if age >= maximum or (age >= 2 and entropy[data[i-1]] >= threshold):
            out.append(data[start:i])
            start = i
    if start < len(data):
        out.append(data[start:])
    return out
