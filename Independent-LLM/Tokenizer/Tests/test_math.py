import unittest, random
import numpy as np
from ..BPE_Baseline.codec import Codec,train,counts,replace,chunks
from ..Error_Correction.hamming import Hamming, distance
from ..Entropy_Patching.patch import patch
from ..Binary_Encoding.groups import encode,decode
from ..Quantized_Latents.vq import pack,unpack
from collections import Counter

class MathTests(unittest.TestCase):
    def test_bpe_training_oracle(self):
        corpus=[b'ababa ababa !!!',b'aaaa bbaba\0',bytes(range(256))]
        seqs=[tuple(w) for d in corpus for w in chunks(d)]
        ref=[]
        for _ in range(84):
            c=Counter()
            for seq in seqs:
                c.update(counts(seq))
            if not c:
                break
            p=min(c,key=lambda p:(-c[p],p))
            seqs=[replace(s,p,256+len(ref)) for s in seqs]
            ref.append(p)
        self.assertEqual(train(corpus,340),ref)
        codec=Codec(ref)
        for raw in corpus+[b'',random.Random(3).randbytes(505)]:
            self.assertEqual(codec.decode(codec.encode(raw)),raw)
    def test_channel(self):
        for k in (4,15):
            h=Hamming(k)
            ids=np.arange(2**k)
            words=h.encode(ids)
            self.assertFalse(((words@h.H.T)%2).any())
            self.assertTrue(np.array_equal(h.hard(words),ids))
            for bit in range(h.n):
                noisy=words.copy()
                noisy[:,bit]^=1
                self.assertTrue((distance(noisy,words)==1).all())
                self.assertTrue(np.array_equal(h.hard(noisy),ids))
            self.assertTrue(np.array_equal(h.soft(words[:8].astype(float)*8-4),ids[:8]))
    def test_boundaries(self):
        centers=np.zeros((128,4),dtype=np.uint8)
        for n in range(20):
            raw=random.Random(n).randbytes(n)
            for width in (1,4,8,12,16):
                ids,length=encode(raw,width)
                self.assertEqual(decode(ids,width,length),raw)
            self.assertEqual(b''.join(patch(raw,np.ones(256)*5)),raw)
            self.assertEqual(unpack(pack(raw,centers),centers),raw)
