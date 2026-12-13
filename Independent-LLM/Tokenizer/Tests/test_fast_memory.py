import unittest
from collections import Counter
import numpy as np
import torch
from ..Experiments.retrieval import Memory
from ..Experiments.fast_memory import inputs, gpu_pair
from ..Ngram_Compatibility.compact import samples, Compact
from ..Ngram_Compatibility.gpu import Resident
from ..Ngram_Compatibility.whole_patch import WholePatch, subset
from ..BPE_Baseline.codec import Codec

class CompactTests(unittest.TestCase):
    def test_hash_collisions_and_backoff(self):
        raw = np.random.default_rng(45).integers(0,10,2048,dtype=np.uint8).tobytes()
        index = Compact(*samples(raw),256)
        self.assertGreater(index.probes,1)
        text = raw[:64]+bytes(range(64))
        ref,stats = Memory(raw).lookup(text)
        p,n,d = index.cpu(*samples(text))
        np.testing.assert_allclose(p,ref,atol=2e-6)
        np.testing.assert_array_equal(stats,np.column_stack([n,d]))
        if torch.cuda.is_available():
            q,s = Resident(index)(*gpu_pair(samples(text)))
            np.testing.assert_allclose(q.cpu().numpy(),ref,atol=2e-6)
            np.testing.assert_array_equal(s[:,:2].cpu().numpy(),stats)

    def test_bpe_cap(self):
        codec = Codec([(97,98),(256,256)])
        y,offsets = inputs(b"ab"*64,codec,True)
        for i,limit in enumerate(offsets):
            size = sum(len(codec.vocab[t]) for t in y[i-limit:i])
            self.assertLessEqual(size,8)
            self.assertEqual(limit,min(2,i%16))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
    def test_whole_patch_against_brute_force(self):
        raw = (b"abcdefgh12345678"*4 + b"abcdefghabcdefgh"*4)*2
        pair = samples(raw)
        index = Compact(*pair,256)
        bank = WholePatch(index,raw,pair)
        gpu = Resident(index)
        text = raw[:64]
        _,stats = gpu(*gpu_pair(samples(text)))
        words,accept = bank.propose(stats[:,2],2,.5)
        for i in range(0,64,8):
            depth = int(stats[i,1])
            counts = Counter(raw[j:j+8] for j in range(len(raw))
                             if depth<=j%64<=56 and raw[j-depth:j]==text[i-depth:i])
            word = bytes(words[i//8].tolist())
            self.assertEqual(counts[word],max(counts.values()))
            self.assertEqual(bool(accept[i//8]),counts[word]>=2 and 2*counts[word]>=sum(counts.values()))
            altered = text[:i]+bytes(64-i)
            _,other = gpu(*gpu_pair(samples(altered)))
            self.assertEqual(stats[i].tolist(),other[i].tolist())

    def test_bypass_remaps_patches(self):
        ids = torch.arange(64)
        batch = (torch.arange(32).view(8,4),ids//8,ids%8,ids,ids[:,None].expand(-1,8),ids)
        for keep in (torch.zeros(8,dtype=torch.bool),torch.arange(8)%2==0,torch.ones(8,dtype=torch.bool)):
            hist,which,_,prev,ctx = subset(batch,keep)
            self.assertEqual(len(hist),int(keep.sum()))
            self.assertTrue(torch.equal(hist[which],batch[0][prev//8]))
            self.assertTrue(torch.equal(ctx[:,0],prev))
