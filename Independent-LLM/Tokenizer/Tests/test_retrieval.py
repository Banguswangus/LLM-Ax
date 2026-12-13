import unittest
import numpy as np
import torch
from ..Experiments.retrieval import Memory
from ..Experiments.playback import context_rows, route_plan, Wide

class RetrievalTests(unittest.TestCase):
    def test_unseen_bytes_and_window_resets(self):
        memory = Memory(b"abc"*40)
        raw = bytes(range(128))
        p, stats = memory.lookup(raw)
        self.assertTrue((p > 0).all())
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        np.testing.assert_array_equal(p[0],p[64])
        self.assertEqual(stats[64,1],0)
        self.assertTrue((context_rows(raw)[:,0]==256).all())

    def test_no_future_access(self):
        raw = b"abracadabra "*6
        memory = Memory(raw)
        raw = raw[:64]
        p,_ = memory.lookup(raw)
        c = context_rows(raw)
        for i in range(64):
            changed = raw[:i]+bytes(x^255 for x in raw[i:])
            np.testing.assert_array_equal(p[:i+1],memory.lookup(changed)[0][:i+1])
            np.testing.assert_array_equal(c[:,:i+1],context_rows(changed)[:,:i+1])

    def test_sparse_route_matches_dense(self):
        torch.manual_seed(1)
        model = Wide().eval()
        y = torch.arange(64)
        batch = (torch.randint(257,(8,4)),y//8,y%8,y,torch.randint(257,(64,8)),y)
        features = (y//8%2).float()[:,None]
        keep,args = route_plan([batch],features)[0]
        self.assertEqual(len(args[0]),4)
        torch.testing.assert_close(model(*args),model(*batch[:-1])[keep],atol=1e-5,rtol=1e-5)
