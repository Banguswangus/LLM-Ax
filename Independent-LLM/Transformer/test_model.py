import unittest
import torch
from .train import CFG,shift
from .model import Ax,Config
from .memory import pair

class TransformerTests(unittest.TestCase):
    def test_causal_logits(self):
        torch.manual_seed(93)
        cfg = Config(vocab=64,context=16,width=32,heads=4,kv_heads=2,ff=64,layers=2)
        model = Ax(cfg).eval()
        x = torch.randint(64,(2,16))
        z = model(x)
        self.assertEqual(tuple(z.shape),(2,16,64))
        x[:,7:] = (x[:,7:]+1)%64
        torch.testing.assert_close(z[:,:7],model(x)[:,:7])
        with self.assertRaises(ValueError):
            model(torch.zeros((1,17),dtype=torch.long))

    def test_shift(self):
        y = torch.tensor([[1,2,3],[4,5,-100]])
        self.assertEqual(shift(y).tolist(),[[4096,1,2],[4096,4,5]])

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
    def test_retrieval_offsets(self):
        y = torch.ones((2,CFG.context),device="cuda",dtype=torch.long)
        ids,offsets = pair(y)
        self.assertEqual(offsets.tolist(),list(range(CFG.context))*2)
        self.assertTrue(torch.equal(ids.long(),y.flatten()))
