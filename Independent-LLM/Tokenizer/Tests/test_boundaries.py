import unittest
import numpy as np
from ..Experiments.boundaries import patch_arrays, token_arrays
from ..BPE_Baseline.codec import Codec

class BoundaryTests(unittest.TestCase):
    def test_prefix_invariance_and_budget(self):
        entropy = np.arange(256)/32
        config = dict(high=4., low=3., probabilities=[.2]*5)
        data = np.random.default_rng(44).bytes(64)
        for mode in ("fixed8", "high", "low", "random"):
            def inputs(raw):
                arrays, _ = patch_arrays(raw, mode, entropy, config, np.random.default_rng(8))
                h, w, pos, prev, y = arrays
                self.assertEqual(y.astype(np.uint8).tobytes(), raw)
                sizes = np.bincount(w[0])
                self.assertEqual(len(sizes), 8)
                self.assertTrue(np.all((sizes>=6) & (sizes<=10)))
                return np.column_stack((h[0,w[0]], pos[0], prev[0]))
            original = inputs(data)
            for i in range(64):
                other = data[:i] + bytes(x^255 for x in data[i:])
                np.testing.assert_array_equal(original[:i+1], inputs(other)[:i+1])

    def test_all_bpe_targets_scored(self):
        codec = Codec([(97,98)])
        raw = b"ab"*64
        rows = token_arrays(raw, codec)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(codec.decode(row[:,4]),raw[:64])
            self.assertTrue((row[0,:4]==4096).all())
