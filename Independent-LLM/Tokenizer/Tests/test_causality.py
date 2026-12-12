import unittest
import numpy as np
from ..Experiments.patch_lm import features
from ..Binary_Encoding.wire import serialize,deserialize

class Controls(unittest.TestCase):
    def test_suffix_cannot_change_features_predicting_current_byte(self):
        data=b'The first byte of a patch needs a causal predictor.'
        entropy=np.arange(256)%7
        centers=np.arange(512).astype(np.uint8).reshape(128,4)
        for mode in ['byte','fixed','fixed8','entropy','vq']:
            history,which,pos,prev,_=features(data,mode,entropy,centers)
            for i in range(len(data)):
                alt=data[:i]+bytes([data[i]^255])+b'different suffix'
                h,w,p,v,_=features(alt,mode,entropy,centers)
                self.assertEqual((pos[i],prev[i]),(p[i],v[i]))
                np.testing.assert_array_equal(history[which[i]],h[w[i]])
    def test_frame(self):
        for width in range(1,17):
            for values in ([],[0],[0,2**width-1,0]):
                blob=serialize(values,width)
                self.assertEqual(values,deserialize(blob,width))
                with self.assertRaises(ValueError):
                    deserialize(blob[:-1],width)
