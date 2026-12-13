"""Check the exact crop, pairing, inference and legacy model selection."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from correction_model import network, preprocess
from predict_correction import Predictor
from relative_servo import checkpoint_kind


class V5(unittest.TestCase):
    def test_native_crop(self):
        frame = np.random.default_rng(42).integers(256,size=(768,1024,3),dtype=np.uint8)
        wrist = frame[152:408,384:640]
        expected = preprocess(frame[200:392,416:608],paired=True)
        for img in (frame,wrist):
            np.testing.assert_array_equal(preprocess(img,paired=True),expected)
        with TemporaryDirectory() as folder:
            weights = Path(folder)
            torch.save(network("relative192").state_dict(),weights/"SC_relative192.pt")
            (weights/"SC_relative256.pt").touch()
            (weights/"SFP_jitter256.pt").touch()
            self.assertEqual(checkpoint_kind(weights,"SFP"),"jitter256")
            kind = checkpoint_kind(weights,"SC")
            self.assertEqual(kind,"relative192")
            model = Predictor("SC",kind,weights)
            action = model(frame)
            self.assertEqual(action.shape,(6,))
            changed = wrist.copy()
            changed[:,:24] = 255
            np.testing.assert_array_equal(model(changed),action)


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
