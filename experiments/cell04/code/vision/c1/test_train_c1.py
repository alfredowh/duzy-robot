"""CPU smoke test of train_c1.py / preprocess.py: synthetic dataset, 2 epochs, random init, ONNX export + check. Skipped when torch or
onnxruntime is absent. Run: ~/venvs/ml/bin/python -m unittest discover -s code/vision/c1 -t code/vision/c1"""
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preprocess as pp  # noqa: E402

try:
    import torch  # noqa: F401
    import onnxruntime  # noqa: F401
    import cv2
    HAVE = True
except ImportError:
    HAVE = False


def make_dataset(root, n=24, stage="grasp"):
    import cv2
    rng = np.random.RandomState(0)
    d = pathlib.Path(root) / f"c1-{stage}-test"
    (d / "images").mkdir(parents=True)
    with open(d / "labels.jsonl", "w") as fh:
        for i in range(n):
            img = (rng.rand(96, 128, 3) * 255).astype(np.uint8)
            cv2.imwrite(str(d / "images" / f"{i:04d}_cam2.jpg"), img)
            lab = {"dx_mm": float(rng.uniform(-6, 6)), "dy_mm": float(rng.uniform(-6, 6)), "dz_mm": float(rng.uniform(-3, 3)), "dyaw_deg": float(rng.uniform(-5, 5))}
            fh.write(json.dumps({"i": i, "stage": stage, "cam2": f"images/{i:04d}_cam2.jpg", "label": lab}) + "\n")
    (d / "meta.json").write_text(json.dumps({"bounds": {"xy_mm": 6.0, "z_mm": 3.0, "yaw_deg": 5.0}}))
    return d


class Pre(unittest.TestCase):
    @unittest.skipUnless(HAVE, "needs cv2")
    def test_shapes(self):
        import cv2
        img = np.zeros((1536, 2048, 3), np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        u8 = pp.crop_cam2_u8(pp.decode_jpeg(buf.tobytes()))
        self.assertEqual(u8.shape, (224, 224, 3))
        self.assertEqual(pp.to_input(u8).shape, (1, 3, 224, 224))
        self.assertEqual(pp.stage_onehot("pre_insert", ("grasp", "pre_insert")).tolist(), [[0.0, 1.0]])

    @unittest.skipUnless(HAVE, "needs cv2")
    def test_bottom_is_cut(self):
        img = np.zeros((100, 100, 3), np.uint8)
        img[60:] = 255  # bottom half bright (gripper), top dark
        self.assertEqual(int(pp.crop_cam2_u8(img).max()), 0)


@unittest.skipUnless(HAVE, "torch / onnxruntime / cv2 not installed")
class Smoke(unittest.TestCase):
    def test_train_export(self):
        import train_c1 as t
        tmp = tempfile.mkdtemp()
        d1 = make_dataset(tmp, 24, "grasp")
        rows = t.load_rows([d1])
        self.assertEqual(t.scales_from(rows), [6.0, 6.0, 3.0, 5.0])
        tr, va = t.split(len(rows))
        self.assertEqual(len(tr) + len(va), 24)
        self.assertFalse(set(tr) & set(va))
        model, scales, val, final = t.train(rows, pathlib.Path(tmp) / "out", epochs=2, batch=8, pretrained=False, device="cpu", log=lambda *_: None)
        self.assertEqual(set(final["mae"]), set(t.KEYS))
        self.assertTrue(t.export_onnx(model, scales, val, pathlib.Path(tmp) / "out", log=lambda *_: None))
        side = json.loads((pathlib.Path(tmp) / "out" / "c1.json").read_text())
        self.assertEqual(side["stages"], ["grasp", "pre_insert"])

    def test_photometric_keeps_geometry(self):
        import torch
        import train_c1 as t
        x = torch.rand(2, 3, 16, 16)
        y = t.photometric(x, torch.Generator().manual_seed(0))
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(float(y.min()) >= 0 and float(y.max()) <= 1)
        # a one-pixel-wide vertical marker stays in its column (no shift / flip)
        z = torch.zeros(1, 3, 16, 16)
        z[:, :, :, 3] = 1.0
        self.assertEqual(int(t.photometric(z, torch.Generator().manual_seed(1)).mean((1, 2))[0, 0] > 0), 1)
        col = t.photometric(z, torch.Generator().manual_seed(1)).mean((0, 1, 2))
        self.assertEqual(int(col.argmax()), 3)


if __name__ == "__main__":
    unittest.main()
