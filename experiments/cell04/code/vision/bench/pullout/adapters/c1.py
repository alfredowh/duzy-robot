"""C1 offset regressor (code/vision/c1/train_c1.py, ResNet-18 on the cam2 crop) as a benchmark method, ONNX on the CPU.

The model answers the correction directly (dx, dy, dz mm, dyaw deg, the c1/geometry.py convention) plus a log-variance (conf =
exp(-exp(0.5 * logvar))) and, when trained with the state head, P(FULL) of the plug in its holder. Preprocessing is c1/preprocess.py
(bottom half cut, 224 x 224, RGB [0,1]); stage = grasp (the approach1 look pose).

Model file, in this order: --opt c1.model=<path>, local-only/models/c1/c1.onnx of the worktree, then of the main checkout.
Options: model, threads (onnxruntime intra-op threads), stage (grasp).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
VISION = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(VISION, "c1"))

import dataset as ds  # noqa: E402
from method import Method  # noqa: E402
import preprocess as pp  # noqa: E402

STAGES = ("grasp", "pre_insert")


class C1(Method):
    name = "c1"
    needs = {"cam2"}
    description = "C1 ResNet-18 offset regressor on the cam2 crop (trained on synthetic bench-pullout-v1, ONNX, CPU)"

    def setup(self, ctx):
        import onnxruntime as ort
        o = ctx.options
        path = o.get("model") or ds.find_task_file("local-only/models/c1/c1.onnx")
        if not path or not os.path.isfile(str(path)):
            raise FileNotFoundError("c1.onnx not found (local-only/models/c1/c1.onnx or --opt c1.model=...)")
        so = ort.SessionOptions()
        if o.get("threads"):
            so.intra_op_num_threads = int(o["threads"])
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.outs = [x.name for x in self.sess.get_outputs()]
        self.stage = pp.stage_onehot(o.get("stage", "grasp"), STAGES)
        ctx.notes.append(f"c1 model: {path} (outputs {self.outs})")

    def estimate(self, sample):
        if sample.cam2 is None:
            return None
        x = pp.to_input(pp.crop_cam2_u8(sample.cam2))
        r = self.sess.run(None, {"image": x, "stage": self.stage})
        o = np.asarray(r[0]).reshape(-1)
        sigma = float(np.exp(0.5 * o[4]))
        a = {"dx_mm": float(o[0]), "dy_mm": float(o[1]), "dz_mm": float(o[2]), "dyaw_deg": float(o[3]), "conf": float(np.exp(-sigma))}
        info = {"sigma": sigma}
        if "state" in self.outs:
            p = float(np.asarray(r[self.outs.index("state")]).reshape(-1)[0])
            a["state"] = "FULL" if p > 0.5 else "EMPTY"
            info["p_full"] = p
        a["info"] = info
        return a


METHOD = C1
