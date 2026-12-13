"""C2 YOLOX detector (Apache-2.0, code/vision/solution/pipeline/40_train_c2_yolox) as a benchmark method, ONNX on the CPU.

Vanilla YOLOX has boxes only: the correction comes from the box features of c2_pullout.py (centres of the two plug holders, their angle
and distance, board box edges) through the affine map fitted on the TRAINING frames of the synthetic set (c2_offset.json, pullout_c2.py
fit). FULL/EMPTY from an sfp_plug box at the left holder. No answer when fewer than two holders or no board are detected.

Files, in this order: --opt c2_yolox.model=<onnx> / c2_yolox.offset=<json>, local-only/models/c2/{c2.onnx,c2_offset.json} of the worktree,
then of the main checkout. Options: model, offset, score_thr (0.3), threads.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
VISION = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(VISION, "solution", "pipeline", "40_train_c2_yolox"))

import c2_pullout as cp  # noqa: E402
import dataset as ds  # noqa: E402
from method import Method  # noqa: E402


class C2Yolox(Method):
    name = "c2_yolox"
    needs = {"cam2"}
    description = "C2 YOLOX-s boxes (holders, board) -> affine map to the correction (trained on synthetic bench-pullout-v1, ONNX, CPU)"

    def setup(self, ctx):
        o = ctx.options
        onnx = o.get("model") or ds.find_task_file("local-only/models/c2/c2.onnx")
        off = o.get("offset") or ds.find_task_file("local-only/models/c2/c2_offset.json")
        for p, what in ((onnx, "c2.onnx"), (off, "c2_offset.json")):
            if not p or not os.path.isfile(str(p)):
                raise FileNotFoundError(f"{what} not found (local-only/models/c2/ or --opt c2_yolox.model / offset)")
        self.det = cp.Detector(onnx, threads=o.get("threads"))
        self.map = cp.load_offset(off)
        self.thr = float(o.get("score_thr", self.map.get("score_thr", 0.3)))
        ctx.notes.append(f"c2_yolox model: {onnx}; offset map {off} (fitted on {self.map['n']} training frames, train MAE "
                         + ", ".join(f"{k} {v:.2f}" for k, v in self.map["train_mae"].items()) + ")")

    def estimate(self, sample):
        if sample.cam2 is None:
            return None
        dets = self.det(sample.cam2, self.thr)
        f, info = cp.features(dets)
        if f is None:
            raise ValueError(f"no features: {info}")
        a = cp.predict(self.map, f)
        a["state"] = cp.state_of(dets, info["hl"])
        a["info"] = {"h_angle_deg": float(f[4]), "h_len_px": float(f[5]), "n_dets": len(dets)}
        return a


METHOD = C2Yolox
