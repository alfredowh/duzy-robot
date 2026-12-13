"""Running estimate of where the plug really sits relative to the taught grasp (KIT-ADR-008 am.6 item 4).

The prior is an exponentially weighted mean and variance of the TOTAL applied correction (tool-frame delta from the taught approach1, measured
from the real tcp poses: correction(taught tcp, tcp at the successful grasp)) of SUCCESSFUL rounds only. Failed rounds go to the failure
log (failures.jsonl), never into the prior.

    p = Prior.load(path)             # local-only/vision/adaptive/prior.json by default; a missing file is the empty prior
    p.start_correction()             # the first estimate of the next round, before the camera look
    p.update_success(total, info)    # after a successful round; then p.save()
    record_failure(path, info)       # after a failed round

Update with weight a (ALPHA = 0.3): d = x - mean; mean += a * d; var = (1 - a) * (var + a * d^2) (West 1979, per axis).
Confidence = n / (n + N_HALF) (N_HALF = 3: 0.25 after one round, 0.5 after three, 0.77 after ten). The start correction is the mean
shrunk by the confidence, so one lucky round does not move the arm the full way; it is cut to the total clamp of correct.py.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import pathlib

KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")
ALPHA = 0.3
N_HALF = 3.0


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


class Prior:
    def __init__(self, data=None, path=None):
        d = data or {}
        self.path = pathlib.Path(path) if path else None
        self.n = int(d.get("n_success", 0))
        self.mean = {k: float(d.get("mean", {}).get(k, 0.0)) for k in KEYS}
        self.var = {k: float(d.get("var", {}).get(k, 0.0)) for k in KEYS}
        self.alpha = float(d.get("alpha", ALPHA))
        self.updated = d.get("updated")
        self.last = d.get("last")

    @classmethod
    def load(cls, path):
        p = pathlib.Path(path)
        return cls(json.loads(p.read_text()) if p.is_file() else None, p)

    @property
    def confidence(self):
        return self.n / (self.n + N_HALF)

    @property
    def std(self):
        return {k: math.sqrt(max(0.0, v)) for k, v in self.var.items()}

    def start_correction(self):
        """the prior correction for the next round (mean x confidence; zero when empty)"""
        c = self.confidence
        return {k: self.mean[k] * c for k in KEYS}

    def update_success(self, total, info=None):
        x = {k: float(total.get(k, 0.0)) for k in KEYS}
        if not all(math.isfinite(v) for v in x.values()):
            raise ValueError(f"non-finite correction {x}")
        if self.n == 0:
            self.mean, self.var = dict(x), {k: 0.0 for k in KEYS}
        else:
            a = self.alpha
            for k in KEYS:
                d = x[k] - self.mean[k]
                self.mean[k] += a * d
                self.var[k] = (1 - a) * (self.var[k] + a * d * d)
        self.n += 1
        self.updated = _now()
        self.last = {"total": x, **({"info": info} if info else {})}
        return self

    def to_dict(self):
        return {"n_success": self.n, "alpha": self.alpha, "mean": self.mean, "var": self.var, "std": self.std,
                "confidence": self.confidence, "start_correction": self.start_correction(), "updated": self.updated, "last": self.last,
                "convention": "tool-frame delta (mm, deg) from the taught approach1 to the pose of the successful grasp"}

    def save(self, path=None):
        p = pathlib.Path(path or self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        os.replace(tmp, p)
        return p

    def summary(self):
        m, s = self.mean, self.std
        return (f"prior n={self.n} conf {self.confidence:.2f} mean ({m['dx_mm']:+.2f}, {m['dy_mm']:+.2f}, {m['dz_mm']:+.2f}) mm "
                f"yaw {m['dyaw_deg']:+.2f} deg, std ({s['dx_mm']:.2f}, {s['dy_mm']:.2f}, {s['dz_mm']:.2f}) mm {s['dyaw_deg']:.2f} deg")


def record_failure(path, info):
    """append one JSON line to the failure log (the prior is NOT touched)"""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps({"t": _now(), **info}, default=str) + "\n")
    return p
