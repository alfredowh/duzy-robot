"""Baseline: always answers a zero correction ("do nothing"). Its score on a dataset is the size of the offsets in it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from method import Method  # noqa: E402


class Null(Method):
    name = "null"
    needs = set()
    baseline = True
    description = "always answers 0 (what doing nothing scores)"

    def estimate(self, sample):
        return {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0, "conf": 1.0}


METHOD = Null
