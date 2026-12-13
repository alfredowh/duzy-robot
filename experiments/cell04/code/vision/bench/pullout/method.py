"""Plugin interface of the pull-out pose benchmark (plan 2026-12-12-pose-pullout-benchmark, KIT-ADR-008 am.4).

A method estimates, from the frames of one sample, the CORRECTION the gripper needs to return to the taught look pose: the tool-frame move
(dx_mm, dy_mm, dyaw_deg, optionally dz_mm) in the sign convention of code/vision/c1/geometry.py (`correction`, the C1 label). The benchmark
compares it with the sample's ground truth `gt` (same convention). A method that reports the OFFSET of the gripper from the taught pose
(`displace` convention) must negate it (and rotate dx, dy by the yaw for large yaw; for the +-6 mm / +-5 deg range the rotation is < 0.6 mm
and the benchmark treats offset = -correction).

Adding a method (3 steps):
  1. create adapters/<name>.py with a class deriving from Method (set `name`, `needs`) and the module attribute `METHOD = <the class>`;
  2. implement `setup(ctx)` (load models, fit from ctx.calibration, cheap parts) and `estimate(sample)`;
  3. run  python run_bench.py --dataset <dir> --methods <name>[,other]  (options: --opt <name>.<key>=<value>, read as ctx.options).

`estimate(sample)` gets a `SampleView` that holds ONLY what `needs` asked for (the ground truth is never in it):
    id, pose, source, state_hint (None: the benchmark does not tell the plug-in-holder state)
    cam1, cam2            BGR ndarrays (when "cam1" / "cam2" in needs)
    goal_cam1, goal_cam2  BGR ndarray of the taught pose goal frame (when "goal" in needs; for the cams in needs)
    intrinsics            {"cam1": {"K", "D", "size"}, "cam2": {...}} (when "intrinsics" in needs)
It returns a dict {"dx_mm","dy_mm","dyaw_deg"[, "dz_mm", "state", "conf"]} or None (no answer: counted as a failure in the success rate).
Raising an exception is also "no answer"; the text is stored in results.jsonl.
"""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Optional

ANSWER_KEYS = ("dx_mm", "dy_mm", "dyaw_deg")
ALL_NEEDS = {"cam1", "cam2", "goal", "intrinsics"}


@dataclass
class Context:
    """what setup() gets"""
    dataset: object = None                                  # dataset.Dataset (metadata and all samples, ground truth included: use only ctx.calibration for fitting)
    calibration: list = field(default_factory=list)          # Samples (with gt) the benchmark keeps OUT of the evaluation, for methods that fit or train
    options: dict = field(default_factory=dict)              # --opt <method>.<key>=<value> for this method (strings)
    workdir: Optional[str] = None                            # a folder the method may write caches to
    log: object = print                                      # call log("text") for lines that go into the report notes
    notes: list = field(default_factory=list)                # the method appends report notes here (e.g. "Jacobian: measured")


class Method:
    name = "unnamed"
    needs: set = set()
    baseline = False        # True: shown in the table, never the winner (e.g. the null method)
    description = ""

    def setup(self, ctx: Context) -> None:
        """called once before the first estimate()"""

    def estimate(self, sample) -> Optional[dict]:
        raise NotImplementedError


def _classes(mod):
    m = getattr(mod, "METHOD", None)
    return list(m) if isinstance(m, (list, tuple)) else ([m] if m is not None else [])


def discover(names=None):
    """-> {name: Method class} of adapters/*.py (module attribute METHOD: a class or a list of classes). `names` (list) restricts the import
    to those adapter modules and raises when one is missing; None imports all (an adapter that fails to import is skipped with a warning)."""
    import adapters
    out = {}
    mods = list(names) if names else [m.name for m in pkgutil.iter_modules(adapters.__path__)]
    for mn in mods:
        try:
            mod = importlib.import_module(f"adapters.{mn}")
        except Exception as e:  # noqa: BLE001
            if names:
                raise
            print(f"warning: adapter {mn} not loaded: {type(e).__name__}: {e}")
            continue
        for c in _classes(mod):
            out[c.name] = c
    return out
