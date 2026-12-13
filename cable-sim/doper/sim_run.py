"""Run insert_plugs.py with DOPER as the overhead RGB pose estimator.

Run from cable-sim with the Isaac Sim Python. All insert_plugs.py arguments pass through:
    ~/isaacsim/python.sh doper/sim_run.py --vision /tmp/doper-run [--board X Y YAW] [--servo]

This replaces only vision_run.Vision.observe. The overhead RGB image and the 3 x 4
projection go to doper/infer_cli.py in the DOPER environment (a separate process).
Its plug, holder, pick and pull targets go to the controller. The CAD templates of
parked_pose.py are still built, but only for the scoring that insert_plugs.py prints.
No simulator pose goes into the DOPER inference.
"""
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DOPER = Path(__file__).resolve().parent
SIM = DOPER.parent
sys.path.insert(0, str(SIM))
PYTHON = os.environ.get("DOPER_PYTHON", str(DOPER / ".venv/bin/python"))

def observe(self, label):
    rgb = self.camera.overhead(self.P)
    folder = Path(self.folder).resolve()  # The inference process runs in doper/.
    image = folder / (label + ".png")
    import cv2
    if not cv2.imwrite(str(image), rgb[:, :, ::-1]):
        raise RuntimeError("Cannot save the RGB observation.")
    projection = folder / (label + "_projection.json")
    projection.write_text(json.dumps({"projection": np.asarray(self.P).tolist()}))
    out = folder / (label + ".json")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD")}
    result = subprocess.run([PYTHON, str(DOPER / "infer_cli.py"), "--label", label, "--image", str(image),
                             "--projection", str(projection), "--out", str(out)],
                            cwd=DOPER, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"DOPER inference failed: {result.stderr[-2000:]}")
    data = json.loads(out.read_text())
    if "error" in data:
        raise RuntimeError(f"DOPER rejected the frame: {data['error']}")
    print(f"{label} DOPER: score {data['detection_score']:.3f}, reprojection "
          f"{data['reproj_error_px']:.2f} px, {data['keypoints_used']} keypoints, "
          f"inference {data['inference_s']*1e3:.0f} ms", flush=True)
    return SimpleNamespace(**{k: np.array(data[k]) for k in ("holder", "plug", "pick", "pull")},
                           scores=tuple(data["scores"]))


# insert_plugs.py imports vision_run only after SimulationApp starts. Patch it then.
import builtins  # noqa: E402

_import = builtins.__import__


def _patched_import(name, *args, **kwargs):
    module = _import(name, *args, **kwargs)
    if name == "vision_run" and getattr(module.Vision, "observe", None) is not observe:
        module.Vision.observe = observe
        print("vision_run.Vision.observe: DOPER", flush=True)
    return module


builtins.__import__ = _patched_import
sys.argv = [str(SIM / "insert_plugs.py")] + sys.argv[1:]
os.chdir(SIM)
runpy.run_path(str(SIM / "insert_plugs.py"), run_name="__main__")
