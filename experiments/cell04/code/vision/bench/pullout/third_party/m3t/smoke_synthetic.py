"""Smoke test of the built tracker: Kosma's synthetic sequence of the SFP plug mesh, run through adapters/m3t.py Runner, then his evaluate_poses.
    python smoke_synthetic.py --ssh vision-servo-l40s [--frames 40] [--tilt 30]   (needs trimesh, cv2, scipy; team-export from fetch_team_code.sh)"""
import argparse
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "adapters"))
sys.path.insert(0, str(HERE.parent.parent))
import m3t  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ssh")
ap.add_argument("--frames", type=int, default=40)
ap.add_argument("--tilt", type=float, default=30.0)
ap.add_argument("--z", type=float, default=0.16)
ap.add_argument("--f", type=float, default=427.0)
a = ap.parse_args()
tools = m3t.TASK / "local-only" / "team-export" / "m3t" / "perception" / "m3t_app" / "tools"
d = pathlib.Path(tempfile.mkdtemp(prefix="m3t_smoke_"))
mesh = d / "mesh"
mesh.mkdir()
m3t.write_body(mesh, m3t.DEFAULT_MESH)
subprocess.run([sys.executable, str(tools / "make_synthetic_sequence.py"), "--body-dir", str(mesh), "--body", m3t.BODY, "--out", str(d / "synth"),
                "--frames", str(a.frames), "--z", str(a.z), "--f", str(a.f), "--tilt-deg", str(a.tilt), "--body-bgr", "175,172,168"], check=True)
text, log = m3t.Runner(ssh=a.ssh).run(d / "synth")
print(log[-300:])
subprocess.run([sys.executable, str(tools / "evaluate_poses.py"), str(d / "synth" / "gt_poses.csv"), str(d / "synth" / "out" / "poses.csv")], check=True)
print("folder", d)
