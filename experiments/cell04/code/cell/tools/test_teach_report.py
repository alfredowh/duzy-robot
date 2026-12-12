"""Hardware-free test of teach_report.py on a synthetic teach run."""
import json
import math
import pathlib
import tempfile
import unittest

import teach_report as tr

PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc0f01f00050001ff"
                    "89993d1d0000000049454e44ae426082")


def make_run(root, force=True):
    run = pathlib.Path(root) / "run1"
    (run / "frames").mkdir(parents=True)
    samples = []
    for i in range(101):
        t = i * 0.1
        samples.append({"t_s": t, "position": [0.01 * i, -0.5, 0.3, 0, 0.1 * math.sin(t), 0],
                        "tcp_pose": [0.3 + 0.001 * i, 0.0, 0.2 - 0.0005 * i, 0, 0, 0, 1],
                        "gripper_width_m": 0.08 if t < 5 else 0.02,
                        "wrench": [3.0, 4.0, 0.0, 0, 0, 0] if force else [None] * 6})
    pose = lambda n, t, k: {"kind": "pose", "name": n, "t_s": t, "joints": samples[int(t * 10)]["position"],
                            "tcp_pose": samples[int(t * 10)]["tcp_pose"], "frame_seq": k}
    items = [pose("home", 0.0, 1), pose("pre_insert", 4.0, 2), {"kind": "gripper", "op": "close", "t_s": 5.0, "asked_width_m": 0.02,
             "measured_width_m": 0.021, "tcp_pose": samples[50]["tcp_pose"], "frame_seq": 3}, pose("insert", 9.0, 4)]
    frames = []
    for k, lab in enumerate(["home", "pre_insert", "grip_close", "insert"], 1):
        files = {}
        for cam in ("cam1", "cam2"):
            if (k, cam) == (4, "cam2"):
                continue
            rel = f"frames/{k:02d}_{lab}_{cam}.png"
            (run / rel).write_bytes(PNG)
            files[cam] = rel
        frames.append({"seq": k, "label": lab, "files": files, "errors": {}})
    (run / "trajectory.json").write_text(json.dumps({"meta": {"run_id": "r1"}, "samples": samples}))
    (run / "key_poses.json").write_text(json.dumps({"run_id": "r1", "items": items, "frames": frames}))
    return run


class TeachReportTest(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            run = make_run(d)
            out, stages = tr.make_report(run)
            self.assertEqual([s["name"] for s in stages], ["home -> pre_insert", "pre_insert -> insert"])
            s0, s1 = stages
            self.assertEqual((s0["move"], s1["move"]), ("move_j", "move_l"))
            self.assertAlmostEqual(s0["duration_s"], 4.0)
            self.assertEqual(s0["grip"], [])
            self.assertEqual(len(s1["grip"]), 1)
            self.assertGreater(s0["path_mm"], 0)
            self.assertAlmostEqual(s0["path_mm"], s0["straight_mm"], delta=1.0)
            self.assertAlmostEqual(s0["max_tcp_mm_s"], math.hypot(10, 5), delta=0.5)
            for f in ("report.html", "stages.md", "path3d.png", "projections.png", "joints.png", "gripper.png", "force.png"):
                self.assertTrue((out / f).stat().st_size > 0, f)
            h = (out / "report.html").read_text()
            self.assertIn("home -&gt; pre_insert", h)
            self.assertIn("../frames/04_insert_cam1.png", h)
            self.assertIn("no image", h)
            md = (out / "stages.md").read_text()
            self.assertIn("BB notes", md)
            self.assertIn("risks", md)
            self.assertEqual(md.count("\n|"), 4)  # header, separator, 2 rows
            self.assertEqual(sorted(p.name for p in run.iterdir()), ["frames", "key_poses.json", "report", "trajectory.json"])

    def test_no_force(self):
        with tempfile.TemporaryDirectory() as d:
            out, _ = tr.make_report(make_run(d, force=False))
            self.assertFalse((out / "force.png").exists())

    def test_is_lin(self):
        self.assertTrue(tr.is_lin("insert") and tr.is_lin("pull_out") and tr.is_lin("lin_x"))
        self.assertFalse(tr.is_lin("pre_insert"))

    def test_cli_rejects_other_folder(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(tr.main(["x", d]), 2)


if __name__ == "__main__":
    unittest.main()
