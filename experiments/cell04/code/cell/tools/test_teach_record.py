"""Hardware-free tests of teach_record.py with a fake Cell."""
import argparse
import json
import pathlib
import tempfile
import time
import unittest

import run_record
import teach_record as tr

START = [0.3, -0.5, 0.8, 0.1, 0.9, 0.2]


class FakeCell:
    def __init__(self, mode="ready", position=None, fail_freedrive_on=False):
        self.mode = mode
        self.position = list(position or START)
        self.calls = []
        self.t0 = time.monotonic()
        self.width = 0.1
        self.fail_freedrive_on = fail_freedrive_on

    def state(self):
        x = 0.4 + 0.01 * (time.monotonic() - self.t0)
        return {"position": self.position, "velocity": [0.0] * 6, "tcp_pose": [x, 0.1, 0.3, 0, 0, 0, 1], "effort": [0.1] * 6,
                "extras": {f"estimated_tcp_wrench_{i}": float(i) for i in range(6)}, "mode": self.mode, "moving": False, "age_s": 0.01,
                "stamp": 1.0}

    def gripper_state(self):
        return {"width": self.width, "grip_detected": False}

    def record_start(self, task):
        self.calls.append("record_start")
        return "ep-1"

    def record_stop(self, keep=True, outcome=None, score=None):
        self.calls.append(f"record_stop keep={keep} outcome={outcome}")
        return "stopped ep-1"

    def freedrive(self, on):
        self.calls.append(f"freedrive {on}")
        if on and self.fail_freedrive_on:
            raise RuntimeError("error 37")
        return "ok"

    def gripper_open(self):
        self.calls.append("gripper_open")
        self.width = 0.109
        return "opened"

    def gripper_close(self):
        self.calls.append("gripper_close")
        self.width = 0.001
        return "closed (holding)"

    def gripper_move(self, width, force):
        self.calls.append(f"gripper_move {width:.4f} {force:g}")
        self.width = width - 0.005
        return {"width": self.width}

    def image(self, camera):
        self.calls.append(f"image {camera}")
        time.sleep(0.02)
        return b"\xff\xd8JPEG-" + camera.encode()


def make_args(**kw):
    d = dict(name="t", host="h", port=1, frame_every=0.0, cmdline="teach_record.py --name t")
    d.update(kw)
    return argparse.Namespace(**d)


def scripted(lines):
    it = iter(lines)

    def ask(prompt=""):
        time.sleep(0.03)
        v = next(it)
        if isinstance(v, BaseException):
            raise v
        return v

    return ask


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.run_dir = self.dir / "2026-12-12-01-teach-t"
        self.runs_md = self.dir / "RUNS.md"
        self.logs = []

    def tearDown(self):
        self.tmp.cleanup()

    def go(self, cell, lines, **kw):
        return tr.run(cell, make_args(**kw), self.run_dir, self.runs_md, ask=scripted(["go"] + lines), log=self.logs.append)


class ParseTests(unittest.TestCase):
    def test_commands(self):
        self.assertEqual(tr.parse_command("above_A"), ("pose", "above_A"))
        self.assertEqual(tr.parse_command(""), ("pose", None))
        self.assertEqual(tr.parse_command("o"), ("open",))
        self.assertEqual(tr.parse_command("c"), ("close",))
        self.assertEqual(tr.parse_command("g 30"), ("move", 0.03, 20.0))
        self.assertEqual(tr.parse_command("g 30 40"), ("move", 0.03, 40.0))
        self.assertEqual(tr.parse_command("u"), ("undo",))
        self.assertEqual(tr.parse_command("q"), ("quit",))
        for bad in ("g", "g x", "g 500", "g 30 1", "two words", "bad/name"):
            self.assertEqual(tr.parse_command(bad)[0], "error", bad)


class RunTests(Env):
    def test_marks_gripper_frames_files(self):
        cell = FakeCell()
        rc = self.go(cell, ["above_A", "o", "", "g 30 25", "c", "u", "pull_out", "q"])
        self.assertEqual(rc, 0)
        poses = json.loads((self.run_dir / "key_poses.json").read_text())
        names = [(i["kind"], i.get("name") or i["op"]) for i in poses["items"]]
        self.assertEqual(names, [("pose", "above_A"), ("gripper", "open"), ("pose", "mark_01"), ("gripper", "move"), ("pose", "pull_out")])
        move = poses["items"][3]
        self.assertAlmostEqual(move["asked_width_m"], 0.030)  # no offset added
        self.assertEqual(move["asked_force_n"], 25.0)
        self.assertAlmostEqual(move["measured_width_m"], 0.025)
        self.assertIsNotNone(move["joints"])
        self.assertIn("wall_iso", poses["items"][0])
        self.assertIn("gripper_move 0.0300 25", cell.calls)
        order = [c for c in cell.calls if c.startswith(("freedrive", "record"))]
        self.assertEqual(order[:2], ["record_start", "freedrive True"])
        self.assertLess(order.index("freedrive False"), order.index("record_stop keep=True outcome=success"))
        labels = [f["label"] for f in poses["frames"]]
        self.assertEqual(labels[0], "start")
        self.assertEqual(labels[-1], "end")
        self.assertEqual(len(poses["frames"]), 2 + 6)  # start, end, 6 marks/events (the undone one keeps its frame)
        for f in poses["frames"]:
            self.assertEqual(sorted(f["files"]), ["cam1", "cam2"])
            for rel in f["files"].values():
                self.assertTrue((self.run_dir / rel).read_bytes().startswith(b"\xff\xd8"))
        self.assertTrue(all("frame_seq" in i for i in poses["items"]))
        self.assertRegex(poses["frames"][1]["files"]["cam1"], r"^frames/02_above_A_t\d{7}ms_cam1\.jpg$")
        traj = json.loads((self.run_dir / "trajectory.json").read_text())
        self.assertGreater(len(traj["samples"]), 3)
        self.assertEqual(traj["meta"]["episode"], "ep-1")
        self.assertIn("wall_iso", traj["samples"][0])
        self.assertEqual(len(traj["samples"][0]["wrench"]), 6)
        self.assertTrue((self.run_dir / "trajectory.csv").read_text().startswith("t_s,t_wall,t_wall_iso,pos1_rad"))
        self.assertIn("2026-12-12-01-teach-t", self.runs_md.read_text())
        readme = (self.run_dir / "README.md").read_text()
        for needle in ("Command line", "Operator", "Start / end", "replay.py", "--dry-run", "Frames:"):
            self.assertIn(needle, readme)
        self.assertTrue(any("--dry-run" in l for l in self.logs))

    def test_manifest_and_code_copy(self):
        self.go(FakeCell(), ["a", "q"])
        code = self.run_dir / "code"
        for f in ("teach_record.py", "run_record.py", "joint_jog_log.py", "VERSION.txt"):
            self.assertTrue((code / f).exists(), f)
        self.assertEqual((code / "teach_record.py").read_bytes(), (run_record.HERE / "teach_record.py").read_bytes())
        version = (code / "VERSION.txt").read_text()
        for key in ("git_sha:", "dirty:", "cell_api:", "git status --porcelain"):
            self.assertIn(key, version)
        manifest = json.loads((self.run_dir / "manifest.json").read_text())
        listed = {e["file"]: e for e in manifest["files"]}
        on_disk = {p.relative_to(self.run_dir).as_posix() for p in self.run_dir.rglob("*") if p.is_file()} - {"manifest.json"}
        self.assertEqual(set(listed), on_disk)
        for rel, e in listed.items():
            p = self.run_dir / rel
            self.assertEqual(e["bytes"], p.stat().st_size)
            self.assertEqual(e["sha256"], run_record.sha256_of(p))
        self.assertIn("README.md", listed)
        self.assertIn("trajectory.csv", listed)

    def test_freedrive_off_in_finally_on_exception(self):
        cell = FakeCell()
        rc = self.go(cell, ["a", RuntimeError("boom")])
        self.assertEqual(rc, 1)
        self.assertIn("freedrive False", cell.calls)
        self.assertLess(cell.calls.index("freedrive False"), [i for i, c in enumerate(cell.calls) if c.startswith("record_stop")][0])
        self.assertIn("record_stop keep=True outcome=failure", cell.calls)
        self.assertTrue((self.run_dir / "key_poses.json").exists())
        self.assertTrue((self.run_dir / "manifest.json").exists())
        self.assertIn("ABORTED", self.runs_md.read_text())

    def test_ctrl_c(self):
        cell = FakeCell()
        rc = self.go(cell, [KeyboardInterrupt()])
        self.assertEqual(rc, 130)
        self.assertIn("freedrive False", cell.calls)
        self.assertIn("record_stop keep=True outcome=None", cell.calls)

    def test_refusals(self):
        c = FakeCell(mode="emergency_stop")
        self.assertEqual(self.go(c, []), 3)
        self.assertEqual(c.calls, [])
        c = FakeCell(position=[0.0] * 6)
        self.assertEqual(self.go(c, []), 3)
        self.assertEqual(c.calls, [])
        c = FakeCell()
        self.assertEqual(tr.run(c, make_args(), self.run_dir, self.runs_md, ask=scripted(["no"]), log=self.logs.append), 0)
        self.assertEqual(c.calls, [])
        self.assertTrue(any("HOLD THE ARM" in l for l in self.logs))

    def test_freedrive_on_fails(self):
        cell = FakeCell(fail_freedrive_on=True)
        rc = self.go(cell, [])
        self.assertEqual(rc, 1)
        self.assertIn("freedrive False", cell.calls)
        self.assertTrue(any(c.startswith("record_stop") for c in cell.calls))

    def test_periodic_frames(self):
        cell = FakeCell()
        rc = self.go(cell, ["a", "b", "c", "q"], frame_every=0.05)
        self.assertEqual(rc, 0)
        poses = json.loads((self.run_dir / "key_poses.json").read_text())
        self.assertEqual([f["seq"] for f in poses["frames"]], list(range(1, len(poses["frames"]) + 1)))

    def test_frame_queue_does_not_block_caller(self):
        class Slow(FakeCell):
            def image(self, camera):
                time.sleep(0.3)
                return b"x"

        with tempfile.TemporaryDirectory() as d:
            g = run_record.FrameGrabber(Slow(), d, time.monotonic(), log=lambda *_: None)
            t = time.monotonic()
            for i in range(3):
                g.request(f"m{i}")
            self.assertLess(time.monotonic() - t, 0.1)
            self.assertEqual(g.close(timeout=10), 0)
            self.assertEqual(len(list(pathlib.Path(d, "frames").glob("*.jpg"))), 6)

    def test_image_failure_is_recorded(self):
        class Bad(FakeCell):
            def image(self, camera):
                raise RuntimeError("no camera")

        with tempfile.TemporaryDirectory() as d:
            g = run_record.FrameGrabber(Bad(), d, time.monotonic(), log=lambda *_: None)
            fs = g.request("x")
            g.close(timeout=5)
            self.assertEqual(sorted(fs["errors"]), ["cam1", "cam2"])


class RunNumbering(unittest.TestCase):
    def test_next_run_dir_scans_siblings(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d, "task", "01-cell-grasp", "part-1", "runs")
            other = pathlib.Path(d, "task", "04-data-policy", "part-1", "runs")
            (base / "2026-12-12-07-x").mkdir(parents=True)
            (other / "2026-12-12-08-y").mkdir(parents=True)
            self.assertEqual(tr.next_run_dir(base, "teach", "Pull Place", today="2026-12-12").name, "2026-12-12-09-teach-pull-place")


if __name__ == "__main__":
    unittest.main()
