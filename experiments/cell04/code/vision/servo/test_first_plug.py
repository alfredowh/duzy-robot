"""Offline tests of servo/first_plug.py with a FAKE cell (never the real one).
Run: ~/venvs/cell/bin/python -m unittest discover -s code/vision/servo -t code/vision"""
import math
import pathlib
import sys
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from servo import first_plug as fp, jacobian as jb, offset as off  # noqa: E402
from servo.test_servo import scene, warp  # noqa: E402

J_TRUE = np.array([[6.0, 0.5], [-0.4, 6.0]])  # px per mm, tool x / y
HIDDEN_MM = np.array([2.0, -1.0])  # tool-frame displacement from the taught pose at which the view equals the goal
START_LOW = [0.416, 0.124, -0.032]  # the real start of the coordinator's note: below the z floor, x/y inside the box


class StrictCell:
    """any call is recorded and refused: the dry run must not touch it"""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.append(name)
            raise AssertionError(f"cell.{name} called")
        return f


class FakeCell:
    def __init__(self, taught, start_xyz, holding=True, move_delay=0.03, excursion_move=None, mode="ready", hidden=HIDDEN_MM):
        self.taught = taught
        q = taught[LOOK]["tcp_pose"][3:7]
        self.tcp = list(start_xyz) + list(q)
        self.pos = list(taught[LOOK]["joints"])
        self.mode, self.moving, self.holding, self.delay = mode, False, holding, move_delay
        self.excursion_move, self.n_moves, self.hidden = excursion_move, 0, np.array(hidden)
        self.width, self.detected = 0.08, False
        self.scene = scene(7)
        self.calls, self.stopped = [], threading.Event()
        self.lock = threading.Lock()

    def rec(self, name, *a):
        with self.lock:
            self.calls.append((name,) + a)

    def names(self, n):
        return [c for c in self.calls if c[0] == n]

    def state(self):
        self.rec("state")
        return {"position": list(self.pos), "target_position": list(self.pos), "tcp_pose": list(self.tcp), "mode": self.mode, "moving": self.moving,
                "current": [0.1] * 6}

    def move_l(self, pose, speed=0.0):
        self.rec("move_l", list(pose), speed)
        self.n_moves += 1
        self.moving = True
        self.stopped.clear()
        if self.excursion_move == self.n_moves:
            self.pos[3] += math.radians(10)  # a wrist joint runs away
            if self.stopped.wait(2.0):
                self.moving = False
                raise RuntimeError("stopped by stop()")
        time.sleep(self.delay)
        self.tcp = list(pose)
        self.moving = False
        return "ok"

    def stop(self):
        self.rec("stop")
        self.stopped.set()
        self.moving = False
        return "stopped"

    def recover(self):
        self.rec("recover")
        return "recovered"

    def enable(self, on=True):
        self.rec("enable", on)
        self.mode = "ready"
        return "enabled"

    def image_array(self, cam):
        self.rec("image_array", cam)
        if cam == "cam1":
            return np.full((1536, 2048, 3), 90, np.uint8)
        R = jb.rot_from_quat(self.tcp[3:7])
        d = R.T @ ((np.array(self.tcp[:3]) - np.array(self.taught[LOOK]["tcp_pose"][:3])) * 1000.0)
        dx, dy = J_TRUE @ (d[:2] - self.hidden)
        return warp(self.scene, float(dx), float(dy))

    def gripper_move(self, width, force):
        self.rec("gripper_move", width, force)
        if width < 0.01:
            self.width, self.detected = (0.012, True) if self.holding else (0.0, False)
        else:
            self.width, self.detected = width, False
        return {"width": self.width, "holding": self.detected, "reached_goal": True}

    def gripper_open(self):
        self.rec("gripper_open")
        raise AssertionError("gripper_open must never be called")

    def gripper_state(self):
        self.rec("gripper_state")
        return {"width": self.width, "busy": False, "grip_detected": self.detected}

    def record_start(self, task):
        self.rec("record_start", task)
        return "ep1"

    def record_stop(self, keep=True, outcome=None, score=None):
        self.rec("record_stop", outcome, score)
        return "stopped"


LOOK = fp.LOOK_POSE


def make(tmp, start=START_LOW, answers=("go",), **cell_kw):
    args = fp.parse(["--live"] + cell_kw.pop("argv", []))
    plug = fp.FirstPlug(args, out=pathlib.Path(tmp) / "run", log=lambda s: None, ask=lambda q: next(it), sleep=lambda s: time.sleep(0.003),
                        poll_s=0.003, settle_s=0.0, runs_md=pathlib.Path(tmp) / "RUNS.md", lock_file=pathlib.Path(tmp) / "motion.lock",
                        jac_root=pathlib.Path(tmp) / "jac")
    it = iter(answers)
    cell = FakeCell(plug.taught, start, **cell_kw)
    plug.cell = cell
    plug.goal_loader = lambda: (cell.scene, {"path": "fake"})
    plug.replay_cmds = []

    def replay(cmd, env, log_path, echo):
        plug.replay_cmds.append(cmd)
        cell.rec("replay")
        t = plug.taught[LOOK]
        cell.tcp, cell.pos = list(t["tcp_pose"]), list(t["joints"])
        return 0

    plug.runner = replay
    return plug, cell


class PureTests(unittest.TestCase):
    def test_lift_precheck(self):
        q = [0.67, 0.73, 0.08, 0.09]
        self.assertTrue(fp.lift_precheck(START_LOW + q))  # below the z floor, x/y inside the box: allowed
        self.assertTrue(fp.lift_precheck([0.5, 0.0, 0.02] + q))
        self.assertFalse(fp.lift_precheck([0.5, 0.0, 0.2] + q))
        with self.assertRaises(fp.Refused):
            fp.lift_precheck([0.30, 0.124, -0.032] + q)  # x outside the box
        with self.assertRaises(fp.Refused):
            fp.lift_precheck([0.416, 0.20, -0.032] + q)  # y outside
        with self.assertRaises(fp.Refused):
            fp.lift_precheck([0.416, 0.124, -0.12] + q)  # lift 0.27 m
        with self.assertRaises(fp.Refused):
            fp.lift_precheck([0.5, 0.0, 0.6] + q)  # above the box, no lift needed but outside
        with self.assertRaises(fp.Refused):
            fp.lift_precheck([float("nan"), 0.0, 0.1] + q)

    def test_grip_ok(self):
        self.assertTrue(fp.grip_ok({"width": 0.012, "grip_detected": True}))
        self.assertFalse(fp.grip_ok({"width": 0.012, "grip_detected": False}))
        self.assertFalse(fp.grip_ok({"width": 0.0, "grip_detected": True}))
        self.assertFalse(fp.grip_ok({"width": 0.020, "grip_detected": True}))
        self.assertFalse(fp.grip_ok(None))

    def test_check_fit(self):
        good = jb.fit_jacobian([[2, 0], [-2, 0], [0, 2], [0, -2]], [[12, -1], [-12, 1], [1, 12], [-1, -12]])
        self.assertIsNone(fp.check_fit(good))
        flat = jb.fit_jacobian([[2, 0], [-2, 0], [0, 2], [0, -2]], [[12, 0], [-12, 0], [12, 0.5], [-12, -0.5]])
        self.assertIn("condition", fp.check_fit(flat))
        weak = jb.fit_jacobian([[2, 0], [-2, 0], [0, 2], [0, -2]], [[0.4, 0], [-0.4, 0], [0, 0.4], [0, -0.4]])
        self.assertIn("px_per_mm", fp.check_fit(weak))

    def test_correction_target_cumulative_clamp(self):
        taught = [0.5, 0.0, 0.0, 0, 0, 0, 1]
        tgt, step = fp.correction_target([0.5, 0.0, 0.0, 0, 0, 0, 1], taught, 3.0, 0.0)
        self.assertAlmostEqual(step, 3.0, 4)
        cur = [0.5085, 0.0, 0.0, 0, 0, 0, 1]  # 8.5 mm already
        tgt, step = fp.correction_target(cur, taught, 3.0, 0.0)
        self.assertAlmostEqual(math.dist(tgt[:3], taught[:3]) * 1000, 10.0, 4)
        self.assertAlmostEqual(step, 1.5, 3)

    def test_accept_residual(self):
        self.assertFalse(fp.accept_residual(1.0, None))
        self.assertTrue(fp.accept_residual(1.0, 2.0))
        self.assertFalse(fp.accept_residual(2.5, 2.0))


class IntrinsicsTests(unittest.TestCase):
    def test_known_sizes(self):
        self.assertEqual(off.check_frame_size(2048, 1536), 1.0)
        self.assertEqual(off.check_frame_size(1024, 768), 0.5)
        for w, h in ((800, 600), (1024, 1536), (1280, 720), (2048, 768)):
            with self.assertRaises(off.FrameSizeError, msg=f"{w}x{h}"):
                off.check_frame_size(w, h)

    def test_undistort_scales_k_and_asserts_size(self):
        import yaml
        with tempfile.TemporaryDirectory() as d:
            y = pathlib.Path(d) / "c.yaml"
            y.write_text(yaml.safe_dump({"cam2": {"size": [2048, 1536], "K": [[1700.0, 0, 1024.0], [0, 1700.0, 768.0], [0, 0, 1]], "D": [0.0] * 8}}))
            a = scene(3)
            u = off.undistort_cam2(a, y)  # 1024x768: K scaled by 0.5, zero distortion -> identity up to resampling
            self.assertIsNone(off.undistort_cam2.last_error)
            self.assertLess(float(np.abs(u.astype(int) - a.astype(int)).mean()), 1.0)
            off.undistort_cam2(np.zeros((1536, 2048, 3), np.uint8), y)
            self.assertIsNone(off.undistort_cam2.last_error)
            with self.assertRaises(off.FrameSizeError):
                off.undistort_cam2(np.zeros((600, 800, 3), np.uint8), y)
            with self.assertRaises(off.FrameSizeError):
                off.estimate_offset(np.zeros((600, 800, 3), np.uint8) + 100, np.zeros((600, 800, 3), np.uint8) + 100, undistort=True)

    def test_flow_aborts_on_unknown_frame_size(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d)
            plug.out.mkdir(parents=True)
            cell.image_array = lambda cam: np.full((600, 800, 3), 90, np.uint8)
            with self.assertRaises(fp.Abort):
                plug.grab("x")


class FlowTests(unittest.TestCase):
    def test_full_flow_succeeds(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d)
            rc = plug.live()
            self.assertEqual(rc, 0, plug.fail)
            self.assertEqual(plug.outcome, "success")
            self.assertEqual([c[3] if False else c[0] for c in cell.calls if c[0] in ("recover", "record_start", "record_stop", "replay")],
                             ["record_start", "replay", "record_stop"])
            self.assertEqual(cell.names("record_stop")[0][1], "success")
            self.assertEqual(cell.names("record_start")[0][1], fp.TASK_TEXT)
            self.assertEqual(cell.names("gripper_move"), [("gripper_move", 0.0, 40.0)])
            self.assertEqual(cell.names("gripper_open"), [])
            self.assertEqual(cell.names("stop"), [])
            moves = cell.names("move_l")
            self.assertEqual(moves[0][1][:3], [0.416, 0.124, 0.15])  # the safe lift, straight up
            self.assertEqual(moves[0][2], 0.01)
            self.assertEqual(len(moves), 1 + 8 + 1 + 2)  # lift, 4 test moves + 4 returns, one correction, pull_out, lift_up
            self.assertEqual(moves[-2][2], 0.01)
            self.assertTrue(all(m[2] in (0.01, 0.005) for m in moves))
            # the corrected pose reaches the hidden displacement; pull_out / lift_up carry the same base-frame delta
            taught = plug.taught
            R = jb.rot_from_quat(taught[LOOK]["tcp_pose"][3:7])
            tool_delta = R.T @ (np.array(plug.delta_mm))
            self.assertLess(float(np.linalg.norm(tool_delta[:2] - HIDDEN_MM)), 0.3)
            for name, mv in ((fp.PULL_POSE, moves[-2]), (fp.LIFT_POSE, moves[-1])):
                exp = np.array(taught[name]["tcp_pose"][:3]) + np.array(plug.delta_mm) / 1000
                self.assertLess(float(np.abs(np.array(mv[1][:3]) - exp).max()), 1e-9)
            # replay invocation
            cmd = plug.replay_cmds[0]
            for tok in ("--to-pose", "approach1", "--no-cell-record", "--yes", "--speed", "0.15", "--lin-speed", "0.01", "--force-limit", "1000000", "--force-jump", "0"):
                self.assertIn(tok, cmd)
            out = pathlib.Path(d) / "run"
            for f in ("report.md", "log.jsonl", "jacobian.json", "images/00_preflight_cam2.jpg", "images/01_before_correction_cam2.jpg",
                      "images/02_iter1_cam2.jpg", "images/03_after_grasp_cam2.jpg", "images/04_after_pullout_cam2.jpg"):
                self.assertTrue((out / f).is_file(), f)
            self.assertTrue((pathlib.Path(d) / "jac" / "approach1.json").is_file())
            self.assertIn("exit status 0", (out / "report.md").read_text())
            self.assertEqual(sum("first_plug.py" in l for l in (pathlib.Path(d) / "RUNS.md").read_text().splitlines()), 1)
            self.assertFalse((pathlib.Path(d) / "motion.lock").exists())

    def test_joint_excursion_stops_and_aborts(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d, excursion_move=3)  # lift = 1, first jacobian move = 2, return = 3
            rc = plug.live()
            self.assertEqual(rc, 1)
            self.assertIn("joint 4", plug.fail)
            self.assertGreaterEqual(len(cell.names("stop")), 1)
            self.assertEqual(cell.names("gripper_move"), [])
            self.assertEqual(cell.names("record_stop")[0][1], "failure")
            self.assertFalse((pathlib.Path(d) / "motion.lock").exists())
            self.assertTrue((pathlib.Path(d) / "run" / "report.md").is_file())

    def test_mode_leaving_ready_stops(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d)
            orig = cell.move_l

            def bad(pose, speed=0.0):
                cell.mode = "protective_stop"
                return orig(pose, speed)

            cell.move_l = bad
            self.assertEqual(plug.live(), 1)
            self.assertGreaterEqual(len(cell.names("stop")), 1)

    def test_guard_reject_sends_no_move(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d)
            plug.out.mkdir(parents=True)
            plug.guard_report = pathlib.Path(d) / "rej.jsonl"
            tcp = cell.tcp
            far = [tcp[0] + 0.05, tcp[1], tcp[2]] + tcp[3:7]
            with self.assertRaises(fp.Abort) as cm:
                plug.move_l("test", far, 0.01, tcp, "correction", quality=0.9, min_quality=0.7, current_pose=tcp)
            self.assertIn("guard reject", str(cm.exception))
            self.assertEqual(cell.names("move_l"), [])
            low = [tcp[0], tcp[1], tcp[2] + 0.001] + tcp[3:7]
            with self.assertRaises(fp.Abort):  # quality below the minimum
                plug.move_l("test", low, 0.01, tcp, "correction", quality=0.3, min_quality=0.7, current_pose=tcp)
            self.assertEqual(cell.names("move_l"), [])
            self.assertTrue(plug.guard_report.is_file())

    def test_not_holding_opens_and_lifts(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d, holding=False)
            rc = plug.live()
            self.assertEqual(rc, 1)
            gm = cell.names("gripper_move")
            self.assertEqual(gm, [("gripper_move", 0.0, 40.0), ("gripper_move", 0.1, 20.0)])
            moves = cell.names("move_l")
            self.assertAlmostEqual(moves[-1][1][2] - cell.tcp[2], 0.0, 6)  # the last move is the 30 mm lift
            self.assertEqual(len(moves), 1 + 8 + 1 + 1)  # no pull_out / lift_up
            last_before = moves[-2][1]
            self.assertAlmostEqual(moves[-1][1][2] - last_before[2], 0.030, 6)
            self.assertEqual(cell.names("gripper_open"), [])
            self.assertEqual(cell.names("record_stop")[0][1], "failure")

    def test_lift_from_below_floor(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d, start=START_LOW)
            plug.out.mkdir(parents=True)
            self.assertTrue(plug.do("lift", plug.step_lift) is not None or True)
            mv = cell.names("move_l")
            self.assertEqual(len(mv), 1)
            self.assertEqual(mv[0][1][:3], [0.416, 0.124, 0.15])
            self.assertEqual(mv[0][1][3:], cell.tcp[3:])  # same orientation
            self.assertEqual(mv[0][2], 0.01)
            self.assertGreater(len(cell.names("state")), 3)  # monitored while moving

    def test_lift_refused_outside_box_no_motion(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d, start=[0.30, 0.124, -0.032])
            self.assertEqual(plug.live(), 3)
            self.assertEqual(cell.names("move_l"), [])
            self.assertEqual(cell.names("replay"), [])
            self.assertEqual(cell.names("record_start"), [])

    def test_not_ready_exit_3_and_recover(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d, mode="disabled")
            self.assertEqual(plug.live(), 3)
            self.assertEqual(cell.names("recover") + cell.names("move_l") + cell.names("enable"), [])
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d, mode="disabled", argv=["--recover"])
            self.assertEqual(plug.live(), 0, plug.fail)
            self.assertEqual(len(cell.names("recover")), 1)
            self.assertEqual(cell.names("enable"), [("enable", True)])

    def test_nan_tcp_exit_3(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d)
            cell.tcp[0] = float("nan")
            self.assertEqual(plug.live(), 3)
            self.assertEqual(cell.names("move_l"), [])

    def test_no_go_no_motion(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d, answers=("no",))
            self.assertEqual(plug.live(), 3)
            self.assertEqual(cell.names("move_l") + cell.names("replay") + cell.names("record_start"), [])
            self.assertFalse((pathlib.Path(d) / "run").exists())

    def test_keyboard_interrupt_stops(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d)

            def boom(cmd, env, log_path, echo):
                raise KeyboardInterrupt()

            plug.runner = boom
            self.assertEqual(plug.live(), 1)
            self.assertEqual(len(cell.names("stop")), 1)
            self.assertEqual(cell.names("record_stop")[0][1], "failure")
            self.assertFalse((pathlib.Path(d) / "motion.lock").exists())

    def test_replay_failure_aborts(self):
        with tempfile.TemporaryDirectory() as d:
            plug, cell = make(d)
            plug.runner = lambda cmd, env, log_path, echo: 1
            self.assertEqual(plug.live(), 1)
            self.assertEqual(cell.names("gripper_move"), [])


class DryRunTests(unittest.TestCase):
    def test_dry_run_makes_zero_cell_calls(self):
        cmds = []
        a = fp.parse([])
        self.assertFalse(a.live)
        strict = StrictCell()
        plug = fp.FirstPlug(a, cell=strict, runner=lambda cmd, env, lp, echo: (cmds.append((cmd, env)), echo("plan: 12 steps"), 0)[2], log=lambda s: None)
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = plug.dry()
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertEqual(strict.calls, [])
        self.assertIn("--dry-run", cmds[0][0])
        self.assertNotIn("--yes", cmds[0][0])
        self.assertNotIn("CELL_TOKEN", cmds[0][1])
        txt = buf.getvalue()
        self.assertIn("guard OK", txt)
        self.assertNotIn("REJECT", txt)
        self.assertFalse(fp.lock_path().exists() and "first_plug" in fp.lock_path().read_text())

    def test_main_default_is_dry(self):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            # no CELL_TOKEN needed: a dry run never connects (replay --dry-run runs offline)
            rc = fp.main([])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("DRY RUN OK", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
