"""Offline tests of servo/ (synthetic shifted images, fake cell). Run: ~/venvs/cell/bin/python -m unittest discover -s code/vision/servo -t code/vision"""
import pathlib
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from servo import goals, jacobian as jb, offset as off, stage_servo as ss  # noqa: E402


def scene(seed=1, w=1024, h=768):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128, np.uint8)
    for _ in range(120):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        if rng.random() < 0.5:
            cv2.circle(img, p, int(rng.integers(8, 40)), c, -1)
        else:
            cv2.rectangle(img, p, (p[0] + int(rng.integers(10, 80)), p[1] + int(rng.integers(10, 80))), c, -1)
    return cv2.GaussianBlur(img, (0, 0), 2)


def warp(img, dx, dy, rot=0.0, sc=1.0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, sc)
    M[:, 2] += [dx, dy]
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


class OffsetTests(unittest.TestCase):
    def test_identical(self):
        a = scene()
        o = off.estimate_offset(a, a)
        self.assertLess(abs(o["dx_px"]) + abs(o["dy_px"]) + abs(o["rot_deg"]), 0.05)
        self.assertAlmostEqual(o["scale"], 1.0, 2)
        self.assertGreater(o["conf"], 0.95)

    def test_shift_rot_scale(self):
        a = scene(2)
        for dx, dy, rot, sc in ((15, -9, 0, 1.0), (-22, 12, 2.5, 1.0), (10, 5, -3, 1.03)):
            o = off.estimate_offset(warp(a, dx, dy, rot, sc), a)
            self.assertAlmostEqual(o["dx_px"], dx, delta=2.0)
            self.assertAlmostEqual(o["dy_px"], dy, delta=2.0)
            self.assertAlmostEqual(abs(o["rot_deg"]), abs(rot), delta=0.6)
            self.assertAlmostEqual(o["scale"], sc, delta=0.01)

    def test_unrelated_images_low_conf(self):
        o = off.estimate_offset(scene(3), scene(4))
        self.assertLess(o["conf"], 0.7)

    def test_mask_ignores_bottom_part(self):
        a = scene(5)
        b = warp(a, 12, 6)
        b[384:] = scene(9)[384:]  # a changed bottom half (fingers): must not matter
        o = off.estimate_offset(b, a)
        self.assertAlmostEqual(o["dx_px"], 12, delta=2.0)
        self.assertAlmostEqual(o["dy_px"], 6, delta=2.0)

    def test_undistort_without_file_keeps_working(self):
        a = scene(6)
        o = off.estimate_offset(a, a, undistort=True)  # file may or may not exist; never raises
        self.assertIn("undistorted", o)

    def test_flat_image(self):
        z = np.zeros((768, 1024, 3), np.uint8)
        self.assertEqual(off.estimate_offset(z, z)["method"], "none")


class JacobianTests(unittest.TestCase):
    def test_fit_and_inverse(self):
        J = np.array([[4.0, 1.0], [-0.5, 5.0]])
        moves = [(2, 0), (-2, 0), (0, 2), (0, -2)]
        fit = jb.fit_jacobian(moves, [J @ np.array(m) for m in moves])
        self.assertTrue(np.allclose(fit["J"], J))
        mx, my = jb.px_to_mm(J @ np.array([1.0, 2.0]), fit["Jinv"])  # scene shifted by the move (1, 2): cancel = (-1, -2)
        self.assertAlmostEqual(mx, -1.0, 6)
        self.assertAlmostEqual(my, -2.0, 6)

    def test_plan_test_moves(self):
        q = [0, 0, 0, 1]  # identity: tool axes = base axes
        m = jb.plan_test_moves([0.5, 0.1, 0.2] + q)
        self.assertEqual([x["name"] for x in m], ["+x", "-x", "+y", "-y"])
        self.assertAlmostEqual(m[0]["tcp_pose"][0], 0.502)
        self.assertAlmostEqual(m[3]["tcp_pose"][1], 0.098)
        self.assertEqual(m[0]["tcp_pose"][3:], q)

    def test_tool_frame_rotated(self):
        s = 2 ** -0.5  # 90 deg about z: tool x = base y
        p = jb.tool_to_base([0, 0, 0, 0, 0, s, s], (10, 0))
        self.assertAlmostEqual(p[0], 0.0, 6)
        self.assertAlmostEqual(p[1], 0.010, 6)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            fit = jb.fit_jacobian([(2, 0), (0, 2)], [(8, 0), (0, 8)])
            jb.save_jacobian("approach1", fit, root=d)
            self.assertAlmostEqual(jb.load_jacobian("approach1", root=d)["J"][0][0], 4.0)
            self.assertIsNone(jb.load_jacobian("nope", root=d))


class DecideTests(unittest.TestCase):
    Jinv = np.linalg.inv(np.diag([4.0, 4.0])).tolist()

    def o(self, dx=0, dy=0, rot=0, sc=1.0, conf=0.95):
        return {"dx_px": dx, "dy_px": dy, "rot_deg": rot, "scale": sc, "conf": conf}

    def test_insert(self):
        self.assertEqual(ss.decide(self.o(1, 1), self.Jinv)["decision"], "insert")

    def test_correct_and_clamp(self):
        d = ss.decide(self.o(20, 0), self.Jinv)  # 5 mm -> clamped to 3 mm, direction opposite to the shift
        self.assertEqual(d["decision"], "correct")
        self.assertAlmostEqual(d["dx_mm"], -3.0)
        d = ss.decide(self.o(8, 4), self.Jinv)
        self.assertAlmostEqual(d["dx_mm"], -2.0)
        self.assertAlmostEqual(d["dy_mm"], -1.0)

    def test_retry_abort(self):
        self.assertEqual(ss.decide(self.o(conf=0.55), self.Jinv)["decision"], "retry")
        self.assertEqual(ss.decide(self.o(conf=0.2), self.Jinv)["decision"], "abort")
        self.assertEqual(ss.decide(self.o(rot=20), self.Jinv)["decision"], "abort")
        self.assertEqual(ss.decide(self.o(sc=1.3), self.Jinv)["decision"], "abort")
        self.assertEqual(ss.decide(self.o(dx=80), self.Jinv)["decision"], "abort")  # 20 mm

    def test_rot_scale_never_insert(self):
        self.assertEqual(ss.decide(self.o(rot=5), self.Jinv)["decision"], "correct")
        self.assertEqual(ss.decide(self.o(sc=1.06), self.Jinv)["decision"], "correct")

    def test_no_jacobian(self):
        self.assertEqual(ss.decide(self.o(30, 0), None)["decision"], "observe")


class FakeCell:
    def __init__(self, img):
        self.img, self.moves, self.n = img, [], 0
        self.tcp = [0.5, 0.1, 0.2, 0, 0, 0, 1]

    def state(self):
        self.n += 1
        return {"moving": self.n == 1, "tcp_pose": list(self.tcp), "mode": "ready"}

    def image_array(self, cam):
        return self.img

    def move_l(self, pose, speed):
        self.moves.append((pose, speed))
        self.tcp = list(pose)
        self.img = self.goal  # after the move the view matches the goal


class LoopTests(unittest.TestCase):
    def test_dry_run_never_moves(self):
        goal = scene(7)
        c = FakeCell(warp(goal, 16, 0))
        c.goal = goal
        lines = []
        r = ss.servo_loop(c, goal, np.diag([0.25, 0.25]).tolist(), live=False, log=lines.append, sleep=lambda s: None)
        self.assertEqual(c.moves, [])
        self.assertEqual(r["final"], "correct")
        self.assertEqual(len(lines), 1)

    def test_live_corrects_then_inserts(self):
        goal = scene(7)
        c = FakeCell(warp(goal, 16, 0))
        c.goal = goal
        r = ss.servo_loop(c, goal, np.diag([0.25, 0.25]).tolist(), live=True, log=lambda s: None, sleep=lambda s: None)
        self.assertEqual(len(c.moves), 1)
        self.assertAlmostEqual(c.moves[0][0][0] - 0.5, -0.003, 4)  # clamped to 3 mm
        self.assertEqual(r["final"], "insert")


class GuardLoopTests(unittest.TestCase):
    def test_bad_correction_target_aborts_without_move(self):
        goal = scene(7)
        c = FakeCell(warp(goal, 16, 0))
        c.goal = goal
        rp = pathlib.Path(tempfile.mkdtemp()) / "rej.jsonl"
        far = [0.65, 0.1, 0.2, 0, 0, 0, 1]  # the stage's taught pose is 150 mm from where the arm stands: nothing may be sent
        r = ss.servo_loop(c, goal, np.diag([0.25, 0.25]).tolist(), live=True, log=lambda s: None, sleep=lambda s: None, nominal=far, guard_report=rp)
        self.assertEqual(r["final"], "abort")
        self.assertIn("guard reject", r["reason"])
        self.assertEqual(c.moves, [])
        self.assertEqual(len(rp.read_text().splitlines()), 1)


class GoalsTests(unittest.TestCase):
    def test_stage_table(self):
        self.assertEqual(goals.pose_name_for("grasp"), "approach1")
        self.assertEqual(goals.pose_name_for("pre_insert"), "lin_at_port2")
        self.assertEqual(goals.pose_name_for("insert"), "insert")
        with self.assertRaises(KeyError):
            goals.pose_name_for("grasp", port="B")

    def test_load_goal_images(self):
        for prog in goals.PROGRAMS:
            for stage in goals.STAGES:
                img, info = goals.load_goal(prog, stage)
                self.assertEqual(img.shape[:2], (768, 1024))
        _, info = goals.load_goal("pullplace-reference-run5b", "grasp")
        self.assertEqual(info["frame_from"], "pullplace-reference")


if __name__ == "__main__":
    unittest.main()
