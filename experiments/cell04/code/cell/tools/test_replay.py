"""Hardware-free tests of replay.py with a fake Cell."""
import argparse
import json
import math
import pathlib
import tempfile
import threading
import time
import unittest

import replay as rp
import run_record

rp.POLL_S = 0.005
D = math.radians
START = [D(10), D(-30), D(40), D(5), D(60), D(20)]


def pose_item(name, q, xyz, **kw):
    d = {"kind": "pose", "name": name, "t_s": kw.get("t", 0.0), "sample_index": kw.get("idx", 0), "joints": list(q),
         "tcp_pose": list(xyz) + [0, 0, 0, 1], "gripper_width_m": 0.1}
    return d


def make_items():
    q = lambda k: [START[0] + D(k * 5)] + START[1:]
    return [
        pose_item("above_A", q(0), [0.4, 0.0, 0.3], t=0.0, idx=0),
        {"kind": "gripper", "op": "open", "asked_width_m": None, "asked_force_n": None, "t_s": 0.5, "joints": q(0), "tcp_pose": [0.4, 0, 0.3, 0, 0, 0, 1]},
        pose_item("grasp", q(1), [0.4, 0.0, 0.25], t=1.0, idx=1),
        {"kind": "gripper", "op": "move", "asked_width_m": 0.03, "asked_force_n": 25.0, "t_s": 1.2, "joints": q(1), "tcp_pose": [0.4, 0, 0.25, 0, 0, 0, 1]},
        pose_item("pull_out", q(2), [0.4, 0.0, 0.28], t=1.5, idx=2),
        pose_item("above_B", q(3), [0.45, 0.1, 0.3], t=2.0, idx=3),
        pose_item("insert", q(4), [0.45, 0.1, 0.26], t=2.5, idx=4),
        {"kind": "gripper", "op": "close", "asked_width_m": None, "asked_force_n": None, "t_s": 2.6, "joints": q(4), "tcp_pose": [0.45, 0.1, 0.26, 0, 0, 0, 1]},
        pose_item("lin_retreat", q(5), [0.45, 0.1, 0.3], t=3.0, idx=5),
    ]


def make_samples(items, n=31, wrench=(1.0, 2.0, 2.0)):
    """30 samples over 3 s moving linearly along the key poses' joints."""
    poses = [i for i in items if i["kind"] == "pose"]
    out = []
    for k in range(n):
        t = 0.1 * k
        j = min(int(t / 0.6), len(poses) - 2)
        f = (t - 0.6 * j) / 0.6
        q = [a + (b - a) * min(f, 1) for a, b in zip(poses[j]["joints"], poses[j + 1]["joints"])]
        out.append({"t_s": t, "t_wall": 1000 + t, "wall_iso": "x", "position": q, "tcp_pose": poses[j]["tcp_pose"], "wrench": list(wrench) + [0, 0, 0]})
    return out


def write_source(d, items=None, samples=None, board=True):
    """board True: a board_ref.json at the CURRENT world board (the program passes the board gate); False: none (the OLD board)"""
    items = items or make_items()
    samples = samples or make_samples(items)
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "key_poses.json").write_text(json.dumps({"items": items}))
    (d / "trajectory.json").write_text(json.dumps({"meta": {}, "samples": samples}))
    if board:
        wb = rp.board_ref.world_board()
        (d / "board_ref.json").write_text(json.dumps({"xy": wb["xy"], "yaw_deg": wb["yaw_deg"], "how": "test"}))
    return d


CAPS = {"joint_min": [-6.0] * 4 + [-2.1, -6.0], "joint_max": [6.0] * 4 + [2.1, 6.0], "commands": ["move_j", "move_l", "servo", "stop"],
        "servo_rate_hz": 125}


class FakeCell:
    def __init__(self, position=None, mode="ready", wrench=(0.0, 0.0, 1.0), move_s=0.05, hang=False, caps=None):
        self.position = list(position or START)
        self.tcp = [0.4, 0.0, 0.3, 0, 0, 0, 1]
        self.mode, self.wrench, self.move_s, self.hang = mode, list(wrench), move_s, hang
        self.caps = caps or CAPS
        self.calls = []
        self.stopped = threading.Event()
        self.servo_pts = []
        self.lock = threading.Lock()

    def capabilities(self):
        self.calls.append("capabilities")
        return self.caps

    def state(self):
        with self.lock:
            if self.servo_pts:
                now = time.monotonic()
                ts = [t for t, _ in self.servo_pts]
                self.position = rp.interp(ts, [q for _, q in self.servo_pts], now)
            return {"position": list(self.position), "tcp_pose": list(self.tcp), "mode": self.mode, "moving": False,
                    "extras": {f"estimated_tcp_wrench_{i}": w for i, w in enumerate(self.wrench + [0, 0, 0])}}

    def _move(self, name, q=None, pose=None):
        self.calls.append(name)
        if self.hang:
            self.stopped.wait(5)
            raise RuntimeError("stopped by stop()")
        time.sleep(self.move_s)
        with self.lock:
            if q is not None:
                self.position = list(q)
            if pose is not None:
                self.tcp = list(pose)
        return "ok"

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        return self._move(f"move_j {speed:g}", q=joints)

    def move_l(self, pose, speed=0.0, acceleration=0.0):
        r = self._move(f"move_l {speed:g}", pose=pose)
        return r

    def stop(self):
        self.calls.append("stop")
        self.stopped.set()
        return "stopped"

    def gripper_open(self):
        self.calls.append("gripper_open")
        return "opened"

    def gripper_close(self):
        self.calls.append("gripper_close")
        return "closed"

    def gripper_move(self, w, f):
        self.calls.append(f"gripper_move {w:.3f} {f:g}")
        return {"width": w}

    def record_start(self, task):
        self.calls.append("record_start")
        return "ep-r"

    def record_stop(self, keep=True, outcome=None, score=None):
        self.calls.append(f"record_stop {outcome}")
        return "ok"

    def servo_start(self):
        self.calls.append("servo_start")
        return "started"

    def servo(self, times, positions):
        now = time.monotonic()
        assert times == sorted(times) and len(set(times)) == len(times), "times must increase"
        assert times[0] > 0 and times[-1] <= 3.0 and len(times) <= 1000
        assert all(len(p) == 6 for p in positions)
        self.calls.append(f"servo {len(times)} {times[0]:.2f}")
        with self.lock:
            self.servo_pts = [(now, list(self.position))] + [(now + t, list(q)) for t, q in zip(times, positions)]
        return "ok"

    def servo_stop(self):
        self.calls.append("servo_stop")
        return "servo ended"


MOTION = ("move_j", "move_l", "gripper", "servo_start", "servo ", "record_start")


def moves(calls):
    return [c for c in calls if c.startswith(MOTION)]


def args_(source, **kw):
    d = dict(source=str(source), dry_run=False, speed=0.2, lin_speed=0.02, servo=False, servo_scale=1.0, from_pose=None, to_pose=None, force_limit=30.0,
             force_jump=15.0, yes=True, host="h", port=1, cmdline="replay.py x")
    d.update(kw)
    return argparse.Namespace(**d)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.src = write_source(self.dir / "2026-12-12-09-teach-t")
        self.out = self.dir / "2026-12-12-10-replay-t"
        self.runs_md = self.dir / "RUNS.md"
        self.logs = []

    def tearDown(self):
        self.tmp.cleanup()

    def go(self, cell, **kw):
        return rp.run(cell, args_(self.src, **kw), self.out, self.runs_md, ask=lambda *_: "go", log=self.logs.append)


class PlanTests(unittest.TestCase):
    def test_key_plan_kinds_and_gripper_in_place(self):
        items = make_items()
        steps, notes = rp.build_key_plan(items, make_samples(items), 0.2, 0.02, {"position": START, "tcp_pose": [0.4, 0, 0.3, 0, 0, 0, 1]})
        seq = [(s["kind"], s["name"]) for s in steps]
        self.assertEqual(seq, [("move_j", "above_A"), ("gripper", "gripper_open"), ("move_j", "grasp"), ("gripper", "gripper_move"),
                               ("move_l", "pull_out"), ("move_j", "above_B"), ("move_l", "insert"), ("gripper", "gripper_close"),
                               ("move_l", "lin_retreat")])
        self.assertEqual(steps[3]["width_m"], 0.03)
        self.assertEqual(steps[3]["force_n"], 25.0)
        self.assertEqual(steps[4]["speed"], 0.02)
        self.assertEqual(steps[2]["speed"], 0.2)
        self.assertEqual(notes, [])

    def test_first_move_slow_when_far(self):
        items = make_items()
        far = [q + D(40) for q in START]
        steps, notes = rp.build_key_plan(items, [], 0.3, 0.02, {"position": far, "tcp_pose": [0.1, 0, 0.3, 0, 0, 0, 1]})
        self.assertEqual(steps[0]["kind"], "move_j")
        self.assertEqual(steps[0]["speed"], rp.SLOW_SPEED)
        self.assertEqual(steps[1]["speed"] if steps[1]["kind"] != "gripper" else steps[2]["speed"], 0.3)
        self.assertTrue(notes and "slow" in notes[0])

    def test_from_pose(self):
        items = make_items()
        steps, _ = rp.build_key_plan(items, [], 0.2, 0.02, None, from_pose="above_B")
        self.assertEqual([s["name"] for s in steps][:2], ["above_B", "insert"])
        with self.assertRaises(rp.PlanError):
            rp.build_key_plan(items, [], 0.2, 0.02, None, from_pose="nope")

    def test_to_pose(self):
        items = make_items()
        names = [i.get("name") for i in items if i["kind"] == "pose"]
        steps, _ = rp.build_key_plan(items, [], 0.2, 0.02, None, to_pose=names[1])
        self.assertEqual([s["name"] for s in steps if s["kind"] != "gripper"][-1], names[1])
        steps, _ = rp.build_key_plan(items, [], 0.2, 0.02, None, from_pose="above_B", to_pose="insert")
        self.assertEqual([s["name"] for s in steps], ["above_B", "insert"])
        with self.assertRaises(rp.PlanError):
            rp.build_key_plan(items, [], 0.2, 0.02, None, to_pose="nope")
        with self.assertRaises(rp.PlanError):  # to-pose before from-pose
            rp.build_key_plan(items, [], 0.2, 0.02, None, from_pose="above_B", to_pose=names[0])

    def test_limits(self):
        items = make_items()
        steps, _ = rp.build_key_plan(items, [], 0.2, 0.02, None)
        self.assertEqual(rp.check_limits(steps, CAPS), [])
        items[2]["joints"][4] = 2.5  # J5 beyond 2.1
        steps, _ = rp.build_key_plan(items, [], 0.2, 0.02, None)
        bad = rp.check_limits(steps, CAPS)
        self.assertEqual(len(bad), 1)
        self.assertIn("J5", bad[0])

    def test_check_move_envelope_force_jump(self):
        a, b = [0.0] * 6, [0.5] + [0.0] * 5
        seg = {"kind": "move_j", "a": a, "b": b, "f0": 2.0, "f1": 2.0}
        st = lambda pos, w=(1.0, 1.0, 1.0), mode="ready": {"position": pos, "mode": mode, "tcp_pose": [0] * 7,
                                                           "extras": {f"estimated_tcp_wrench_{i}": v for i, v in enumerate(list(w) + [0, 0, 0])}}
        self.assertIsNone(rp.check_move(st([0.2] + [0] * 5), seg, 30))
        self.assertIn("envelope", rp.check_move(st([0.2, 0.1, 0, 0, 0, 0]), seg, 30))
        self.assertIn("envelope", rp.check_move(st([0.5 + D(4)] + [0] * 5), seg, 30))
        self.assertIn("mode", rp.check_move(st([0.2] + [0] * 5, mode="protective_stop"), seg, 30))
        self.assertIn("above the limit", rp.check_move(st([0.2] + [0] * 5, w=(30, 10, 0)), seg, 30))
        self.assertIn("differs", rp.check_move(st([0.2] + [0] * 5, w=(20, 0, 0)), seg, 30))  # 20 N vs recorded 2 N
        self.assertIsNone(rp.check_move(st([0.2] + [0] * 5, w=(20, 0, 0)), dict(seg, f0=None), 30))

    def test_servo_plan_resample_and_cap(self):
        # one joint moves 0.2 rad in 2 s (0.1 rad/s) sampled at 10 Hz
        samples = [{"t_s": 0.1 * k, "position": [0.2 * k / 20] + [0.0] * 5, "wrench": [0, 0, 0, 0, 0, 0]} for k in range(21)]
        plan = rp.build_servo_plan([], samples, 1.0, 50.0)
        self.assertAlmostEqual(plan["duration_s"], 2.0)
        self.assertEqual(len(plan["t"]), 101)
        self.assertAlmostEqual(plan["max_speed"], 0.1, places=3)
        self.assertAlmostEqual(plan["q"][50][0], 0.1, places=6)
        self.assertEqual(plan["q"][0][0], 0.0)
        fast = [{"t_s": 0.1 * k, "position": [0.2 * k] + [0.0] * 5} for k in range(11)]  # 2 rad/s
        with self.assertRaises(rp.PlanError):
            rp.build_servo_plan([], fast, 1.0, 50.0)
        slowed = rp.build_servo_plan([], fast, 4.0, 50.0)  # 0.5 rad/s: exactly at the cap is allowed
        self.assertLessEqual(slowed["max_speed"], rp.SERVO_CAP + 1e-9)
        self.assertAlmostEqual(slowed["duration_s"], 4.0)


class SplitMoveL(unittest.TestCase):
    """KIT-ADR-015 am.1 / C14 in sim: a move_l longer than the cell's 0.25 m limit becomes straight parts of at most 0.20 m"""

    def items(self, far):
        q = lambda k: [START[0] + D(k * 5)] + START[1:]
        return [pose_item("lin_retreat_up2", q(0), [0.72, 0.118, 0.18], t=0.0, idx=0),
                pose_item("lin_retreat", q(1), [0.65, -0.18 if far else 0.0, 0.28], t=1.0, idx=1)]

    def test_long_move_l_is_split_on_the_line(self):
        steps, notes = rp.build_key_plan(self.items(True), [], 0.2, 0.02, None)
        lin = [s for s in steps if s["kind"] == "move_l"]
        a, b = steps[0]["pose"], self.items(True)[1]["tcp_pose"]
        self.assertEqual(len(lin), math.ceil(rp.tcp_dist(a, b) / rp.MOVE_L_PART_M))
        self.assertEqual(lin[-1]["name"], "lin_retreat")
        self.assertEqual(lin[-1]["pose"], b)
        self.assertEqual(lin[-1]["joints"], self.items(True)[1]["joints"])
        prev = a
        for s in lin:
            self.assertLessEqual(rp.tcp_dist(prev, s["pose"]), rp.MOVE_L_PART_M + 1e-9)
            self.assertLess(rp.seg_dist(s["pose"][:3], a[:3], b[:3]), 1e-9)  # every part ends on the straight line
            self.assertAlmostEqual(sum(v * v for v in s["pose"][3:7]), 1.0, places=9)
            prev = s["pose"]
        self.assertTrue(any("split into" in n for n in notes))
        self.assertTrue(all(s.get("part") for s in lin[:-1]))  # inner parts: interpolated joints, TCP error only
        self.assertFalse(lin[-1].get("part"))

    def test_short_move_l_unchanged(self):
        steps, notes = rp.build_key_plan(self.items(False), [], 0.2, 0.02, None)
        lin = [s for s in steps if s["kind"] == "move_l"]
        self.assertEqual([s["name"] for s in lin], ["lin_retreat"])
        self.assertFalse(any("split into" in n for n in notes))


class RunTests(Base):
    def test_dry_run_calls_no_motion(self):
        cell = FakeCell()
        rc = self.go(cell, dry_run=True)
        self.assertEqual(rc, 0)
        self.assertEqual(moves(cell.calls), [])
        self.assertEqual(set(cell.calls), {"capabilities"})
        text = "\n".join(self.logs)
        self.assertIn("cell.move_l", text)
        self.assertIn("cell.gripper_move(0.0300, 25)", text)
        self.assertIn("dry run", text)
        self.assertFalse(self.out.exists())

    def test_dry_run_offline(self):
        self.assertEqual(rp.run(None, args_(self.src, dry_run=True), self.out, self.runs_md, log=self.logs.append), 0)

    def test_limits_refuse_whole_plan(self):
        items = make_items()
        items[-1]["joints"][4] = 3.0
        write_source(self.src, items)
        cell = FakeCell()
        self.assertEqual(self.go(cell), 4)
        self.assertEqual(moves(cell.calls), [])
        self.assertTrue(any("REFUSED" in l for l in self.logs))

    def test_not_ready(self):
        cell = FakeCell(mode="protective_stop")
        self.assertEqual(self.go(cell), 3)
        self.assertEqual(moves(cell.calls), [])

    def test_full_replay_files(self):
        cell = FakeCell()
        rc = self.go(cell)
        self.assertEqual(rc, 0, "\n".join(self.logs))
        kinds = [c.split()[0] for c in cell.calls if c.split()[0] in ("move_j", "move_l", "gripper_open", "gripper_move", "gripper_close")]
        self.assertEqual(kinds, ["move_j", "gripper_open", "move_j", "gripper_move", "move_l", "move_j", "move_l", "gripper_close", "move_l"])
        self.assertIn("gripper_move 0.030 25", cell.calls)
        self.assertIn("record_stop success", cell.calls)
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(len(summary["steps"]), 9)
        self.assertEqual(summary["result"], "ok")
        self.assertIn("duration_s", summary["steps"][0])
        self.assertIn("max_force_n", summary["steps"][0])
        self.assertIn("final_error", summary["steps"][0])
        for f in ("poll_samples.csv", "README.md", "manifest.json", "code/replay.py", "code/run_record.py", "code/teach_record.py", "code/VERSION.txt"):
            self.assertTrue((self.out / f).exists(), f)
        manifest = json.loads((self.out / "manifest.json").read_text())
        listed = {e["file"]: e for e in manifest["files"]}
        on_disk = {p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()} - {"manifest.json"}
        self.assertEqual(set(listed), on_disk)
        self.assertTrue(all(e["sha256"] == run_record.sha256_of(self.out / k) for k, e in listed.items()))
        self.assertIn("replay-t", self.runs_md.read_text())
        self.assertIn("Command line", (self.out / "README.md").read_text())

    def test_anomaly_force_stops_and_leaves_gripper(self):
        cell = FakeCell(wrench=(50.0, 0.0, 0.0), hang=True)
        rc = self.go(cell)
        self.assertEqual(rc, 1)
        self.assertIn("stop", cell.calls)
        self.assertFalse([c for c in cell.calls if c.startswith("gripper")])
        self.assertIn("record_stop failure", cell.calls)
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertIn("force", summary["anomaly"])
        self.assertTrue(any("ANOMALY" in l for l in self.logs))

    def test_anomaly_mode_leaves_ready(self):
        class Dropping(FakeCell):
            def state(self):
                s = super().state()
                if "move_j 0.2" in self.calls:
                    s["mode"] = "protective_stop"
                return s

        cell = Dropping(hang=True)
        self.assertEqual(self.go(cell), 1)
        self.assertIn("stop", cell.calls)

    def test_ctrl_c_stops(self):
        class Interrupted(FakeCell):
            def state(self):
                if "move_j 0.2" in self.calls:
                    raise KeyboardInterrupt
                return super().state()

        cell = Interrupted(hang=True)
        self.assertEqual(self.go(cell), 130)
        self.assertIn("stop", cell.calls)

    def test_from_pose_runs_part(self):
        cell = FakeCell(position=make_items()[5]["joints"])
        self.assertEqual(self.go(cell, from_pose="above_B"), 0, "\n".join(self.logs))
        self.assertEqual(len([c for c in cell.calls if c.startswith("move_")]), 3)  # above_B, insert, lin_retreat

    def test_servo_run(self):
        items = make_items()
        # slow: 0.08 rad on joint 1 over 1.6 s
        samples = [{"t_s": 0.1 * k, "t_wall": 0, "position": [START[0] + 0.005 * k] + START[1:], "wrench": [0.0] * 6} for k in range(17)]
        items = [pose_item("a", samples[0]["position"], [0.4, 0, 0.3]),
                 {"kind": "gripper", "op": "open", "t_s": 0.5, "joints": samples[0]["position"]}]
        write_source(self.src, items, samples)
        cell = FakeCell()
        rc = self.go(cell, servo=True)
        self.assertEqual(rc, 0, "\n".join(self.logs))
        c = cell.calls
        self.assertEqual(c[c.index("servo_start") + 1], "servo 1 1.00")  # the first batch holds the current position
        self.assertIn("servo_stop", c)
        self.assertGreater(len([x for x in c if x.startswith("servo ")]), 3)
        self.assertIn("gripper_open", c)
        self.assertGreater(c.index("gripper_open"), c.index("servo_start"))
        self.assertLess(c.index("gripper_open"), c.index("servo_stop"))
        self.assertLess(c.index("servo_stop"), c.index("record_stop success"))
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(summary["mode"], "servo")

    def test_servo_refused_without_command_or_over_cap(self):
        fast = [{"t_s": 0.1 * k, "position": [0.2 * k] + [0.0] * 5, "wrench": [0] * 6} for k in range(11)]
        write_source(self.src, [pose_item("a", fast[0]["position"], [0, 0, 0])], fast)
        cell = FakeCell(position=fast[0]["position"])
        self.assertEqual(self.go(cell, servo=True), 4)
        self.assertEqual(moves(cell.calls), [])
        cell2 = FakeCell(caps=dict(CAPS, commands=["move_j"]))
        self.assertEqual(self.go(cell2, servo=True), 4)
        self.assertTrue(any("no servo" in l for l in self.logs))

    def test_servo_anomaly_force(self):
        samples = [{"t_s": 0.1 * k, "position": [START[0] + 0.005 * k] + START[1:], "wrench": [0.0] * 6} for k in range(17)]
        write_source(self.src, [pose_item("a", samples[0]["position"], [0, 0, 0])], samples)
        cell = FakeCell(wrench=(60.0, 0, 0))
        self.assertEqual(self.go(cell, servo=True), 1)
        self.assertIn("stop", cell.calls)
        self.assertIn("servo_stop", cell.calls)
        self.assertIn("record_stop failure", cell.calls)


class Validate(unittest.TestCase):
    def test_validate(self):
        self.assertIsNone(rp.validate(args_("x")))
        self.assertIsNotNone(rp.validate(args_("x", speed=0.6)))
        self.assertIsNotNone(rp.validate(args_("x", lin_speed=0.06)))
        self.assertIsNotNone(rp.validate(args_("x", servo_scale=0.5)))



class BoardGateTests(Base):
    """KIT-ADR-012 am. (team, 2026-12-13): a program taught for another board never moves the arm"""

    def test_old_program_refused_before_any_motion(self):
        src = write_source(self.dir / "2026-12-12-11-teach-old", board=False)
        cell = FakeCell()
        rc = rp.run(cell, args_(src), self.out, self.runs_md, ask=lambda *_: "go", log=self.logs.append)
        self.assertEqual(rc, 4)
        self.assertEqual(moves(cell.calls), [])
        self.assertTrue(any("REFUSED before any motion" in x and "retarget" in x and "off by" in x for x in self.logs))

    def test_old_program_dry_run_only_warns(self):
        src = write_source(self.dir / "2026-12-12-11-teach-old", board=False)
        rc = rp.run(None, args_(src, dry_run=True), self.out, self.runs_md, log=self.logs.append)
        self.assertEqual(rc, 0)
        self.assertTrue(any(x.startswith("WARNING (dry run") for x in self.logs))

    def test_matching_program_passes(self):
        items = make_items()
        self.assertIsNone(rp.board_gate(self.src, items, rp.build_key_plan(items, [], 0.2, 0.02, None)[0]))

    def test_trajectory_not_for_replay_refuses_dense_moves_and_allows_key_pose_move_j(self):
        items = make_items()
        f = pathlib.Path(self.src) / "board_ref.json"
        rec = json.loads(f.read_text())
        rec["trajectory_for_replay"] = False
        f.write_text(json.dumps(rec))
        key, _ = rp.build_key_plan(items, [], 0.2, 0.02, None)
        if all(s.get("kind") == "move_j" for s in key if s.get("kind") != "gripper"):
            self.assertIsNone(rp.board_gate(self.src, items, key))
        dense = [{"kind": "servo", "name": "samples"}]
        self.assertIn("NOT for replay", rp.board_gate(self.src, items, dense))

    def test_home_only_moves_pass_for_an_old_program(self):
        q = lambda k: [START[0] + D(k * 5)] + START[1:]
        items = [pose_item("start", q(0), [0.3, 0.0, 0.4], t=0.0, idx=0), pose_item("home", q(1), [0.3, 0.05, 0.4], t=1.0, idx=1),
                 pose_item("grasp", q(2), [0.4, 0.0, 0.25], t=2.0, idx=2)]
        src = write_source(self.dir / "2026-12-12-12-teach-old", items=items, board=False)
        home, _ = rp.build_key_plan(items, [], 0.2, 0.02, None, to_pose="home")
        self.assertIsNone(rp.board_gate(src, items, home))
        full, _ = rp.build_key_plan(items, [], 0.2, 0.02, None)
        self.assertIn("retarget", rp.board_gate(src, items, full))
        cell = FakeCell()
        rc = rp.run(cell, args_(src, to_pose="home"), self.out, self.runs_md, ask=lambda *_: "go", log=self.logs.append)
        self.assertNotEqual(rc, 4)
        self.assertTrue(any(c.startswith("move_j") for c in cell.calls))


if __name__ == "__main__":
    unittest.main()
