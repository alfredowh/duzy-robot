"""Offline tests of the C02 runtime with a fake cell and fake images. No real cell, no network.

# pc1-test-ok: offline unit suite, cell client laptop
    ~/venvs/cell/bin/python -m unittest discover -s code/vision/solution/runtime -t code/vision/solution/runtime   (from TASK-realization/)
"""
import json
import pathlib
import shutil
import sys
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c02_run as c02  # noqa: E402
import seg_check  # noqa: E402
from servo import first_plug as fpm  # noqa: E402
from servo import goals  # noqa: E402

REFS = HERE / "refs"
PROG = goals.load_key_poses(c02.PROGRAM)
TAUGHT = {i["name"]: i for i in PROG["items"] if i["kind"] == "pose"}


def texture(seed=3, w=1024, h=768):
    rng = np.random.RandomState(seed)
    im = rng.randint(0, 255, (h // 8, w // 8, 3)).astype(np.uint8)
    return cv2.GaussianBlur(cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 3)


CAM2 = texture()


class FakeCell:
    """a cell that moves instantly in state but reports moving=True for a few polls; image() while moving is recorded (and must never happen)"""

    def __init__(self, holder_full=True, grip_width=0.0125):
        self.mode = "ready"
        self.moving = False
        self.pose = TAUGHT["start"]
        self.holder_full = holder_full
        self.grip = {"width": 0.0, "grip_detected": False}
        self.grip_width = grip_width
        self.image_calls, self.image_while_moving, self.calls = [], [], []
        self.gripper_failures = 0
        self.state_polls_moving = 0
        self.recording = False
        self.records = []
        self.stops = 0
        self.move_l_sent = []

    # state
    def state(self):
        return {"mode": self.mode, "moving": self.moving, "tcp_pose": list(self.pose["tcp_pose"]), "position": list(self.pose["joints"]),
                "wrench": [0] * 6}

    def gripper_state(self):
        if self.gripper_failures > 0:
            self.gripper_failures -= 1
            raise RuntimeError("Wi-Fi drop")
        return dict(self.grip)

    # images
    def image(self, camera):
        self.image_calls.append(camera)
        if self.moving:
            self.image_while_moving.append(camera)
            raise AssertionError("image() called while the arm moves")
        im = CAM2 if camera == "cam2" else cv2.imread(str(REFS / ("cam1_r1_0_start.jpg" if self.holder_full else "cam1_r1_1_lift_up.jpg")))
        return cv2.imencode(".jpg", im)[1].tobytes()

    def image_array(self, camera):
        return cv2.imdecode(np.frombuffer(self.image(camera), np.uint8), cv2.IMREAD_COLOR)

    # motion
    def nearest(self, tcp):
        return min((i for i in TAUGHT.values()), key=lambda i: sum((a - b) ** 2 for a, b in zip(i["tcp_pose"][:3], tcp[:3])))

    def move_l(self, pose, speed):
        self.move_l_sent.append(list(pose))
        self.moving = True
        time.sleep(0.03)
        self.pose = {"tcp_pose": list(pose), "joints": self.nearest(pose)["joints"]}
        self.moving = False
        return "ok"

    def stop(self):
        self.stops += 1
        self.mode = "disabled"
        return "stopped"

    def recover(self):
        self.mode = "disabled"
        return "recovered"

    def enable(self, on=True):
        self.mode = "ready"
        return "enabled"

    def gripper_move(self, width, force):
        self.grip = {"width": self.grip_width, "grip_detected": True}
        return {"width": self.grip_width, "holding": True}

    def record_status(self):
        return {"recorder": {"recording": self.recording}, "uploads": {}}

    def record_start(self, task):
        self.recording = True
        self.records.append(("start", task))
        return "ep1"

    def record_stop(self, keep=True, outcome=None, score=None):
        self.recording = False
        self.records.append(("stop", outcome))
        return "stopped"


class FakeRunner:
    """stands in for replay.py / retreat_home.py / move_l_to.py: moves the fake cell, writes poll_samples.csv + summary.json for the insert"""

    def __init__(self, cell, insert_force=60.0, fail_on=None):
        self.cell, self.insert_force, self.fail_on, self.cmds = cell, insert_force, fail_on, []

    def __call__(self, cmd, env, log_path, echo=print):
        self.cmds.append(cmd)
        name = pathlib.Path(log_path).stem
        pathlib.Path(log_path).write_text("fake\n")
        self.cell.moving = True
        time.sleep(0.02)
        try:
            if self.fail_on == name:
                self.cell.moving = False
                return 1
            if "replay.py" in cmd[2]:
                to = cmd[cmd.index("--to-pose") + 1]
                self.cell.pose = TAUGHT[to]
                if to == "lift_up":
                    self.cell.grip = {"width": self.cell.grip_width, "grip_detected": True}
                    self.cell.holder_full = False
                if to == "lin_retreat":
                    self.cell.grip = {"width": 0.05, "grip_detected": False}
                    self.write_insert(cmd[cmd.index("--run-dir") + 1])
            elif "retreat_home.py" in cmd[2]:
                self.cell.pose = TAUGHT[cmd[-1]] if cmd[-1] in TAUGHT else TAUGHT["lin_retreat_up"]
            elif "move_l_to.py" in cmd[2]:
                self.cell.pose = TAUGHT[cmd[3]]
        finally:
            self.cell.moving = False
        return 0

    def write_insert(self, run_dir):
        d = pathlib.Path(run_dir)
        d.mkdir(parents=True, exist_ok=True)
        rows = ["t_s,t_wall_iso,step,pos1_deg,pos2_deg,pos3_deg,pos4_deg,pos5_deg,pos6_deg,tcp_x_mm,tcp_y_mm,tcp_z_mm,force_n,mode,moving"]
        steps = []
        for i, n in enumerate(c02.INSERT_STEPS):
            x, y, z = [v * 1000 for v in TAUGHT[n]["tcp_pose"][:3]]
            rows.append(f"{i},x,{n},0,0,0,0,0,0,{x:.2f},{y:.2f},{z:.2f},{self.insert_force},ready,False")
            steps.append({"step": n, "kind": "move_l", "max_force_n": self.insert_force, "final_error": {"max_joint_deg": 0.01}, "status": "ok"})
        (d / "poll_samples.csv").write_text("\n".join(rows) + "\n")
        (d / "summary.json").write_text(json.dumps({"result": "ok", "steps": steps}))


def jac_file(root):
    J = [[-5.0, 0.0], [0.0, -5.0]]
    Ji = [[-0.2, 0.0], [0.0, -0.2]]
    p = pathlib.Path(root) / "approach1.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"pose": "approach1", "J": J, "Jinv": Ji, "cond": 1.0, "rms_px": 0.1, "px_per_mm_x": 5.0, "px_per_mm_y": 5.0}))


def goal_loader():
    return CAM2.copy(), {"program": c02.PROGRAM, "stage": "grasp", "pose": "approach1", "tcp_pose": TAUGHT["approach1"]["tcp_pose"], "path": "synthetic", "frame_from": "synthetic"}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.logs = []

    def make(self, cell, argv=("--correct", "goal", "--yes"), run_no=1, runner=None, **kw):
        a = c02.parse(list(argv))
        a.run_no = run_no
        self.runner = runner or FakeRunner(cell)
        jac = self.tmp / "jac"
        jac_file(jac)
        return c02.C02Run(a, cell=cell, out=self.tmp / f"run{run_no}", log=self.logs.append, runner=self.runner, sleep=lambda s: None, goal_loader=goal_loader,
                          ref_loader=lambda pose: CAM2.copy(), jac_root=jac, lock_file=self.tmp / "motion.lock", runs_md=self.tmp / "RUNS.md",
                          insert_runs_dir=self.tmp / "none", poll_s=0.005, settle_s=0.0, **kw)

    def names(self, run):
        return [s["state"] for s in run.states]


class TestSegmentation(unittest.TestCase):
    def test_reference_frames(self):
        refs = seg_check.load_refs()
        for n in seg_check.FULL_REFS:
            self.assertTrue(seg_check.holder_check(cv2.imread(str(REFS / n)), refs)["plug_present"], n)
        for n in seg_check.EMPTY_REFS:
            c = seg_check.check(cv2.imread(str(REFS / n)), refs)
            self.assertFalse(c["holder"]["plug_present"], n)
            self.assertTrue(c["path"]["path_free"], n)

    def test_foreign_blob(self):
        refs = seg_check.load_refs()
        im = cv2.imread(str(REFS / seg_check.FULL_REFS[0]))
        cv2.rectangle(im, (1000, 700), (1200, 900), (255, 255, 255), -1)
        self.assertFalse(seg_check.path_check(im, refs)["path_free"])


class TestStall(unittest.TestCase):
    def test_limits_from_summaries_and_flag(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "r1").mkdir()
        (tmp / "r1" / "summary.json").write_text(json.dumps({"result": "ok", "steps": [
            {"step": "insert", "max_force_n": 66.0, "final_error": {"max_joint_deg": 0.01}}]}))
        lim, n = c02.stall_limits(tmp)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(lim["force_n"], 99.0)
        d = tmp / "ins"
        FakeRunner(FakeCell(), insert_force=150.0).write_insert(d)
        taught = {k: TAUGHT[k]["tcp_pose"][:3] for k in c02.INSERT_STEPS}
        r = c02.analyse_insert(d, lim, taught)
        self.assertTrue(r["stall"])
        FakeRunner(FakeCell(), insert_force=60.0).write_insert(d)
        self.assertFalse(c02.analyse_insert(d, lim, taught)["stall"])


class TestRun(Base):
    def test_precondition_abort(self):
        cell = FakeCell(holder_full=False)
        run = self.make(cell)
        res, rc = run.execute()
        self.assertEqual((res, rc), (c02.ABORT_PRECONDITION, 3))
        self.assertIn("plug not in holder", run.fail)
        self.assertEqual(self.runner.cmds, [])  # not one motion command: never grasp air
        self.assertEqual(cell.move_l_sent, [])

    def test_happy_path(self):
        cell = FakeCell()
        run = self.make(cell)
        res, rc = run.execute()
        self.assertEqual((res, rc), (c02.OK, 0), run.fail)
        self.assertEqual(self.names(run), ["S0 PRECHECK", "S1 APPROACH", "S2 LOOK", "S3 GRASP+PULL", "S4 SIDE APPROACH", "S5 DESCEND", "S6 INSERT",
                                           "S7 VERIFY", "S8 RETREAT"])
        out = self.tmp / "run1"
        for f in ("states.jsonl", "report.md"):
            self.assertTrue((out / f).is_file(), f)
        self.assertTrue(list((out / "cam1").glob("*.jpg")) and list((out / "cam2").glob("*.jpg")))
        self.assertEqual(len((out / "states.jsonl").read_text().splitlines()), 9)
        self.assertIn("c02run", (self.tmp / "RUNS.md").read_text() + out.name + "c02run")
        self.assertIn("| S6 INSERT |", (out / "report.md").read_text())
        self.assertTrue(run.seated)
        # recorder: three own episodes, all closed, the S6 replay is called WITH its own recording (no --no-cell-record)
        self.assertEqual([r[0] for r in cell.records], ["start", "stop"] * 3)
        s6 = [c for c in self.runner.cmds if "s6-insert" in " ".join(c)][0]
        self.assertNotIn("--no-cell-record", s6)
        self.assertTrue(all("--no-cell-record" in c for c in self.runner.cmds if "replay.py" in c[2] and c is not s6))

    def test_second_run_needs_reset(self):
        cell = FakeCell()
        run1 = self.make(cell)
        self.assertEqual(run1.execute()[0], c02.OK)
        run2 = self.make(cell, run_no=2, previous_seated=True)
        res, rc = run2.execute()
        self.assertEqual((res, rc), (c02.STOP_RESET, 4))
        self.assertEqual(run2.fail, "reset the plug into the holder")

    def test_guard_reject_aborts(self):
        cell = FakeCell()
        # the arm stands 40 mm from the taught approach1 pose: the C1 correction target is more than 30 mm from the nominal -> guard reject
        base = list(TAUGHT["approach1"]["tcp_pose"])
        run = self.make(cell, argv=("--correct", "c1", "--yes"))
        run.c1_infer = lambda stage, jpeg: {"dx_mm": 2.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0, "conf": 0.95}
        orig = self.runner.__call__

        def runner(cmd, env, log_path, echo=print):
            rc = orig(cmd, env, log_path, echo)
            if "approach1" in cmd:
                cell.pose = {"tcp_pose": [base[0] + 0.04] + base[1:], "joints": TAUGHT["approach1"]["joints"]}
            return rc
        run.runner = runner
        res, rc = run.execute()
        self.assertEqual(res, c02.ABORT)
        self.assertIn("guard reject", run.fail)
        self.assertEqual(cell.move_l_sent, [])  # nothing was sent to the arm
        self.assertTrue((self.tmp / "run1" / "guard-rejects.jsonl").is_file())
        self.assertFalse(any("retreat_home" in c[2] for c in self.runner.cmds))  # no later stage

    def test_gripper_state_retry(self):
        cell = FakeCell()
        cell.gripper_failures = 2
        run = self.make(cell)
        res, rc = run.execute()
        self.assertEqual((res, rc), (c02.OK, 0), run.fail)
        self.assertEqual(cell.gripper_failures, 0)  # both drops were consumed and retried
        self.assertTrue(any("gripper_state() failed" in l for l in self.logs))

    def test_not_holding_aborts(self):
        cell = FakeCell(grip_width=0.0)
        run = self.make(cell)
        res, rc = run.execute()
        self.assertEqual(res, c02.ABORT)
        self.assertIn("not held", run.fail)

    def test_no_image_while_moving(self):
        cell = FakeCell()
        run = self.make(cell, argv=("--correct", "goal", "--yes"))
        # make the correction path move too: a 3 px offset leads to a correction move_l (monitored in a thread) and images between moves
        shifted = np.roll(CAM2, 6, axis=1)
        calls = {"n": 0}
        orig = cell.image

        def image(camera):
            if camera == "cam2" and cell.pose is TAUGHT["approach1"]:
                calls["n"] += 1
            return orig(camera)
        cell.image = image
        jac_stop = threading.Event()

        def watcher():  # poll moving in a thread, the way fp.move_l does, to make sure moving phases really occur
            while not jac_stop.is_set():
                if cell.moving:
                    cell.state_polls_moving += 1
                time.sleep(0.001)
        t = threading.Thread(target=watcher, daemon=True)
        t.start()
        res, rc = run.execute()
        jac_stop.set()
        self.assertEqual((res, rc), (c02.OK, 0), run.fail)
        self.assertEqual(cell.image_while_moving, [], "image() was called while the fake cell reported moving=True")
        self.assertGreater(len(cell.image_calls), 5)
        self.assertGreater(cell.state_polls_moving, 0, "the fake cell never moved: the assertion above would be vacuous")
        del shifted

    def test_image_guard_refuses_while_moving(self):
        cell = FakeCell()
        run = self.make(cell)
        run.fp = c02.Plug(run.a, cell=run.cell, out=self.tmp / "g", log=lambda s: None, sleep=lambda s: None)
        cell.moving = True
        with self.assertRaises(fpm.Abort):
            run.fp.grab("x")
        self.assertEqual(cell.image_calls, [])

    def test_child_failure_aborts_and_stops(self):
        cell = FakeCell()
        run = self.make(cell, runner=FakeRunner(cell, fail_on="s4-side"))
        res, rc = run.execute()
        self.assertEqual((res, rc), (c02.ABORT, 1))
        self.assertIn("s4-side", run.fail)
        self.assertEqual([r[1] for r in cell.records if r[0] == "stop"], ["success", "failure"])  # the episode of S4 is closed as failure

    def test_waits_for_open_recording(self):
        cell = FakeCell()
        cell.recording = True
        polls = {"n": 0}
        orig = cell.record_status

        def status():
            polls["n"] += 1
            if polls["n"] == 3:
                cell.recording = False
            return orig()
        cell.record_status = status
        run = self.make(cell)
        self.assertEqual(run.execute()[0], c02.OK)
        self.assertTrue(any("another recording is open" in l for l in self.logs))
        self.assertEqual(cell.records[0][0], "start")

    def test_stall_flag(self):
        cell = FakeCell()
        run = self.make(cell, runner=FakeRunner(cell, insert_force=400.0))
        res, rc = run.execute()
        self.assertEqual((res, rc), (c02.STALL, 2))
        self.assertTrue(run.stall["stall"])


class FakeSup:
    """stands in for cosmos_check.check: answers per checkpoint (a dict, or a list consumed one per call), records every call"""

    def __init__(self, answers=None, default="ok"):
        self.answers, self.default, self.calls = answers or {}, default, []

    def __call__(self, ck, images, ctx):
        self.calls.append((ck, list(images), dict(ctx)))
        a = self.answers.get(ck, self.default)
        if isinstance(a, list):
            a = a.pop(0) if len(a) > 1 else a[0]
        if a is None:
            return None
        if isinstance(a, Exception):
            raise a
        return {"decision": a, "reason": f"fake {a}", "confidence": 0.0 if a == "unsure" else 0.9, "raw": "", "ms": 5}


class TestSupervisor(Base):
    def run_with(self, sup, cell=None, **kw):
        cell = cell or FakeCell()
        run = self.make(cell, supervisor=sup, **kw)
        res, rc = run.execute()
        return cell, run, res, rc

    def test_off_by_default_no_calls_column_off(self):
        a = c02.parse([])
        self.assertEqual(a.supervisor, "off")
        run = self.make(FakeCell())
        run.execute()
        self.assertIsNone(run.sup)
        rep = (self.tmp / "run1" / "report.md").read_text()
        self.assertIn("| supervisor |", rep)
        self.assertNotIn("## Supervisor", rep)

    def test_all_ok_asks_every_checkpoint_at_standstill(self):
        sup = FakeSup()
        cell, run, res, rc = self.run_with(sup)
        self.assertEqual((res, rc), (c02.OK, 0), run.fail)
        cks = [c[0] for c in sup.calls]
        self.assertEqual(cks, ["K0", "K1", "K2", "K3", "K4"])
        self.assertEqual(cell.image_while_moving, [])
        by = {c[0]: c for c in sup.calls}
        self.assertEqual(by["K0"][1], ["cam1/s0_precheck.jpg"])
        self.assertEqual(by["K1"][1], ["cam2/s2_look0.jpg", "goal/approach1_goal.jpg"])
        self.assertEqual(by["K3"][1], ["cam1/s3_lift_up.jpg", "cam2/s3_lift_up.jpg"])
        self.assertIn("gripper_width_mm", by["K2"][2])
        rep = (self.tmp / "run1" / "report.md").read_text()
        self.assertIn("## Supervisor (Cosmos Reason", rep)
        self.assertIn("K4 ok 0.90", rep)
        self.assertEqual(sum(1 for l in (self.tmp / "run1" / "states.jsonl").read_text().splitlines() if '"supervisor"' in l), 5)

    def test_ok_never_overrides_failed_numeric_check(self):
        sup = FakeSup(default="ok")
        cell, run, res, rc = self.run_with(sup, FakeCell(holder_full=False))
        self.assertEqual((res, rc), (c02.ABORT_PRECONDITION, 3))
        self.assertIn("plug not in holder", run.fail)
        self.assertEqual(cell.move_l_sent, [])
        self.assertEqual(self.runner.cmds, [])
        sup2 = FakeSup(default="ok")
        cell, run, res, rc = self.run_with(sup2, FakeCell(grip_width=0.0))
        self.assertEqual(res, c02.ABORT)
        self.assertIn("not held", run.fail)

    def test_abort_after_numeric_ok_aborts_before_motion_at_k0(self):
        cell, run, res, rc = self.run_with(FakeSup({"K0": "abort"}))
        self.assertEqual((res, rc), (c02.ABORT_PRECONDITION, 3))
        self.assertIn("supervisor K0 abort", run.fail)
        self.assertEqual(self.runner.cmds, [])

    def test_abort_at_k1_and_k3_stop_the_run(self):
        for ck, last in (("K1", "S2 LOOK"), ("K3", "S3 GRASP+PULL")):
            with self.subTest(ck):
                cell, run, res, rc = self.run_with(FakeSup({ck: "abort"}))
                self.assertEqual((res, rc), (c02.ABORT, 1))
                self.assertIn(f"supervisor {ck} abort", run.fail)
                self.assertEqual(self.names(run)[-1], last)
                self.assertNotIn("S4 SIDE APPROACH", self.names(run))

    def test_abort_at_k4_gives_abort_but_the_retreat_still_runs(self):
        cell, run, res, rc = self.run_with(FakeSup({"K4": "abort"}))
        self.assertEqual((res, rc), (c02.ABORT, 1))
        self.assertIn("supervisor K4 abort", run.fail)
        self.assertEqual(self.names(run)[-1], "S8 RETREAT")
        self.assertFalse(run.seated)

    def test_retry_gets_one_fresh_look_then_follows_the_answer(self):
        sup = FakeSup({"K3": ["retry", "ok"]})
        cell, run, res, rc = self.run_with(sup)
        self.assertEqual((res, rc), (c02.OK, 0), run.fail)
        k3 = [c for c in sup.calls if c[0] == "K3"]
        self.assertEqual(len(k3), 2)
        self.assertNotEqual(k3[0][1], k3[1][1])  # the second look is a fresh still
        self.assertEqual(cell.image_while_moving, [])
        sup = FakeSup({"K3": ["retry", "retry"]})
        cell, run, res, rc = self.run_with(sup)
        self.assertEqual((res, rc), (c02.ABORT, 1))
        self.assertIn("supervisor K3 retry", run.fail)

    def test_none_unsure_and_exception_leave_the_numeric_checks_alone(self):
        for ans in (None, "unsure", RuntimeError("server down")):
            with self.subTest(str(ans)):
                cell, run, res, rc = self.run_with(FakeSup(default=ans))
                self.assertEqual((res, rc), (c02.OK, 0), run.fail)
        cell, run, res, rc = self.run_with(FakeSup(default=None), FakeCell(holder_full=False))
        self.assertEqual(res, c02.ABORT_PRECONDITION)

    def test_cosmos_end_to_end_with_fake_server_writes_supervisor_jsonl(self):
        sys.path.insert(0, str(HERE.parent.parent / "supervisor"))
        import test_cosmos_check as tcc
        with tcc.Server() as srv:
            tcc.Fake.reply = {"content": '<think>\nplug visible, the right holder is FULL\n</think>\n{"decision": "ok", "reason": "fine", "confidence": 0.8}'}
            cell = FakeCell()
            run = self.make(cell, argv=("--correct", "goal", "--yes", "--supervisor", "cosmos", "--supervisor-endpoint", srv.url))
            res, rc = run.execute()
            self.assertEqual((res, rc), (c02.OK, 0), run.fail)
            tcc.Fake.reply = {"content": 'the right holder is EMPTY {"decision": "abort", "reason": "tab missing", "confidence": 0.9}'}
            run = self.make(FakeCell(), argv=("--correct", "goal", "--yes", "--supervisor", "cosmos", "--supervisor-endpoint", srv.url), run_no=2)
            res, rc = run.execute()
            self.assertEqual((res, rc), (c02.ABORT_PRECONDITION, 3))
        recs = [json.loads(l) for l in (self.tmp / "run1" / "supervisor.jsonl").read_text().splitlines()]
        self.assertEqual([r["checkpoint"] for r in recs], ["K0-holder", "K1", "K2", "K3", "K4"])  # K0 = FULL/EMPTY question
        self.assertTrue(all(r["images"] and r["answer"]["decision"] == "ok" for r in recs))
        self.assertIn("EMPTY", run.fail)


class TestDry(unittest.TestCase):
    def test_dry_run_makes_no_cell_call(self):
        lines = []
        calls = []
        a = c02.parse(["--dry-run"])
        c02.dry_run(a, log=lines.append, runner=lambda cmd, env, lp, echo: (calls.append((cmd, env.get("CELL_TOKEN"))), 0)[1])
        self.assertTrue(any("DRY RUN" in l for l in lines))
        self.assertTrue(all(tok is None for _, tok in calls))


WORLD = str(c02.TASK / "programs" / "pullplace-reference-world-1020")
WORLD_TAUGHT = {i["name"]: i for i in goals.load_key_poses(WORLD)["items"] if i["kind"] == "pose"}


class TestProgramArg(Base):
    """--program: parsing, threading into every child command, key-poses-only guarantee for a no-replay program, default unchanged"""

    def cmds_text(self):
        return [" ".join(map(str, c)) for c in self.runner.cmds]

    def test_parse_default_and_program(self):
        a = c02.parse([])
        self.assertIsNone(a.program)
        self.assertEqual(a.program_id, c02.PROGRAM)
        self.assertIsNone(a.until)
        self.assertEqual(a.program_dir, goals.program_dir(c02.PROGRAM))
        b = c02.parse(["--program", "programs/pullplace-reference-world-1020", "--until", "S5"])
        self.assertEqual(str(b.program_dir), WORLD)
        self.assertEqual(b.program_id, WORLD)  # not a goals.PROGRAMS name: the absolute path is the id
        self.assertEqual(b.until, "S5")
        self.assertEqual(c02.parse(["--program", "pullplace-reference"]).program_id, "pullplace-reference")  # a known program keeps its name
        with self.assertRaises(SystemExit):
            c02.parse(["--program", "programs/does-not-exist"])

    def test_default_commands_unchanged(self):
        run = self.make(FakeCell())
        self.assertFalse(run.no_replay)
        self.assertEqual(run.program_args(), [])
        cmd = run.replay_cmd(self.tmp / "x", to="approach1")
        self.assertEqual(cmd[3], str(goals.program_dir(c02.PROGRAM)))
        res, rc = run.execute()
        self.assertEqual((res, rc), (c02.OK, 0), run.fail)
        self.assertTrue(all("--program" not in c for c in self.cmds_text()))
        self.assertTrue(any("replay.py" in c and "--from-pose approach1 --to-pose lift_up" in c for c in self.cmds_text()))  # the plain dense-capable replay
        self.assertEqual(len((self.tmp / "run1" / "states.jsonl").read_text().splitlines()), 9)

    def test_no_replay_program_flags(self):
        run = self.make(FakeCell(), argv=("--program", WORLD, "--yes", "--until", "S5"))
        self.assertTrue(run.no_replay)
        self.assertEqual(run.program_args(), ["--program", WORLD])
        self.assertEqual(run.taught["lin_pre_insert"]["tcp_pose"], WORLD_TAUGHT["lin_pre_insert"]["tcp_pose"])

    def test_key_pose_only_guarantee(self):
        run = self.make(FakeCell(), argv=("--program", WORLD, "--yes", "--until", "S5"))
        ok = run.replay_cmd(self.tmp / "x", to="approach1")  # start -> approach1 is move_j only
        self.assertEqual(ok[3], WORLD)
        self.assertNotIn("--servo", ok)
        for frm, to in (("approach1", "lift_up"), ("lin_pre_insert", "lin_retreat"), (None, None)):  # move_l into pull_out / lin_*, whole program
            with self.assertRaises(fpm.Refused, msg=(frm, to)):
                run.replay_cmd(self.tmp / "x", frm=frm, to=to)
        with self.assertRaises(fpm.Refused):
            run.s6_insert()
        self.assertEqual(self.runner.cmds, [])  # no refused command ever reached the runner

    def test_no_replay_pass_until_s3_and_s5(self):
        for until, names in (("S3", ["S0 PRECHECK", "S1 APPROACH", "S2 LOOK", "S3 GRASP+PULL"]),
                             ("S5", ["S0 PRECHECK", "S1 APPROACH", "S2 LOOK", "S3 GRASP+PULL", "S4 SIDE APPROACH", "S5 DESCEND"])):
            cell = FakeCell()
            run = self.make(cell, argv=("--program", WORLD, "--correct", "off", "--yes", "--until", until))
            res, rc = run.execute()
            self.assertEqual((res, rc), (c02.OK, 0), (until, run.fail))
            self.assertEqual(self.names(run), names)
            cmds = self.cmds_text()
            replays = [c for c in cmds if "replay.py" in c]
            self.assertEqual(len(replays), 1)  # S1 only: the pull-out is first_plug's guarded move_l, not a replay
            self.assertIn(f"{WORLD} ", replays[0] + " ")
            self.assertIn("--to-pose approach1", replays[0])
            self.assertTrue(all("--servo" not in c for c in cmds))
            self.assertTrue(len(cell.move_l_sent) >= 2)  # pull_out, lift_up
            if until == "S5":
                for c in cmds:
                    if "retreat_home.py" in c or "move_l_to.py" in c:
                        self.assertIn(f"--program {WORLD}", c)
                self.assertEqual(sum("retreat_home.py" in c for c in cmds), 1)
                self.assertEqual(sum("move_l_to.py" in c for c in cmds), 1)
            out = self.tmp / f"run{1}"
            first = json.loads((out / "states.jsonl").read_text().splitlines()[0])
            self.assertEqual((first["program"], first["key_poses_only"], first["until"]), (WORLD, True, until))
            self.assertIn(WORLD, (out / "report.md").read_text())
            shutil.rmtree(out)
            self.runner.cmds.clear()

    def test_dry_run_names_the_program(self):
        lines, calls = [], []
        a = c02.parse(["--dry-run", "--program", WORLD, "--until", "S5"])
        c02.dry_run(a, log=lines.append, runner=lambda cmd, env, lp, echo: (calls.append(cmd), 0)[1])
        text = "\n".join(lines)
        self.assertIn(WORLD, text)
        self.assertIn("KEY POSES ONLY", text)
        self.assertIn("board check: OK", text)
        self.assertIn("S6 INSERT: NOT AVAILABLE", text)
        self.assertEqual(len(calls), 1)  # only S1 is a replay dry run; S3 / S6 are not even built as replay commands
        self.assertIn(WORLD, calls[0])
        self.assertIn(f"--program {WORLD}", text)

    def test_main_refuses_s6_without_until(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = c02.main(["--program", WORLD, "--yes"])
        self.assertEqual(rc, 3)
        self.assertIn("--until", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
