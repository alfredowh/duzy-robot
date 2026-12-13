"""Tests of backend.py and sim_fake.py (KIT-ADR-015 am.1): the switch, fail-closed sim, data tags, guard parity, the FakeSimCell protocol.
Offline, no robot. Run: ~/venvs/ml/bin/python -m unittest discover -s code/vision -p test_backend.py -t code/vision"""
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[1]
for p in (str(HERE), str(HERE / "adaptive"), str(TASK / "code" / "cell" / "forgisx-cell-api")):
    if p not in sys.path:
        sys.path.insert(0, p)
import backend  # noqa: E402

CLEAN = {k: v for k, v in os.environ.items() if not k.startswith(("VISION_BACKEND", "SIM_", "CELL_", "CAM_STREAM", "WORKSPACE_REF"))}


def env(**kw):
    """os.environ = the clean environment + kw (restored afterwards)"""
    return mock.patch.dict(os.environ, {**CLEAN, **kw}, clear=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Switch(unittest.TestCase):
    def test_default_is_cell(self):
        with env(CELL_TOKEN="t"):
            self.assertEqual(backend.name(), "cell")
            ep = backend.endpoint()
            self.assertEqual((ep["host"], ep["port"], ep["token"]), (backend.REAL_HOST, 5560, "t"))
            self.assertEqual(backend.stream_url(), "http://127.0.0.1:8091")
            self.assertEqual(backend.tag(), "")

    def test_invalid_value_refused(self):
        with env(VISION_BACKEND="isaac"):
            with self.assertRaises(backend.BackendError):
                backend.name()

    def test_sim_selects_simcell(self):
        with env(VISION_BACKEND="sim"):
            ep = backend.endpoint()
            self.assertEqual((ep["backend"], ep["host"], ep["port"], ep["token"]), ("sim", "127.0.0.1", 5561, "sim"))
            self.assertEqual(backend.stream_url(), "http://127.0.0.1:8092")
        with env(VISION_BACKEND="sim", SIM_HOST="10.0.0.5", SIM_PORT="7000", SIM_STREAM_PORT="7001", SIM_TOKEN="x"):
            ep = backend.endpoint()
            self.assertEqual((ep["host"], ep["port"], ep["token"]), ("10.0.0.5", 7000, "x"))
            self.assertEqual(backend.stream_url(), "http://10.0.0.5:7001")

    def test_cli_flag_sets_env(self):
        import argparse
        with env(CELL_TOKEN="REAL"):
            a = backend.add_cli(argparse.ArgumentParser()).parse_args(["--backend", "sim"])
            self.assertEqual(backend.apply_cli(a), "sim")
            self.assertEqual(os.environ["VISION_BACKEND"], "sim")
            self.assertNotIn("CELL_TOKEN", os.environ)
        with env():
            self.assertEqual(backend.preparse(["x", "--backend=sim"]), "sim")

    def test_cell_without_token_refused(self):
        with env():
            with self.assertRaises(backend.BackendError):
                backend.endpoint()


class FailClosed(unittest.TestCase):
    def test_sim_strips_real_token_and_host(self):
        with env(CELL_TOKEN="REAL", CELL_HOST="192.168.252.29"):
            backend.select("sim")
            self.assertNotIn("CELL_TOKEN", os.environ)
            self.assertNotIn("CELL_HOST", os.environ)

    def test_sim_import_strips_token_in_a_fresh_process(self):
        code = "import os, backend; print(os.environ.get('CELL_TOKEN'), os.environ.get('CELL_HOST'))"
        out = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True,
                             env={**CLEAN, "PYTHONPATH": str(HERE), "VISION_BACKEND": "sim", "CELL_TOKEN": "REAL", "CELL_HOST": "h"})
        self.assertEqual(out.stdout.strip(), "None None", out.stderr)

    def test_sim_refuses_real_cell_address(self):
        with env(VISION_BACKEND="sim", SIM_HOST=backend.REAL_HOST):
            with self.assertRaises(backend.BackendError):
                backend.endpoint()
        with env(VISION_BACKEND="sim", SIM_HOST="10.1.1.1", SIM_PORT="5560"):
            with self.assertRaises(backend.BackendError):
                backend.endpoint()

    def test_sim_ignores_cam_stream(self):
        with env(VISION_BACKEND="sim", CAM_STREAM="http://127.0.0.1:8091"):
            self.assertEqual(backend.stream_url(), "http://127.0.0.1:8092")

    def test_child_env_and_args(self):
        with env(VISION_BACKEND="sim", CAM_STREAM="http://127.0.0.1:8091"):
            e = backend.child_env({"CELL_TOKEN": "REAL", "CELL_HOST": "192.168.252.29", "CAM_STREAM": "x"})
            self.assertEqual((e["CELL_TOKEN"], e["CELL_HOST"], e["VISION_BACKEND"]), ("sim", "127.0.0.1", "sim"))
            self.assertNotIn("CAM_STREAM", e)
            self.assertEqual(backend.child_args(), ["--host", "127.0.0.1", "--port", "5561"])
        with env(CELL_TOKEN="REAL"):
            self.assertEqual(backend.child_env()["CELL_TOKEN"], "REAL")

    def test_workspace_clear_without_sim_reference_fails_closed(self):
        img = HERE / "autorun" / "refs" / "cam1_clear.jpg"
        with tempfile.TemporaryDirectory() as d:
            refs = pathlib.Path(d)
            with env(VISION_BACKEND="sim"):
                self.assertEqual(backend.ref_image("cam1_clear", refs), refs / "cam1_clear_sim.jpg")
            with env():
                self.assertEqual(backend.ref_image("cam1_clear", refs), refs / "cam1_clear.jpg")  # cell: the measured original
        if (HERE / "autorun" / "refs" / "cam1_clear_sim.jpg").is_file():
            self.skipTest("a sim reference exists")
        r = subprocess.run([sys.executable, str(HERE / "autorun" / "workspace_clear.py"), "--image", str(img)], capture_output=True, text=True,
                           env={**CLEAN, "VISION_BACKEND": "sim"})
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("NO REFERENCE", r.stdout)


class Tags(unittest.TestCase):
    def test_labels_and_state_dirs(self):
        import common as C
        from servo import jacobian as jac
        with env():
            self.assertEqual(backend.label("adaptive"), "adaptive")
            self.assertEqual(C.adaptive_dir().name, "adaptive")
            self.assertEqual(jac.jacobian_path("approach1").parent.name, "jacobians")
        with env(VISION_BACKEND="sim"):
            self.assertEqual(backend.label("adaptive"), "adaptive-sim")
            self.assertEqual(C.adaptive_dir().name, "adaptive-sim")
            self.assertEqual(jac.jacobian_path("approach1").parent.name, "jacobians-sim")
            self.assertEqual(backend.stamp({"a": 1}), {"a": 1, "backend": "sim"})
            self.assertEqual(backend.source(), "sim")

    def test_run_folder_names(self):
        sys.path.insert(0, str(TASK / "code" / "cell" / "tools"))
        import teach_record as tr
        with tempfile.TemporaryDirectory() as d:
            with env(VISION_BACKEND="sim"):
                p = pathlib.Path(str(tr.next_run_dir(pathlib.Path(d), backend.label("c02run"), "x")).rsplit("-x", 1)[0])
            self.assertIn("-c02run-sim-", p.name + "-")

    def test_learnlog_lines_and_c1_samples_carry_the_backend(self):
        import learnlog
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "rounds.jsonl"
            with env(VISION_BACKEND="sim"):
                learnlog.append_round(p, {"round_id": "r1", "outcome": "success", "c1_samples": [{"x": 1}]})
            with env():
                learnlog.append_round(p, {"round_id": "r2", "outcome": "success", "c1_samples": [{"x": 2}]})
            rows = learnlog.read_rounds(p)
            self.assertEqual([(r["backend"], r["source"]) for r in rows], [("sim", "sim"), ("cell", "real")])
            self.assertEqual([s["source"] for _, s in learnlog.c1_samples(rows)], ["sim", "real"])

    def test_episodes_root_per_backend(self):
        code = "import sys; sys.path.insert(0, 'record'); import record_episode as r; print(r.episodes_root().name)"
        for be, want in (("cell", "episodes_own"), ("sim", "episodes_own-sim")):
            out = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True,
                                 env={**CLEAN, "VISION_BACKEND": be})
            self.assertEqual(out.stdout.strip(), want, out.stderr)


GUARD_PROBE = r"""
import json, sys
sys.path.insert(0, ".")
import backend, guard
nom = [0.55, 0.0, 0.20, 0, 0, 0, 1]
targets = {"ok": nom, "jump": [0.60, 0.0, 0.20, 0, 0, 0, 1], "out_x": [0.90, 0.0, 0.20, 0, 0, 0, 1],
           "below_floor": [0.55, 0.0, -0.04, 0, 0, 0, 1], "nan": [float("nan")] * 3 + [0, 0, 0, 1]}
out = {"backend": backend.name(), "box": guard.WORKSPACE_BOX, "limits": guard.LIMITS}
for k, t in targets.items():
    for kind in ("correction", "look"):
        r = guard.check_target(t, nom, kind)
        out[f"{k}/{kind}"] = [r.ok, r.reasons]
print(json.dumps(out))
"""


class GuardParity(unittest.TestCase):
    def test_guard_rejects_identical_in_both_backends(self):
        res = {}
        for be in ("cell", "sim"):
            r = subprocess.run([sys.executable, "-c", GUARD_PROBE], cwd=HERE, capture_output=True, text=True,
                               env={**CLEAN, "VISION_BACKEND": be, "CELL_TOKEN": "t"})
            self.assertEqual(r.returncode, 0, r.stderr)
            res[be] = json.loads(r.stdout)
        self.assertEqual(res["cell"].pop("backend"), "cell")
        self.assertEqual(res["sim"].pop("backend"), "sim")
        self.assertEqual(res["cell"], res["sim"])
        self.assertFalse(res["sim"]["out_x/look"][0])
        self.assertFalse(res["sim"]["below_floor/look"][0])
        self.assertFalse(res["sim"]["jump/correction"][0])
        self.assertTrue(res["sim"]["ok/look"][0])


class FakeSim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sim_fake
        cls.port, cls.sport = free_port(), free_port()
        cls.sim = sim_fake.FakeSimCell(port=cls.port, stream_port=cls.sport, fps=10.0, time_scale=0.5).start()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def senv(self):
        return env(VISION_BACKEND="sim", SIM_PORT=str(self.port), SIM_STREAM_PORT=str(self.sport))

    def test_state_answers_while_a_move_blocks(self):
        import common as C
        with self.senv():
            c, c2 = backend.cell(timeout_s=5), backend.cell(timeout_s=5)
            q = list(c.state()["position"])
            q[0] += 0.05
            seen = []
            th = threading.Thread(target=lambda: seen.append(c.move_j(q, 0.15)))
            th.start()
            time.sleep(0.05)
            mid = c2.state()
            th.join(10)
            self.assertTrue(mid["moving"])
            self.assertEqual(seen, ["done"])
            self.assertFalse(c2.state()["moving"])
            c2.move_j(C.taught_poses()[C.HOVER]["joints"], 0.15)

    def test_grasp_frames_and_image(self):
        import common as C
        import cv2
        import numpy as np
        T = C.taught_poses()
        # the FakeSimCell serves frames of the REAL cam1: the column test needs the cell ROIs here (backend.cam1_params, sim = refs/sim)
        with self.senv(), mock.patch.object(backend, "cam1_params", lambda check, defaults: dict(defaults)):
            c = backend.cell(timeout_s=5)
            f = backend.frames()
            c.move_j(T[C.LOOK]["joints"], 0.15)
            self.assertEqual(c.gripper_move(0.0, 40)["grip_detected"], True)
            c.move_j(T[C.LIFT]["joints"], 0.15)
            data, meta = f.fresh_jpeg("cam1", timeout_s=5)
            self.assertEqual(meta["backend"], "sim")
            sys.path[:0] = [str(HERE / "autorun"), str(HERE / "servo"), str(HERE / "supervisor")]
            import op_check
            self.assertEqual(op_check.holder_column(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))["state"], "NOT_UPRIGHT")
            self.assertGreater(len(c.image("cam2")), 1000)
            c.move_j(T[C.LOOK]["joints"], 0.15)
            c.gripper_move(0.1, 20)
            self.assertEqual(self.sim.arm.plug, "holder")
            c.move_j(T[C.HOVER]["joints"], 0.15)
            data, _ = f.fresh_jpeg("cam1", timeout_s=5)
            self.assertEqual(op_check.holder_column(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))["state"], "UPRIGHT")

    def test_guard_reject_sends_nothing_to_the_sim(self):
        import guard
        with self.senv():
            c = backend.cell(timeout_s=5)
            n0 = len(self.sim.requests)
            cur = c.state()["tcp_pose"]
            bad = [0.95, 0.0, 0.2] + list(cur[3:7])
            res = guard.guarded_move_l(c, bad, 0.01, cur, "look", log=lambda *a: None, report_path=pathlib.Path(tempfile.mkdtemp()) / "r.jsonl")
            self.assertFalse(res.ok)
            self.assertNotIn("move_l", self.sim.requests[n0:])

    def test_protocol_errors_come_back_as_cell_errors(self):
        from cell_api import CellError
        with self.senv():
            c = backend.cell(timeout_s=5)
            with self.assertRaises(CellError):
                c.image("cam9")
            with self.assertRaises(CellError):
                c.servo_start()


class C02Replay(unittest.TestCase):
    def test_replay_gets_the_sim_address_only_in_sim(self):
        sys.path.insert(0, str(HERE / "solution" / "runtime"))
        import c02_run
        run = object.__new__(c02_run.C02Run)
        run.fp = types.SimpleNamespace(program_dir=TASK / "programs" / "pullplace-reference-j6short")
        run.out = pathlib.Path(tempfile.mkdtemp())
        with env(CELL_TOKEN="t"):
            cmd = run.replay_cmd(run.out / "r")
            self.assertNotIn("--host", cmd)
        with env(VISION_BACKEND="sim"):
            cmd = run.replay_cmd(run.out / "r", record=True)
            self.assertEqual(cmd[-4:], ["--host", "127.0.0.1", "--port", "5561"])
            self.assertIn("--no-cell-record", cmd)  # the SimCell has no record_start / record_stop



class Cam1PerBackend(unittest.TestCase):
    """coordinator decision 2026-12-13: per-backend cam1 ROIs / references (seg_check, holder_numeric, op_check column test) from one place,
    backend.cam1_params; the cell values, files and outputs stay byte-identical"""
    CELL_FILES = {
        "solution/runtime/refs/cam1_r1_0_start.jpg": "541f45517136d106a31d3e0aff52099c02e598d0f813a21fe4160a4fa626f505",
        "solution/runtime/refs/cam1_r1_1_lift_up.jpg": "567bbb241ee82af80fae63fdae3ed083951f4d6e0dafd05fadf4a0823ae1c18a",
        "solution/runtime/refs/cam1_r2_0_start.jpg": "3ef57ca386508e58f2c825e2235847d653db37d009848d3342984c38feb98c67",
        "solution/runtime/refs/cam1_r2_1_lift_up.jpg": "cdb6d98d571831ca853b981a491b60a63f566ed23db81f79fb3c7e35cf6d9dcd",
        "autorun/refs/holder_column_bg.png": "8b24999a25d45a2ec0c49c754f5c45128f8e50493efe8f9f4dfc9cab143dd093",
        "autorun/refs/cam1_clear.jpg": "f231933a432874ffb7ae43c258f1650d1834afed55c18c893e353fe3abac33b4",
    }
    # outputs of the code BEFORE the change (git HEAD b36c1bb) on two real cam1 frames, cell backend
    PINNED = {"cam1_r1_0_start.jpg": {"col": {"body_x": 615, "changed": 0.102, "gx_gy": 0.86, "state": "NOT_UPRIGHT", "strip": 0.225, "strip_x": 637},
                                      "seg": {"holder": {"d_empty": 13.62, "d_full_min": 0.0, "plug_present": True, "threshold": 6.5, "state": "FULL", "ratio": 99.0},
                                              "path": {"blob_px": 0, "path_free": True, "threshold": 1500}}},
              "cam1_r2_1_lift_up.jpg": {"col": {"body_x": 600, "changed": 0.011, "gx_gy": 0.86, "state": "NOT_UPRIGHT", "strip": 0.043, "strip_x": 645},
                                        "seg": {"holder": {"d_empty": 0.0, "d_full_min": 12.72, "plug_present": False, "threshold": 6.5, "state": "EMPTY", "ratio": 0.0},
                                                "path": {"blob_px": 0, "path_free": True, "threshold": 1500}}}}

    @classmethod
    def setUpClass(cls):
        for p in (HERE / "solution" / "runtime", HERE / "autorun"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import op_check
        import seg_check
        cls.seg, cls.oc = seg_check, op_check

    def test_cell_files_unchanged(self):
        import hashlib
        for rel, sha in self.CELL_FILES.items():
            self.assertEqual(hashlib.sha256((HERE / rel).read_bytes()).hexdigest(), sha, rel)

    def test_cell_params_are_the_constants(self):
        with env(CELL_TOKEN="t"):
            p = self.seg.params()
            self.assertEqual(p["HOLDER_ROI"], (1230, 290, 1440, 500))
            self.assertEqual(p["BOARD_ROI"], (900, 360, 1560, 1120))
            self.assertEqual((p["REF_SIZE"], p["PRESENT_MIN"], p["BLOB_MAX_PX"], p["DIFF_THR"]), ((1920, 1200), 6.5, 1500, 35))
            self.assertEqual(pathlib.Path(p["REFS_DIR"]), HERE / "solution" / "runtime" / "refs")
            c = self.oc.column_params()
            self.assertEqual((c["COL_ROI"], c["COL_X"], c["CAM1_SIZE"]), ((100, 185, 600, 700), (638, 670), (960, 600)))  # COL_X 670: 90b2cbf (real-cell finding)
            self.assertEqual((c["COL_DIFF"], c["COL_WIN"], c["COL_STRIP_MIN"], c["COL_GXGY_MIN"], c["COL_OCCLUDED"]), (25, 12, 0.8, 1.3, 0.35))
            self.assertEqual(pathlib.Path(c["REFS_DIR"]) / c["BG"], HERE / "autorun" / "refs" / "holder_column_bg.png")
            import workspace_clear
            w = workspace_clear.params()
            self.assertEqual((w["ROI"], w["SKIN_ROI"], w["DIFF_MAX"], w["SKIN_MAX"]), ((300, 570, 430, 820), (150, 590, 300, 900), 12.0, 8000))

    def test_sim_roi_file_in_repo_is_complete(self):
        with env(VISION_BACKEND="sim"):
            for check in ("seg_check", "holder_column", "workspace_clear"):
                self.assertIsInstance(backend.cam1_params(check, {}), dict)
            p = self.seg.params()
            for n in p["EMPTY_REFS"] + p["FULL_REFS"]:
                self.assertTrue((pathlib.Path(p["REFS_DIR"]) / n).is_file(), n)
            c = self.oc.column_params()
            self.assertTrue((pathlib.Path(c["REFS_DIR"]) / c["BG"]).is_file())

    def test_cell_outputs_pinned(self):
        import cv2
        with env(CELL_TOKEN="t"):
            for f, want in self.PINNED.items():
                im = cv2.imread(str(HERE / "solution" / "runtime" / "refs" / f))
                self.assertEqual(json.loads(json.dumps({"seg": self.seg.check(im), "col": self.oc.holder_column(im)})), want, f)

    def test_sim_without_roi_file_fails_closed(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d, env(VISION_BACKEND="sim"), mock.patch.object(backend, "REFS", pathlib.Path(d)):
            with self.assertRaises(backend.BackendError):
                self.seg.params()
            self.assertEqual(self.oc.holder_column(np.zeros((600, 960, 3), np.uint8))["state"], "NO_REFERENCE")
            r = self.oc.holder_upright("before_round", np.zeros((600, 960, 3), np.uint8), attempt=2)
            self.assertEqual(r["decision"], "abort")  # unknown hard check on attempt 2: abort, never proceed

    def test_sim_roi_file_overrides(self):
        with tempfile.TemporaryDirectory() as d, env(VISION_BACKEND="sim"), mock.patch.object(backend, "REFS", pathlib.Path(d)):
            (pathlib.Path(d) / "sim").mkdir()
            (pathlib.Path(d) / "sim" / "roi_sim.json").write_text(json.dumps({
                "seg_check": {"HOLDER_ROI": [1, 2, 3, 4], "REF_SIZE": [960, 600], "EMPTY_REFS": ["e.jpg"], "_note": "x"},
                "holder_column": {"COL_ROI": [5, 6, 7, 8], "BG": "bg.png"}}))
            p = self.seg.params()
            self.assertEqual((p["HOLDER_ROI"], p["REF_SIZE"], p["EMPTY_REFS"]), ((1, 2, 3, 4), (960, 600), ("e.jpg",)))
            self.assertEqual(p["BOARD_ROI"], (900, 360, 1560, 1120))  # not given: the default
            self.assertNotIn("_note", p)
            self.assertEqual(pathlib.Path(p["REFS_DIR"]), pathlib.Path(d) / "sim")
            self.assertEqual(self.oc.column_params()["COL_ROI"], (5, 6, 7, 8))

if __name__ == "__main__":
    unittest.main()
