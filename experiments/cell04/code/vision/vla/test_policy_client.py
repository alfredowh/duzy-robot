"""Offline tests of policy_client.py and eval_open_loop.py (pure parts). No GR00T, no Brev, no cell.
Run: PYTHONPATH=<dir with msgpack> ~/venvs/hack/bin/python code/vision/vla/test_policy_client.py   (numpy scipy yaml cv2 zmq in ~/venvs/hack; msgpack is
installed by `pip install msgpack`; the wire tests skip with a message when it is missing)."""
import json
import pathlib
import sys
import tempfile
import threading
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_open_loop as ev  # noqa: E402
import policy_client as pc  # noqa: E402

try:
    import msgpack  # noqa: F401
    import zmq  # noqa: F401
    WIRE = True
except ImportError:
    WIRE = False
TASK = HERE.parents[2]
PROGRAMS = [TASK / "programs/pullplace-reference", TASK / "programs/pullplace-reference-run5b"]
TMP = pathlib.Path(tempfile.mkdtemp())


def quiet(*_a):
    pass


def fake_fk_line(q):
    """a fake kinematics: x = 0.5 + joint1, y = joint2, z = 0.2 + joint3; identity orientation (inside the box for small q)"""
    return [0.5 + q[0], q[1], 0.2 + q[2], 0, 0, 0, 1]


def good_report(**kw):
    rep = {"checkpoint_id": "checkpoint-2000-abc", "dataset_role": "heldout", "episodes": ["e1", "e2"], "overlap_with_train": [],
           "mean": {"rmse_deg_per_joint": {f"joint{i + 1}": 1.0 for i in range(6)}, "gripper_rmse_m": 0.003}}
    rep.update(kw)
    p = TMP / f"rep{len(list(TMP.iterdir()))}.json"
    p.write_text(json.dumps(rep))
    return str(p)


def gate(path, cid="checkpoint-2000-abc", j=3.0, g=0.01):
    return pc.OpenLoopGate(path, cid, j, g)


class Gate(unittest.TestCase):
    def test_open_only_for_a_good_heldout_report(self):
        self.assertEqual(gate(good_report()).check(), [])

    def test_refusals(self):
        cases = {
            "missing report": gate(str(TMP / "nope.json")),
            "no report arg": gate(None),
            "train role": gate(good_report(dataset_role="train")),
            "overlap": gate(good_report(overlap_with_train=["e1"])),
            "no episodes": gate(good_report(episodes=[])),
            "other checkpoint": gate(good_report(checkpoint_id="checkpoint-500-zzz")),
            "joint over threshold": gate(good_report(mean={"rmse_deg_per_joint": {"joint1": 9.0}, "gripper_rmse_m": 0.001})),
            "gripper over threshold": gate(good_report(mean={"rmse_deg_per_joint": {"joint1": 1.0}, "gripper_rmse_m": 0.5})),
            "nan": gate(good_report(mean={"rmse_deg_per_joint": {"joint1": float("nan")}, "gripper_rmse_m": 0.001})),
            "no thresholds": pc.OpenLoopGate(good_report(), "checkpoint-2000-abc", None, None),
            "no checkpoint id": pc.OpenLoopGate(good_report(), None, 3.0, 0.01),
        }
        for name, g in cases.items():
            self.assertTrue(g.check(), name)
            with self.assertRaises(pc.GateRefused, msg=name):
                g.require()
        bad = TMP / "bad.json"
        bad.write_text("{not json")
        self.assertTrue(gate(str(bad)).check())

    def test_send_to_arm_always_raises_and_adapter_needs_gate(self):
        with self.assertRaises(pc.ClosedLoopNotWired):
            pc.send_to_arm([0] * 6)
        with self.assertRaises(pc.GateRefused):
            pc.Gr00tPolicyAdapter(None, gate(str(TMP / "nope.json")), fake_fk_line)

    def test_cli_flag_refuses_and_even_open_gate_does_not_move(self):
        self.assertEqual(pc.main(["--task", "t", "--allow-closed-loop"]), 3)
        self.assertEqual(pc.main(["--task", "t", "--allow-closed-loop", "--open-loop-report", good_report(), "--checkpoint-id", "checkpoint-2000-abc",
                                  "--max-joint-rmse-deg", "3", "--max-gripper-rmse-m", "0.01"]), 4)
        self.assertEqual(pc.main(["--task", "t", "--allow-closed-loop", "--open-loop-report", good_report(dataset_role="train"), "--checkpoint-id",
                                  "checkpoint-2000-abc", "--max-joint-rmse-deg", "3", "--max-gripper-rmse-m", "0.01"]), 3)

    def test_source_has_no_cell_motion_calls(self):
        src = (HERE / "policy_client.py").read_text()
        for word in ("move_l(", "move_j(", ".servo(", "servo_batch", "guarded_move_l(", "record_start"):
            self.assertNotIn(word, src, word)


class Guard(unittest.TestCase):
    q0 = np.zeros(6)

    def chunk(self, step=0.002, n=16):
        return np.array([[step * (k + 1), 0, 0, 0, 0, 0] for k in range(n)], float)

    def run_chunk(self, jc, gc=None, fk=fake_fk_line, **kw):
        gc = np.full(len(jc), 0.05) if gc is None else gc
        return pc.guard_chunk(jc, gc, self.q0, fk, log=quiet, report_path=TMP / "rejects.jsonl", **kw)

    def test_small_chunk_passes(self):
        r = self.run_chunk(self.chunk())
        self.assertTrue(r.ok, r.reasons)
        self.assertEqual(r.joints.shape, (16, 6))
        self.assertEqual(len(r.poses), 16)

    def test_one_bad_point_drops_the_whole_chunk(self):
        jc = self.chunk()
        jc[9, 0] = 0.40                                  # jump of 0.40 rad (23 deg): joint-step limit AND 30 mm jump
        r = self.run_chunk(jc)
        self.assertFalse(r.ok)
        self.assertIsNone(r.joints)
        self.assertTrue(any("joint step" in x for x in r.reasons))

    def test_box_violation_with_small_steps(self):
        far = lambda q: [0.9 if q[0] > 0.01 else 0.5, 0, 0.2, 0, 0, 0, 1]     # noqa: E731  x leaves the box at point 5 (jump too, both reasons count)
        r = self.run_chunk(self.chunk(), fk=far)
        self.assertFalse(r.ok)
        self.assertTrue(any("outside the workspace box" in x for x in r.reasons))

    def test_chunk_end_must_stay_within_look_limit(self):
        # 16 points of 25 mm each: every step passes the 30 mm jump check but the end is 0.4 m away (> 0.25 m 'look')
        r = self.run_chunk(self.chunk(step=0.025), max_joint_step_deg=10.0)
        self.assertFalse(r.ok)
        self.assertTrue(any("chunk end" in x for x in r.reasons), r.reasons)

    def test_gripper_range_and_nonfinite(self):
        self.assertFalse(self.run_chunk(self.chunk(), np.full(16, 0.2)).ok)
        self.assertFalse(self.run_chunk(self.chunk(), np.full(16, -0.01)).ok)
        bad = self.chunk()
        bad[3, 2] = float("nan")
        self.assertFalse(self.run_chunk(bad).ok)
        self.assertFalse(self.run_chunk(np.zeros((0, 6)), np.zeros(0)).ok)

    def test_controller_tcp_mismatch_rejects(self):
        r = self.run_chunk(self.chunk(), current_tcp=[0.5 + 0.1, 0, 0.2, 0, 0, 0, 1])
        self.assertFalse(r.ok)
        self.assertTrue(any("kinematics" in x for x in r.reasons))

    def test_reject_is_logged(self):
        log = TMP / "rejects2.jsonl"
        pc.guard_chunk(self.chunk(step=0.5, n=3), np.full(3, 0.05), self.q0, fake_fk_line, log=quiet, report_path=log)
        self.assertTrue(log.is_file() and log.read_text().strip())


class Fk(unittest.TestCase):
    def test_world_fk_vs_taught_tcp_poses(self):
        try:
            fk = pc.default_fk()
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"world.py needs numpy, scipy, pyyaml: {e}")
        worst_mm, worst_deg, n = 0.0, 0.0, 0
        for prog in PROGRAMS:
            for it in json.loads((prog / "key_poses.json").read_text())["items"]:
                if it.get("joints") and it.get("tcp_pose"):
                    p = fk(it["joints"][:6])
                    t = it["tcp_pose"]
                    worst_mm = max(worst_mm, 1000 * float(np.linalg.norm(np.array(p[:3]) - np.array(t[:3]))))
                    worst_deg = max(worst_deg, pc.guard.rotation_deg(p[3:], t[3:7]))
                    n += 1
        self.assertGreater(n, 20)
        print(f"\nFK vs taught tcp_pose over {n} poses: worst {worst_mm:.1f} mm, {worst_deg:.1f} deg")
        self.assertLess(worst_mm, pc.FK_TCP_TOLERANCE_M * 1000)
        self.assertLess(worst_deg, 5.0)

    def test_taught_trajectory_slice_passes_the_guard(self):
        try:
            fk = pc.default_fk()
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"world.py needs numpy, scipy, pyyaml: {e}")
        items = [i for i in json.loads((PROGRAMS[0] / "key_poses.json").read_text())["items"] if i.get("joints")]
        q = np.array(items[0]["joints"][:6], float)
        jc = np.array([q + np.array([0.001 * (k + 1), 0, 0, 0, 0, 0]) for k in range(16)])
        r = pc.guard_chunk(jc, np.full(16, 0.04), q, fk, current_tcp=items[0]["tcp_pose"][:3], log=quiet, report_path=TMP / "r3.jsonl")
        self.assertTrue(r.ok, r.reasons)


class Obs(unittest.TestCase):
    def test_preprocess_squeezes_whole_frame_and_swaps_to_rgb(self):
        bgr = np.zeros((1200, 1920, 3), np.uint8)
        bgr[..., 0] = 200                                # blue channel in BGR
        out = pc.preprocess_image(bgr, 224)
        self.assertEqual(out.shape, (224, 224, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[..., 2].mean()), 200)   # blue is the last channel in RGB
        self.assertEqual(int(out[..., 0].mean()), 0)

    def test_build_observation_shapes(self):
        im = {c: np.zeros((224, 224, 3), np.uint8) for c in pc.CAMERAS}
        o = pc.build_observation(im, np.zeros(6), 0.04, "task x")
        self.assertEqual(o["video"]["cam1"].shape, (1, 1, 224, 224, 3))
        self.assertEqual(o["state"]["joints"].shape, (1, 1, 6))
        self.assertEqual(o["state"]["joints"].dtype, np.float32)
        self.assertEqual(o["state"]["gripper"].shape, (1, 1, 1))
        self.assertEqual(o["language"], {pc.LANG_KEY: [["task x"]]})
        with self.assertRaises(KeyError):
            pc.build_observation({"cam1": im["cam1"]}, np.zeros(6), 0.0, "t")
        with self.assertRaises(ValueError):
            pc.build_observation(im, np.zeros(5), 0.0, "t")


@unittest.skipUnless(WIRE, "msgpack/pyzmq missing: wire round trip not tested (pip install msgpack pyzmq)")
class Wire(unittest.TestCase):
    def test_round_trip_with_a_fake_server(self):
        import zmq
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        seen = {}

        def serve():
            for _ in range(2):
                req = pc.from_bytes(sock.recv())
                seen.setdefault("reqs", []).append(req)
                if req["endpoint"] == "ping":
                    sock.send(pc.to_bytes({"status": "ok"}))
                else:
                    sock.send(pc.to_bytes([{"joints": np.zeros((1, 16, 6), np.float32), "gripper": np.full((1, 16, 1), 0.04, np.float32)}, {}]))

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        c = pc.Gr00tClient("127.0.0.1", port, timeout_ms=5000)
        self.assertEqual(c.ping()["status"], "ok")
        im = {k: np.zeros((8, 8, 3), np.uint8) for k in pc.CAMERAS}
        act = c.get_action(pc.build_observation(im, np.zeros(6), 0.05, "t"))
        t.join(5)
        self.assertEqual(act["joints"].shape, (1, 16, 6))
        req = seen["reqs"][1]
        self.assertEqual(req["endpoint"], "get_action")
        self.assertIsNone(req["data"]["options"])
        self.assertEqual(req["data"]["observation"]["video"]["cam2"].shape, (1, 1, 8, 8, 3))
        self.assertEqual(req["data"]["observation"]["language"][pc.LANG_KEY], [["t"]])
        self.assertFalse(hasattr(c, "kill"))

    def test_timeout_raises_and_socket_recovers(self):
        c = pc.Gr00tClient("127.0.0.1", 59999, timeout_ms=200)
        with self.assertRaises(TimeoutError):
            c.ping()


@unittest.skipUnless(WIRE, "msgpack/pyzmq missing: wire round trip not tested (pip install msgpack pyzmq)")
class WireN15(unittest.TestCase):
    def test_flat_observation_token_and_flat_reply(self):
        import zmq
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        seen = {}

        def serve():
            req = pc.from_bytes(sock.recv())
            seen["req"] = req
            sock.send(pc.to_bytes({"action.joints": np.zeros((1, 16, 6), np.float32), "action.gripper": np.full((1, 16, 1), 0.04, np.float32)}))

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        c = pc.Gr00tClient("127.0.0.1", port, timeout_ms=5000, line="n1.5", api_token="tok")
        im = {k: np.zeros((8, 8, 3), np.uint8) for k in pc.CAMERAS}
        act = c.get_action(pc.build_observation(im, np.zeros(6), 0.05, "t"))
        t.join(5)
        self.assertEqual(act["joints"].shape, (1, 16, 6))
        req = seen["req"]
        self.assertEqual(req["endpoint"], "get_action")
        self.assertEqual(req["api_token"], "tok")
        d = req["data"]                                              # flat: no "observation" wrapper
        self.assertEqual(d["video.cam1"].shape, (1, 1, 8, 8, 3))
        self.assertEqual(d["state.joints"].shape, (1, 1, 6))
        self.assertEqual(d[pc.LANG_KEY], ["t"])


class Lines(unittest.TestCase):
    """the per-line table of _vla_env.sh and the files each line needs"""
    def env(self, line):
        import subprocess
        r = subprocess.run(["bash", "-c", f'GR00T_LINE={line} VLA_ROOT=/x/v; . {HERE}/_vla_env.sh; echo "$GR00T_TAG|$BASE_MODEL|$NEEDS_HF_TOKEN|$REPO|$CKPT_DIR|$EMBODIMENT"'],
                           capture_output=True, text=True)
        return r.returncode, r.stdout.strip(), r.stderr
    def test_table(self):
        self.assertEqual(self.env("n1.6")[1], "n1.6.1-release|nvidia/GR00T-N1.6-3B|0|/x/v/Isaac-GR00T-n1.6|/x/v/ckpt/n1.6|NEW_EMBODIMENT")
        self.assertEqual(self.env("n1.5")[1], "n1.5-release|nvidia/GR00T-N1.5-3B|0|/x/v/Isaac-GR00T-n1.5|/x/v/ckpt/n1.5|new_embodiment")
        self.assertEqual(self.env("n1.7")[1], "n1.7-release|nvidia/GR00T-N1.7-3B|1|/x/v/Isaac-GR00T-n1.7|/x/v/ckpt/n1.7|NEW_EMBODIMENT")
        self.assertNotEqual(self.env("n9")[0], 0)

    def test_default_line_is_token_free(self):
        import subprocess
        r = subprocess.run(["bash", "-c", f'unset GR00T_LINE; . {HERE}/_vla_env.sh; echo "$GR00T_LINE $NEEDS_HF_TOKEN"'], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "n1.6 0")

    def test_n17_setup_refuses_without_token_and_n16_does_not_ask(self):
        import subprocess, os
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        r17 = subprocess.run(["bash", str(HERE / "setup_brev.sh")], env={**env, "GR00T_LINE": "n1.7", "VLA_ROOT": str(TMP / "v17")}, capture_output=True, text=True)
        self.assertTrue("HF_TOKEN" in r17.stderr or "nvidia-smi" in r17.stderr, r17.stderr)    # no GPU on the laptop: either refusal is fine, never a token prompt
        d16 = subprocess.run(["bash", str(HERE / "setup_brev.sh"), "--dry-run"], env={**env, "GR00T_LINE": "n1.6", "VLA_ROOT": str(TMP / "v16")}, capture_output=True, text=True)
        self.assertNotIn("needs HF_TOKEN", d16.stderr)

    def test_python_files_compile_and_reference_the_right_keys(self):
        import py_compile
        for f in ("cell04_gr00t_config.py", "cell04_n15_data_config.py", "stats_cli.py", "eval_open_loop.py", "policy_client.py", "prepare_dataset.py"):
            py_compile.compile(str(HERE / f), doraise=True)
        n15 = (HERE / "cell04_n15_data_config.py").read_text()
        for k in ("video.cam1", "video.cam2", "state.joints", "state.gripper", "action.joints", "action.gripper", "annotation.human.task_description"):
            self.assertIn(f'"{k}"', n15)
        self.assertIn("range(16)", n15)


class EvalReport(unittest.TestCase):
    def test_metrics_per_joint(self):
        gt = np.zeros((20, 7))
        pred = gt.copy()
        pred[:, 2] += np.radians(2.0)
        pred[:, 6] += 0.01
        m = ev.compute_metrics(gt, pred)
        self.assertAlmostEqual(m["rmse_deg_per_joint"]["joint3"], 2.0, places=6)
        self.assertAlmostEqual(m["rmse_deg_per_joint"]["joint1"], 0.0)
        self.assertAlmostEqual(m["gripper_rmse_m"], 0.01)
        with self.assertRaises(ValueError):
            ev.compute_metrics(gt, pred[:, :6])

    def test_report_roles_and_gate_roundtrip(self):
        split = {"train_dir": "train", "heldout_dir": "heldout", "train": ["a", "b", "c"], "heldout": ["d", "e"]}
        per = [ev.compute_metrics(np.zeros((20, 7)), np.zeros((20, 7)))]
        rep = ev.build_report("/x/checkpoint-2000", "checkpoint-2000-abc", "/data/heldout", split, [0, 1], per, 16)
        self.assertEqual((rep["dataset_role"], rep["episodes"], rep["overlap_with_train"]), ("heldout", ["d", "e"], []))
        p = TMP / "real_report.json"
        p.write_text(json.dumps(rep))
        self.assertEqual(gate(str(p)).check(), [])                      # the report this script writes opens the gate (thresholds permitting)
        rep_t = ev.build_report("/x/checkpoint-2000", "checkpoint-2000-abc", "/data/train", split, [0], per, 16)
        self.assertEqual(rep_t["dataset_role"], "train")
        p.write_text(json.dumps(rep_t))
        self.assertTrue(gate(str(p)).check())
        rep_u = ev.build_report("/x/c", "c-1", "/data/other", split, [0], per, 16)
        self.assertEqual(rep_u["dataset_role"], "unknown")

    def test_ckpt_id(self):
        import ckpt_id
        d = TMP / "checkpoint-5"
        d.mkdir()
        with self.assertRaises(ValueError):
            ckpt_id.checkpoint_id(d)
        (d / "config.json").write_text("{}")
        a = ckpt_id.checkpoint_id(d)
        (d / "config.json").write_text('{"a": 1}')
        self.assertNotEqual(a, ckpt_id.checkpoint_id(d))
        self.assertTrue(a.startswith("checkpoint-5-"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
