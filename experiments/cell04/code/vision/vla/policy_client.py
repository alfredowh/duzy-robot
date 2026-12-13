#!/usr/bin/env python3
"""Laptop client of the GR00T policy server on the Brev instance (KIT-ADR-010 am.2). SHADOW MODE by default: it asks for an action chunk, checks every
point with guard.py, logs and saves the chunk, and sends NOTHING to the cell. No code path in this file can move the arm.

    brev port-forward vision-servo-l40s -p 5555:5555              # separate terminal; serve_policy.sh binds the server to 127.0.0.1 only
    ~/venvs/hack/bin/pip install msgpack pyzmq                     # once (msgpack is in none of the venvs yet)
    # from a recorded step of the intermediate (offline, no cell needed):
    ~/venvs/hack/bin/python policy_client.py --intermediate <inter> --episode <name> --step 40 --task "c02 pull plug ..."
    # live observation from the cell (reads state and images only; CELL_TOKEN from the environment):
    ~/venvs/hack/bin/python policy_client.py --cell <host> --task "c02 pull plug ..."

Wire format (n1.6 and n1.7; n1.5 is described at Gr00tClient): the one of gr00t/policy/server_client.py (n1.7-release; n1.6.1 has the same): msgpack, ndarrays as {"__ndarray_class__": True, "as_npy": <np.save bytes>},
request {"endpoint": "get_action", "data": {"observation": obs, "options": None}}, reply [action, info]; obs = {"video": {cam: (1,1,H,W,3) uint8 RGB},
"state": {"joints": (1,1,6) f32, "gripper": (1,1,1) f32}, "language": {"annotation.human.task_description": [[task]]}}; action = {"joints": (1,16,6),
"gripper": (1,16,1)} ABSOLUTE targets (the server's processor turns the relative joint actions back into absolute ones). Fewer dependencies than
importing gr00t's PolicyClient (that needs torch): only numpy, pyzmq, msgpack.

Image preprocessing MUST equal training: the dataset frames came from act/episodes_to_lerobot.py extract = the WHOLE camera frame squeezed to --size x --size
(default 224, cv2.INTER_AREA), RGB in the mp4. The cell's image_array() gives BGR in the camera's own frame size; this client squeezes it the same way and
swaps to RGB. (cell examples' as_recorded() centre-crops instead: do NOT use it here.)

GUARD (KIT-ADR-012): the policy returns JOINT targets, guard.check_target takes TCP poses. Every chunk point goes through the forward kinematics of
code/sim/world/world.py (World.fk_tcp, nominal UF850 URDF) and then guard.check_target(kind "correction"): the first point against the current TCP (and
the current pose), every next point against the previous one (the chaining train_act.py prescribes), the workspace box on every point. Checking every point
against the current pose with the 30 mm limit would reject normal 1 s chunks, so the chunk end vs the current pose uses kind "look" (0.25 m, 30 deg). One
reject drops the WHOLE chunk (nothing of it is used). The gripper width is clamped to [0, --max-width] separately (the guard does not cover it) and a joint
step above --max-joint-step-deg rejects the chunk too. guard.py limits are not changed here. A reject is logged to the guard reject log (--reject-log).

CLOSED LOOP IS NOT ENABLED. `--allow-closed-loop` is a hard gate (OpenLoopGate): it refuses unless
  - --open-loop-report points to a report.json of eval_open_loop.py that exists and parses,
  - its dataset_role is "heldout" and overlap_with_train is empty (an eval on training episodes proves nothing),
  - its checkpoint_id equals --checkpoint-id (the id serve_policy.sh printed for the checkpoint it serves),
  - the report has at least one episode and every per-joint mean rmse is <= --max-joint-rmse-deg and the gripper <= --max-gripper-rmse-m
    (both thresholds are REQUIRED with the flag: a person chooses them, there is no default).
Even when the gate passes, the arm-send path (send_to_arm) raises ClosedLoopNotWired: a person decides and wires the guarded targets into
code/cell/examples/policy_loop.py (Gr00tPolicyAdapter has that file's policy shape: (observation, task) -> (targets, gripper)), with someone at the
emergency stop. The gate result is only information in this commit.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import sys
import time
from dataclasses import dataclass, field

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))                     # guard.py
import guard  # noqa: E402  (KIT-ADR-012)
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim; the same guard for both)

LANG_KEY = "annotation.human.task_description"
CAMERAS = ("cam1", "cam2")
HORIZON = 16
# World.fk_tcp (nominal URDF) vs the controller's tcp_pose of the 56 taught key poses of both programs: max 12.5 mm, mean 5-6 mm, max 2.5 deg
# (test_policy_client.py measures it). The guard's 30 mm box margin covers it; a current-pose mismatch above this tolerance means a wrong model.
FK_TCP_TOLERANCE_M = 0.025


class ClosedLoopNotWired(RuntimeError):
    pass


class GateRefused(RuntimeError):
    pass


# ---------------------------------------------------------------- wire format (gr00t/policy/server_client.py, n1.7-release)
def _encode(obj):
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    return obj


def _decode(obj):
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj


def to_bytes(data):
    import msgpack
    return msgpack.packb(data, default=_encode)


def from_bytes(data):
    import msgpack
    return msgpack.unpackb(data, object_hook=_decode)


class Gr00tClient:
    """line n1.6 / n1.7: request {"endpoint": "get_action", "data": {"observation": obs, "options": None}}, reply [action, info], nested obs.
    line n1.5 (n1.5-release gr00t/eval/service.py): request {"endpoint": "get_action", "data": <flat obs>, "api_token": ...}, reply = the flat action dict
    ("action.joints": (B,16,6) for batched input); the flat obs has "video.cam1" etc. WRITTEN ONLY for n1.5."""
    def __init__(self, host="127.0.0.1", port=5555, timeout_ms=30000, line="n1.6", api_token=None):
        import zmq
        self._zmq = zmq
        self.host, self.port, self.timeout_ms, self.line, self.api_token = host, port, timeout_ms, line, api_token
        self.ctx = zmq.Context()
        self._open()

    def _open(self):
        z = self._zmq
        self.sock = self.ctx.socket(z.REQ)
        self.sock.setsockopt(z.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(z.SNDTIMEO, self.timeout_ms)
        self.sock.setsockopt(z.LINGER, 0)
        self.sock.connect(f"tcp://{self.host}:{self.port}")

    def call(self, endpoint, data=None):
        req = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        if self.api_token:
            req["api_token"] = self.api_token
        try:
            self.sock.send(to_bytes(req))
            msg = self.sock.recv()
        except self._zmq.error.Again:
            self.sock.close()
            self._open()                                  # a REQ socket that timed out is unusable
            raise TimeoutError(f"no answer from tcp://{self.host}:{self.port} in {self.timeout_ms} ms (port-forward and server running?)")
        resp = from_bytes(msg)
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"server error: {resp['error']}")
        return resp

    def ping(self):
        return self.call("ping")

    def get_action(self, observation):
        """returns {"joints": (1,H,6), "gripper": (1,H,1)} for every line"""
        if self.line == "n1.5":
            resp = self.call("get_action", flatten_observation(observation))
            return {k.removeprefix("action."): np.asarray(v) for k, v in resp.items() if k.startswith("action.")}
        resp = self.call("get_action", {"observation": observation, "options": None})
        return resp[0] if isinstance(resp, (list, tuple)) else resp
    # no kill(): the server's "kill" endpoint is deliberately not exposed by this client


# ---------------------------------------------------------------- observation
def preprocess_image(bgr, size=224):
    """BGR camera frame (any size) -> RGB uint8 (size, size, 3), the whole frame squeezed (= what episodes_to_lerobot.py wrote)"""
    import cv2
    a = np.asarray(bgr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"image shape {a.shape}, expected (H, W, 3)")
    return np.ascontiguousarray(cv2.cvtColor(cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))


def flatten_observation(obs):
    """nested observation (n1.6/n1.7) -> the flat dict of the n1.5 policy: video.<cam> (B,T,H,W,3), state.<k> (B,T,D), annotation.human.task_description [str]"""
    flat = {f"video.{k}": v for k, v in obs["video"].items()}
    flat.update({f"state.{k}": v for k, v in obs["state"].items()})
    flat[LANG_KEY] = [obs["language"][LANG_KEY][0][0]]           # a plain list of str, like the n1.5 example client (object arrays cannot be sent: np.save without pickle)
    return flat


def build_observation(images_rgb, joints, gripper_width, task):
    """images_rgb: {cam1: (H,W,3) uint8 RGB, cam2: ...}; joints (6,) rad; gripper_width m -> the batched observation of the server"""
    for c in CAMERAS:
        if c not in images_rgb:
            raise KeyError(f"camera {c} missing (the policy was trained on {CAMERAS})")
        if images_rgb[c].dtype != np.uint8:
            raise ValueError(f"{c}: dtype {images_rgb[c].dtype}, expected uint8")
    j = np.asarray(joints, np.float32).reshape(-1)
    if j.size != 6 or not np.isfinite(j).all():
        raise ValueError(f"joints {j} (need 6 finite values)")
    w = float(gripper_width)
    if not math.isfinite(w):
        raise ValueError("gripper width not finite")
    return {"video": {c: images_rgb[c][None, None] for c in CAMERAS},
            "state": {"joints": j[None, None, :], "gripper": np.array([[[w]]], np.float32)},
            "language": {LANG_KEY: [[task]]}}


# ---------------------------------------------------------------- guard on the chunk
def default_fk():
    """joints (rad) -> [x, y, z, qx, qy, qz, qw] in the base frame, metres (World.fk_tcp of code/sim/world; needs numpy, scipy, pyyaml)"""
    sys.path.insert(0, str(TASK_ROOT / "code" / "sim" / "world"))
    from world import World
    from scipy.spatial.transform import Rotation
    w = World.load()

    def fk(q):
        T = w.fk_tcp(np.asarray(q, float))
        return [*map(float, T[:3, 3]), *map(float, Rotation.from_matrix(T[:3, :3]).as_quat())]
    return fk


@dataclass
class ChunkResult:
    ok: bool
    reasons: list = field(default_factory=list)
    joints: np.ndarray | None = None          # (H, 6) the chunk, only when ok
    gripper: np.ndarray | None = None         # (H,) clamped widths, only when ok
    poses: list = field(default_factory=list)


def guard_chunk(joints_chunk, gripper_chunk, current_q, fk, current_tcp=None, max_width=0.085, max_joint_step_deg=10.0, execute=None,
                log=print, report_path=None, source="policy_client"):
    """joints_chunk (H,6) rad absolute, gripper_chunk (H,) m. ok only when EVERY point passes; any reject drops the whole chunk.
    current_tcp: the controller's TCP, used ONLY to refuse a kinematics mismatch (the checks use FK for every pose). execute: how many leading points the caller would use (default: all) for the chunk-end 'look' check."""
    jc = np.asarray(joints_chunk, float)
    gc = np.asarray(gripper_chunk, float).reshape(-1)
    reasons = []
    if jc.ndim != 2 or jc.shape[1] != 6 or len(gc) != len(jc) or len(jc) == 0:
        return ChunkResult(False, [f"chunk shapes joints {jc.shape} gripper {gc.shape}"])
    if not (np.isfinite(jc).all() and np.isfinite(gc).all()):
        return ChunkResult(False, ["chunk has non-finite values"])
    q0 = np.asarray(current_q, float)
    if not np.isfinite(q0).all() or q0.size != 6:
        return ChunkResult(False, ["current joints missing or not finite"])
    steps = np.degrees(np.abs(np.diff(np.vstack([q0, jc]), axis=0))).max(axis=1)
    if steps.max() > max_joint_step_deg:
        reasons.append(f"joint step {steps.max():.1f} deg at point {int(steps.argmax())} (limit {max_joint_step_deg:g} deg per point)")
    if gc.min() < -1e-6 or gc.max() > max_width:
        reasons.append(f"gripper width {gc.min():.4f}..{gc.max():.4f} m outside 0..{max_width:g}")
    cur = fk(q0)                                          # FK for the current pose too: same model, so the jump checks compare like with like
    if current_tcp is not None and len(current_tcp) >= 3:
        off = math.dist(cur[:3], current_tcp[:3])
        if off > FK_TCP_TOLERANCE_M:
            reasons.append(f"FK of the current joints is {off * 1000:.1f} mm from the controller TCP (limit {FK_TCP_TOLERANCE_M * 1000:.0f} mm): kinematics model does not match")
    poses, prev = [], cur
    for k, q in enumerate(jc):
        p = fk(q)
        poses.append(p)
        res = guard.check_target(p, prev, "correction", current_pose=cur if k == 0 else None)
        if not res.ok:
            reasons.append(f"point {k}: " + "; ".join(res.reasons))
            guard.report_reject(res, "correction", f"{source} point {k}", log, report_path)
        prev = p
    n = len(poses) if execute is None else max(1, min(execute, len(poses)))
    end = guard.check_target(poses[n - 1], cur, "look")
    if not end.ok:
        reasons.append(f"chunk end (point {n - 1}) vs current pose: " + "; ".join(end.reasons))
        guard.report_reject(end, "look", f"{source} chunk end", log, report_path)
    if reasons:
        return ChunkResult(False, reasons, poses=poses)
    return ChunkResult(True, [], jc, np.clip(gc, 0.0, max_width), poses)


# ---------------------------------------------------------------- the closed-loop gate
@dataclass
class OpenLoopGate:
    report_path: str | None
    checkpoint_id: str | None
    max_joint_rmse_deg: float | None
    max_gripper_rmse_m: float | None

    def check(self):
        """list of refusal reasons; empty = the gate is open (information only: send_to_arm still raises)"""
        why = []
        if self.max_joint_rmse_deg is None or self.max_gripper_rmse_m is None:
            why.append("--max-joint-rmse-deg and --max-gripper-rmse-m are required with --allow-closed-loop (a person chooses them)")
        if not self.checkpoint_id:
            why.append("--checkpoint-id is required (the id serve_policy.sh printed)")
        if not self.report_path:
            why.append("--open-loop-report is required")
            return why
        p = pathlib.Path(self.report_path)
        if not p.is_file():
            return why + [f"open-loop report {p} does not exist: run eval_open_loop.sh on the held-out episodes first"]
        try:
            rep = json.loads(p.read_text())
        except ValueError as e:
            return why + [f"open-loop report unreadable: {e}"]
        if rep.get("dataset_role") != "heldout":
            why.append(f"report covers dataset_role {rep.get('dataset_role')!r}, not 'heldout'")
        if rep.get("overlap_with_train"):
            why.append(f"report episodes overlap the training set: {rep['overlap_with_train']}")
        if not rep.get("episodes"):
            why.append("report lists no episodes")
        if self.checkpoint_id and rep.get("checkpoint_id") != self.checkpoint_id:
            why.append(f"report is for checkpoint {rep.get('checkpoint_id')!r}, not {self.checkpoint_id!r}")
        mean = rep.get("mean")
        if not mean:
            why.append("report has no mean metrics")
            return why
        if self.max_joint_rmse_deg is not None:
            for j, v in mean["rmse_deg_per_joint"].items():
                if not (v <= self.max_joint_rmse_deg):          # also catches NaN
                    why.append(f"{j} rmse {v:.2f} deg > {self.max_joint_rmse_deg:g} deg")
        if self.max_gripper_rmse_m is not None and not (mean["gripper_rmse_m"] <= self.max_gripper_rmse_m):
            why.append(f"gripper rmse {mean['gripper_rmse_m']:.4f} m > {self.max_gripper_rmse_m:g} m")
        return why

    def require(self):
        why = self.check()
        if why:
            raise GateRefused("closed loop refused: " + " | ".join(why))
        return True


def send_to_arm(*_a, **_k):
    raise ClosedLoopNotWired("nothing in this file moves the arm: a person decides whether the policy drives the cell and wires the guarded targets "
                             "into code/cell/examples/policy_loop.py with someone at the emergency stop (KIT-ADR-010 am.2, KIT-ADR-012)")


class Gr00tPolicyAdapter:
    """policy_loop.py's policy shape: __call__(observation, task) -> (targets, gripper). Constructing it requires the open gate; it still only
    RETURNS guarded targets (it never talks to the cell), and returns ([], None) on any guard reject so the caller holds."""

    def __init__(self, client, gate, fk, size=224, execute=8, log=print, report_path=None):
        gate.require()
        self.client, self.fk, self.size, self.execute, self.log, self.report_path = client, fk, size, execute, log, report_path

    def __call__(self, observation, task):
        imgs = {c: preprocess_image(observation["images"][c], self.size) for c in CAMERAS}
        q = observation["position"][:6]
        w = observation.get("gripper_width") or 0.0
        act = self.client.get_action(build_observation(imgs, q, w, task))
        res = guard_chunk(act["joints"][0], act["gripper"][0][:, 0], q, self.fk, observation.get("tcp_pose") or None, execute=self.execute,
                          log=self.log, report_path=self.report_path)
        if not res.ok:
            self.log("chunk dropped: " + " | ".join(res.reasons))
            return [], None
        return res.joints[: self.execute].tolist(), float(res.gripper[0])


# ---------------------------------------------------------------- observation sources
def observation_from_intermediate(inter, episode, step, size_hint=None):
    """one recorded step: images (RGB, as written by extract), joints, width"""
    import cv2
    d = pathlib.Path(inter) / episode
    z = np.load(d / "steps.npz")
    imgs = {}
    for c in CAMERAS:
        bgr = cv2.imread(str(d / c / f"{step:06d}.jpg"))
        if bgr is None:
            raise FileNotFoundError(d / c / f"{step:06d}.jpg")
        imgs[c] = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))        # already squeezed to size by extract: no second resize
    return imgs, z["joints"][step], float(z["width"][step]), z["action"][step:step + HORIZON]


def observation_from_cell(host, size):
    """state and images from the cell (READ ONLY: state(), gripper_state(), image_array()). Token from CELL_TOKEN.
    Backend sim (KIT-ADR-015 am.1): the SimCell (SIM_HOST / SIM_PORT), `host` is ignored."""
    sys.path.insert(0, str(TASK_ROOT / "code" / "cell" / "forgisx-cell-api"))
    from cell_api import Cell
    if backend.is_sim():
        cell = backend.cell(timeout_s=30.0)
    else:
        token = os.environ.get("CELL_TOKEN")
        if not token:
            raise SystemExit("set CELL_TOKEN (never put the token in a file)")
        cell = Cell(host, token)
    st = cell.state()
    imgs = {c: preprocess_image(cell.image_array(c), size) for c in CAMERAS}
    return imgs, np.asarray(st["position"][:6], float), float(cell.gripper_state()["width"]), list(st.get("tcp_pose") or [])


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="GR00T policy client, shadow mode (sends nothing to the arm)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--line", choices=["n1.5", "n1.6", "n1.7"], default="n1.6", help="GR00T line of the server (default n1.6)")
    ap.add_argument("--task", required=True, help="the task string of the training data (tasks.jsonl of the dataset)")
    ap.add_argument("--size", type=int, default=224, help="the --size of the extract step the dataset came from")
    ap.add_argument("--max-width", type=float, default=0.085)
    ap.add_argument("--max-joint-step-deg", type=float, default=10.0)
    ap.add_argument("--execute", type=int, default=8, help="leading chunk points a future loop would use")
    ap.add_argument("--reject-log", default=None)
    ap.add_argument("--out", default=None, help="save the answered chunk as .npz")
    ap.add_argument("--intermediate")
    ap.add_argument("--episode")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--cell", help="cell host: read the live state and images (read only)")
    ap.add_argument("--allow-closed-loop", action="store_true", help="evaluate the open-loop gate; NOTHING is sent to the arm even when it opens")
    ap.add_argument("--open-loop-report")
    ap.add_argument("--checkpoint-id")
    ap.add_argument("--max-joint-rmse-deg", type=float)
    ap.add_argument("--max-gripper-rmse-m", type=float)
    backend.add_cli(ap)
    a = ap.parse_args(argv)
    backend.apply_cli(a)

    if a.allow_closed_loop:
        gate = OpenLoopGate(a.open_loop_report, a.checkpoint_id, a.max_joint_rmse_deg, a.max_gripper_rmse_m)
        try:
            gate.require()
        except GateRefused as e:
            print(e, file=sys.stderr)
            return 3
        print("open-loop gate: open (information only). The arm is NOT driven by this client; see the module docstring.")
        try:
            send_to_arm()
        except ClosedLoopNotWired as e:
            print(f"NOT WIRED: {e}")
        return 4

    truth, tcp = None, None
    if a.intermediate:
        if not a.episode:
            ap.error("--episode is required with --intermediate")
        imgs, q, w, truth = observation_from_intermediate(a.intermediate, a.episode, a.step)
    elif a.cell or backend.is_sim():
        imgs, q, w, tcp = observation_from_cell(a.cell, a.size)
        tcp = tcp or None
    else:
        ap.error("give --intermediate/--episode/--step or --cell")
    client = Gr00tClient(a.host, a.port, line=a.line, api_token=os.environ.get("GR00T_API_TOKEN"))   # the n1.5 server's token, from the environment only
    t0 = time.time()
    act = client.get_action(build_observation(imgs, q, w, a.task))
    dt = time.time() - t0
    jc, gc = np.asarray(act["joints"])[0], np.asarray(act["gripper"])[0][:, 0]
    print(f"answered in {dt:.2f} s: joints {jc.shape} gripper {gc.shape}")
    res = guard_chunk(jc, gc, q, default_fk(), tcp, a.max_width, a.max_joint_step_deg, a.execute, report_path=a.reject_log,
                      source=f"policy_client[{backend.name()}]")
    print("guard: " + ("every point passed" if res.ok else "CHUNK DROPPED: " + " | ".join(res.reasons)))
    if truth is not None:
        n = min(len(truth), len(jc))
        print(f"rmse vs the recorded next {n} actions: joints {np.degrees(np.sqrt(((jc[:n] - truth[:n, :6]) ** 2).mean(0))).round(2)} deg")
    if a.out:
        np.savez(a.out, joints=jc, gripper=gc, guard_ok=res.ok, backend=backend.name(), source=backend.source())
    return 0 if res.ok else 5


if __name__ == "__main__":
    sys.exit(main())
