#!/usr/bin/env python3
"""SimCell: a cell_api-compatible gateway for cell 04 in Isaac Sim (C12, KIT-ADR-015 am.1, interface agreed with vision-servo).

The UNMODIFIED cell_api.Cell("127.0.0.1", "sim", port=5561) drives it; our programs switch with CELL_HOST / port or
VISION_BACKEND=sim. Protocol: code/cell/forgisx-cell-api/cell_api/protocol.py (REQ -> one reply; image: [reply, jpeg]).

Arm model: kinematic UF850 (nominal URDF FK + TCP offset of code/sim/world), joint moves interpolated at the commanded
speed, linear moves by damped-least-squares IK along the straight TCP line. Every state change goes by UDP to sim_server.py
(Isaac Sim), which renders cam1/cam2; image() returns those frames. Moves block until done, like the real cell.

Guard (KIT-ADR-012, active in the sim as on the cell): a move is refused when its target TCP is below the table + 10 mm,
outside the cell box, outside the joint limits, faster than the cell caps (1.0 rad/s, 0.25 m/s), or when a move_l target is
more than 0.25 m from the current TCP. A refusal is an error reply; nothing moves.

    ~/isaacsim-c12/env/bin/python code/sim/brev/simcell_gateway.py [--port 5561] [--sim-udp 127.0.0.1:5570] [--frames http://127.0.0.1:8092]
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import zmq
from scipy.spatial.transform import Rotation as R, Slerp

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]
sys.path.insert(0, str(TASK / "code/sim/world"))
from world import World, fk_flange, make_T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bind", default="127.0.0.1")
ap.add_argument("--port", type=int, default=5561)
ap.add_argument("--sim-udp", default="127.0.0.1:5570")
ap.add_argument("--frames", default="http://127.0.0.1:8092")
ap.add_argument("--rate", type=float, default=50.0, help="state updates to the sim per second during a move")
ap.add_argument("--anchor", choices=("rigid", "nearest"), default="rigid",
                help="reported TCP = T_fix @ FK (rigid, the sim's own physical TCP in the real base frame; default) or the old "
                     "nearest-taught-pose correction (discontinuous between poses)")
ap.add_argument("--time-scale", type=float, default=1.0, help=">1 runs moves faster than real time")
args = ap.parse_args()

w = World.load()
TCP = w.tcp_offset
LIM = np.array([[-6.283, 6.283], [-2.304, 2.304], [-4.224, 0.061], [-6.283, 6.283], [-2.164, 2.164], [-6.283, 6.283]])
TABLE_Z = float(w.T("base", "table")[2, 3])
GUARD = {"z_min": TABLE_Z + 0.010, "box_min": (0.10, -0.60, TABLE_Z + 0.010), "box_max": (0.95, 0.60, 0.80),
         "max_joint_speed": 1.0, "max_tool_speed": 0.25, "max_l_jump": 0.25}
DEFAULT_J_SPEED, DEFAULT_L_SPEED = 0.3, 0.05


def log(*a):
    print(time.strftime("%H:%M:%S"), "[simcell]", *a, flush=True)


def tcp_of(q):
    return fk_flange(q) @ TCP


# Anchoring (--anchor nearest, the old default; now --anchor rigid by default, see corr()): the controller's TCP differs from the nominal URDF FK by
# 1-13 mm (factory kinematic calibration). The TCP SimCell reports = C_k @ FK(q), C_k = T_ctrl_k @ inv(FK(q_k)) of the taught key
# pose k nearest in joint space; move_l targets are mapped back with the C_k of the start of the move (constant during a move).
_KP = json.load(open(TASK / "programs/pullplace-reference/key_poses.json"))["items"]
REFS = []
for _it in _KP:
    if _it["kind"] == "pose":
        _q = np.array(_it["joints"], float)
        _Tc = np.eye(4)
        _Tc[:3, :3] = R.from_quat(_it["tcp_pose"][3:7]).as_matrix()
        _Tc[:3, 3] = _it["tcp_pose"][:3]
        REFS.append((_q, _Tc @ np.linalg.inv(fk_flange(_q) @ TCP)))


def _rigid_fix():
    """T_fix = T_base_board @ T_board_simbase: the rigid nominal-FK -> controller fit over the taught poses that also places the
    sim arm (place_board_now.py). With it the reported TCP is exactly the TCP the sim renders, expressed in the real base frame."""
    sb = w.data["robot"]["sim_base_in_board"]
    return w.T("base", "board") @ make_T(sb["xyz"], sb["quat_xyzw"])


T_FIX = _rigid_fix()


def corr(q):
    if args.anchor == "rigid":
        return T_FIX
    return min(REFS, key=lambda r: float(np.abs(r[0] - np.asarray(q)).max()))[1]


def tcp_rep(q):
    """The TCP as the real controller would report it (anchored to the nearest taught pose)."""
    return corr(q) @ tcp_of(q)


def pose7(T):
    return [float(v) for v in (*T[:3, 3], *R.from_matrix(T[:3, :3]).as_quat())]


def T7(p):
    T = np.eye(4)
    T[:3, :3] = R.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def ik(T_goal, q0, iters=400):
    """Damped least squares on position + rotation vector; returns (q, pos err m, rot err rad)."""
    q = np.array(q0, float)
    for _ in range(iters):
        T = tcp_of(q)
        e = np.r_[T_goal[:3, 3] - T[:3, 3], (R.from_matrix(T_goal[:3, :3]) * R.from_matrix(T[:3, :3]).inv()).as_rotvec()]
        if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
            break
        J = np.zeros((6, 6))
        for j in range(6):
            dq = np.zeros(6)
            dq[j] = 1e-6
            Td = tcp_of(q + dq)
            J[:3, j] = (Td[:3, 3] - T[:3, 3]) / 1e-6
            J[3:, j] = (R.from_matrix(Td[:3, :3]) * R.from_matrix(T[:3, :3]).inv()).as_rotvec() / 1e-6
        smin = np.linalg.svd(J, compute_uv=False)[-1]
        lam = 1e-6 if smin > 0.05 else 1e-3 * (1 - smin / 0.05) ** 2 + 1e-6  # damp only near a singularity (J5 ~ 0)
        q = q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
    T = tcp_of(q)
    return q, float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3])), float((R.from_matrix(T_goal[:3, :3]).inv() * R.from_matrix(T[:3, :3])).magnitude())


# ---------------------------------------------------------------- joint current model (the cell reports current in A, effort NaN)
# current_i = (|tau_gravity_i(q)| + |tau_contact_i|) / KT_i + I0 (magnitudes add, so a contact always RAISES the current; a
# signed sum would let a contact that unloads gravity lower it, which a jam guard must not see). Gravity: point masses on the links (UF850 ~ link2 5 kg, link3+4
# 3 kg, wrist + WSG 50 2.5 kg at the TCP), statics tau = J_p^T (m g). Contact: the sim's contact force on the plug (world, from
# /api/state), mapped to base with the sim base, tau = J_tcp^T F. Not calibrated against the arm: only monotonic in load.
KT = np.array([20.0, 20.0, 15.0, 6.0, 6.0, 4.0])  # Nm per A (illustrative)
I0 = np.array([0.3, 0.3, 0.25, 0.15, 0.15, 0.1])  # A at rest without load
G = np.array([0.0, 0.0, -9.81])
from world import fk_points  # noqa: E402

_sb = w.data["robot"]["sim_base_in_board"]
R_WORLD_BASE = R.from_quat(_sb["quat_xyzw"]).as_matrix()  # sim base orientation in the board (= sim world) frame


def _mass_points(q):
    P = fk_points(q)  # base, J1..J6 origins
    tcp = tcp_of(q)[:3, 3]
    return [((P[2] + P[3]) / 2, 5.0), ((P[3] + P[5]) / 2, 3.0), (tcp, 2.5)]


def current_of(q, f_world=None):
    q = np.asarray(q, float)
    tau = np.zeros(6)
    tau_c = np.zeros(6)
    base = _mass_points(q)
    for j in range(6):
        dq = np.zeros(6)
        dq[j] = 1e-5
        moved = _mass_points(q + dq)
        for (p0, m), (p1, _) in zip(base, moved):
            tau[j] += -(m * G) @ ((p1 - p0) / 1e-5)  # torque the motor holds against gravity
    if f_world is not None and np.any(f_world):
        f_base = R_WORLD_BASE.T @ np.asarray(f_world, float)
        t0 = tcp_of(q)[:3, 3]
        for j in range(6):
            dq = np.zeros(6)
            dq[j] = 1e-5
            tau_c[j] = -f_base @ ((tcp_of(q + dq)[:3, 3] - t0) / 1e-5)  # the motor pushes against the contact
    return (np.abs(tau) + np.abs(tau_c)) / KT + I0


# The contact force comes from sim_server's /api/state. That call takes ~0.3 s idle and more while the sim renders, so a
# synchronous fetch inside state() timed out (0.5 s) during the insert and silently dropped the contact term (run
# insert-sim-0427-nicshift). A background poller keeps the newest value; state() uses it and logs when it is stale.
CONTACT_CACHE = {"force_n": None, "depth_mm": 0.0, "t": 0.0}


def _poll_contact():
    while True:
        try:
            c = json.loads(urllib.request.urlopen(args.frames + "/api/state", timeout=3).read()).get("contact", {})
            CONTACT_CACHE.update(force_n=c.get("force_n"), depth_mm=c.get("depth_mm", 0.0), t=time.time())
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.05)


threading.Thread(target=_poll_contact, name="contact poller", daemon=True).start()


class Refused(Exception):
    pass


class SimCell:
    def __init__(self):
        self.q = np.array(w.home_joints, float)
        self.width = 0.11
        self.grip_detected = False
        self.mode = "ready"
        self.moving = False
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        h, p = args.sim_udp.rsplit(":", 1)
        self.udp, self.udp_to = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (h, int(p))
        self.recording = None
        self.push()

    def push(self):
        msg = {"t": time.time(), "leader": [float(v) for v in self.q], "gripper": float(self.width)}
        try:
            self.udp.sendto(json.dumps(msg).encode(), self.udp_to)
        except OSError:
            pass

    # -- guard (KIT-ADR-012)
    def guard_pose(self, T, what):
        p = T[:3, 3]
        if p[2] < GUARD["z_min"]:
            raise Refused(f"{what}: guard KIT-ADR-012: TCP z {p[2]:.4f} m is below table + 10 mm ({GUARD['z_min']:.4f} m)")
        if np.any(p < GUARD["box_min"]) or np.any(p > GUARD["box_max"]):
            raise Refused(f"{what}: guard KIT-ADR-012: TCP {np.round(p, 3).tolist()} outside the cell box")

    def guard_joints(self, q, what):
        bad = [i + 1 for i, v in enumerate(q) if not LIM[i, 0] <= v <= LIM[i, 1]]
        if bad:
            raise Refused(f"{what}: joints J{bad} outside the joint ranges")

    def _run(self, path_q, dt):
        """Play a joint path (N x 6) at dt per point; stop() interrupts."""
        self.stop_flag.clear()
        self.moving = True
        try:
            t_next = time.perf_counter()
            for q in path_q:
                if self.stop_flag.is_set():
                    self.mode = "disabled"  # as the real cell after stop()
                    return "stopped"
                self.q = np.array(q)
                self.push()
                t_next += dt / args.time_scale
                time.sleep(max(0.0, t_next - time.perf_counter()))
            return "done"
        finally:
            self.moving = False
            self.push()
            time.sleep(0.25)  # let the sim render the end pose (freshness wait on the client side)

    def need_ready(self, what):
        if self.mode != "ready":
            raise Refused(f"{what}: the arm is {self.mode}: recover() and enable() first")

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        self.need_ready("move_j")
        q1 = np.array(joints[:6], float)
        self.guard_joints(q1, "move_j")
        self.guard_pose(tcp_rep(q1), "move_j")
        v = speed or DEFAULT_J_SPEED
        if v > GUARD["max_joint_speed"]:
            raise Refused(f"move_j: speed {v} rad/s above the cell cap 1.0")
        d = np.abs(q1 - self.q).max()
        n = max(2, int(math.ceil(d / v * args.rate)))
        s = (1 - np.cos(np.linspace(0, math.pi, n))) / 2  # smooth start and stop
        return self._run(self.q + np.outer(s, q1 - self.q), 1.0 / args.rate)

    def move_l(self, pose, speed=0.0, acceleration=0.0):
        self.need_ready("move_l")
        T1r = T7(pose)
        self.guard_pose(T1r, "move_l")
        C = corr(self.q)
        T1 = np.linalg.inv(C) @ T1r  # the same target in the nominal FK the sim arm follows
        T0 = tcp_of(self.q)
        dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        if dist > GUARD["max_l_jump"]:
            raise Refused(f"move_l: guard KIT-ADR-012: target {dist:.3f} m from the TCP (max {GUARD['max_l_jump']} m)")
        v = speed or DEFAULT_L_SPEED
        if v > GUARD["max_tool_speed"]:
            raise Refused(f"move_l: speed {v} m/s above the cell cap 0.25")
        ang = (R.from_matrix(T1[:3, :3]) * R.from_matrix(T0[:3, :3]).inv()).magnitude()
        n = max(2, int(math.ceil(max(dist / v, ang / 0.5) * args.rate)))
        slerp = Slerp([0, 1], R.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))
        q, path = self.q.copy(), []
        for s in (1 - np.cos(np.linspace(0, math.pi, n))) / 2:
            T = np.eye(4)
            T[:3, :3] = slerp([s]).as_matrix()[0]
            T[:3, 3] = T0[:3, 3] + s * (T1[:3, 3] - T0[:3, 3])
            q, ep, er = ik(T, q)
            if ep > 1e-3 or er > 0.01:
                raise Refused(f"move_l: no IK along the line at s={s:.2f} ({ep * 1000:.1f} mm, {math.degrees(er):.1f} deg)")
            self.guard_joints(q, "move_l")
            path.append(q.copy())
        return self._run(np.array(path), 1.0 / args.rate)

    def move_c(self, via, pose, speed=0.0, acceleration=0.0):
        r = self.move_l(via, speed)
        return r if r != "done" else self.move_l(pose, speed)  # arc approximated by two lines (logged)

    def state(self):
        T = tcp_rep(self.q)
        f, age = CONTACT_CACHE["force_n"], time.time() - CONTACT_CACHE["t"]
        if age > 1.0:
            log(f"contact cache stale ({age:.1f} s): current without the contact term")
            f = None
        cur = current_of(self.q, f)
        cur_contact = cur - current_of(self.q, None)
        return {"mode": self.mode, "position": [float(v) for v in self.q], "velocity": [0.0] * 6, "tcp_pose": pose7(T),
                "moving": bool(self.moving), "effort": [math.nan] * 6, "current": [round(float(v), 3) for v in cur],
                "contact_force_n_sim": f, "current_contact_part_sim": [round(float(v), 3) for v in cur_contact], "controller_time": time.time(), "backend": "sim"}

    def gripper_move(self, width, force):
        """Close/open at 0.1 m/s. The sim decides whether a plug is between the jaws (TCP within 25 mm of a plug's grip
        point when closing below 30 mm); only then the jaws stop on it (11.9 mm, measured on the cell) and grip_detected is
        True. Closing on nothing goes to the commanded width with grip_detected False, as on the real WSG 50."""
        target = float(np.clip(width, 0.0, 0.11))
        plug_w = 0.0119
        stop_at, checked = None, False
        n = max(2, int(abs(target - self.width) / 0.1 * args.rate))
        for wv in np.linspace(self.width, target, n):
            if target < self.width and wv <= 0.029 and not checked:
                checked = True
                self.width = float(max(wv, plug_w))
                self.push()
                time.sleep(0.3)  # let the sim decide the grip
                if self._carry():
                    stop_at = plug_w
                    break
            self.width = float(wv)
            self.push()
            time.sleep(1.0 / args.rate / args.time_scale)
        if stop_at is not None:
            self.width = stop_at
            self.push()
        self.grip_detected = bool(stop_at is not None)
        return {"width": self.width, "holding": self.grip_detected, "reached_goal": stop_at is None}

    def _carry(self):
        try:
            return json.loads(urllib.request.urlopen(args.frames + "/api/state", timeout=2).read()).get("carry")
        except Exception:  # noqa: BLE001
            return None

    def gripper_state(self):
        carried = self._carry() is not None
        self.grip_detected = bool(carried and self.width <= 0.0119 + 0.002)
        return {"width": self.width, "grip_detected": self.grip_detected, "busy": False, "force": 0.0}

    def image(self, camera):
        if camera not in ("cam1", "cam2"):
            raise Refused(f"image: {camera!r} isn't a camera of this cell (cam1, cam2)")
        jpg = urllib.request.urlopen(f"{args.frames}/{camera}.jpg", timeout=5).read()
        size = (960, 600) if camera == "cam1" else (960, 720)  # the Jetson stream's sizes
        return {"camera": camera, "width": size[0], "height": size[1], "stamp": time.time(), "source": "isaac-sim"}, jpg


cell = SimCell()


def handle(command, a):
    if command == "capabilities":
        return {"backend": "sim", "robot": "uf850", "cameras": ["cam1", "cam2"], "gripper": "wsg50", "guard": "KIT-ADR-012",
                "joint_names": ["J1", "J2", "J3", "J4", "J5", "J6"],
                "joint_min": [float(v) for v in LIM[:, 0]], "joint_max": [float(v) for v in LIM[:, 1]],
                "joint_velocity_max": [GUARD["max_joint_speed"]] * 6, "tool_velocity_max": GUARD["max_tool_speed"],
                "measured": ["position", "tcp_pose", "mode", "moving", "current"], "state_rate_hz": args.rate,
                "commands": sorted(COMMANDS)}
    if command == "state":
        return cell.state()
    if command == "move_j":
        return cell.move_j(a["joints"], a.get("speed", 0.0))
    if command == "move_l":
        return cell.move_l(a["pose"], a.get("speed", 0.0))
    if command == "move_c":
        return cell.move_c(a["via"], a["pose"], a.get("speed", 0.0))
    if command == "stop":
        cell.stop_flag.set()
        if not cell.moving:
            cell.mode = "disabled"
        return "stopped"
    if command == "recover":
        cell.mode = "disabled" if cell.mode == "error" else cell.mode
        return "recovered"
    if command == "enable":
        cell.mode = "ready" if a.get("on", True) else "disabled"
        return cell.mode
    if command == "gripper_state":
        return cell.gripper_state()
    if command == "gripper_move":
        return cell.gripper_move(a["width"], a.get("force", 20.0))
    if command == "gripper_open":
        cell.gripper_move(0.11, 20.0)
        return "open"
    if command == "gripper_close":
        cell.gripper_move(0.0, 20.0)
        return "closed"
    if command == "gripper_stop":
        return "stopped"
    if command == "reset_scene":  # sim only: open the jaws, then both plugs back into their holders (the SFP at the real holder)
        cell.gripper_move(0.11, 20.0)
        r = json.loads(urllib.request.urlopen(args.frames + "/api/reset_plug", timeout=5).read())
        time.sleep(0.5)
        cell.grip_detected = False
        return r
    if command == "freedrive":
        return "freedrive is not simulated"
    if command in ("record_start", "record_stop"):
        log(command, a)
        return "ok (sim: logged only)"
    if command == "record_status":
        return {"recording": False, "backend": "sim"}
    raise Refused(f"{command}: not available in SimCell")


COMMANDS = ("capabilities", "state", "move_j", "move_l", "move_c", "stop", "recover", "enable", "gripper_state", "gripper_move",
            "gripper_open", "gripper_close", "gripper_stop", "freedrive", "record_start", "record_stop", "record_status", "image", "reset_scene", "lease_release", "lease_status")
LONG = ("move_j", "move_l", "move_c", "gripper_move", "gripper_open", "gripper_close")
# Lease (one controller at a time): the request's token names the client. The first motion / gripper / reset / enable command
# of a token takes the lease; the lease ends with lease_release or after LEASE_IDLE_S without a command from its holder. Others
# get "lease held by <token>" for those commands; state, image, capabilities, gripper_state and stop stay open to everybody
# (stop is never gated, as on the cell).
LEASED = LONG + ("enable", "recover", "reset_scene", "gripper_stop")
LEASE_IDLE_S = 300.0
LEASE = {"holder": None, "t": 0.0}


def reply(result=None, error=None):
    return json.dumps({"ok": False, "error": error} if error is not None else {"ok": True, "result": result}).encode()


def main():
    ctx = zmq.Context.instance()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    router.bind(f"tcp://{args.bind}:{args.port}")
    back = ctx.socket(zmq.PULL)
    back.bind("inproc://simcell")
    log(f"SimCell on tcp://{args.bind}:{args.port} (token not checked); sim UDP {args.sim_udp}; frames {args.frames}; "
        f"guard z_min {GUARD['z_min']:.4f} m")
    busy = threading.Lock()

    def work(env, command, a):
        try:
            if command == "image":
                meta, jpg = cell.image(a["camera"])
                out = [reply(meta), jpg]
            else:
                out = [reply(handle(command, a))]
        except Refused as e:
            log("REFUSED", e)
            out = [reply(error=str(e))]
        except Exception as e:  # noqa: BLE001
            log("ERROR", command, repr(e))
            out = [reply(error=f"simcell error: {type(e).__name__}: {e}")]
        finally:
            if command in LONG:
                busy.release()
        push = ctx.socket(zmq.PUSH)
        push.connect("inproc://simcell")
        push.send_multipart(env + out)
        push.close()

    poller = zmq.Poller()
    poller.register(router, zmq.POLLIN)
    poller.register(back, zmq.POLLIN)
    while True:
        ev = dict(poller.poll(500))
        if back in ev:
            router.send_multipart(back.recv_multipart())
        if router in ev:
            frames = router.recv_multipart()
            env, body = frames[:-1], frames[-1]
            try:
                m = json.loads(body.decode())
                command, a = m.get("command", ""), m.get("args", {}) or {}
            except Exception:  # noqa: BLE001
                router.send_multipart(env + [reply(error="malformed request")])
                continue
            token = str(m.get("token", ""))
            now = time.time()
            if LEASE["holder"] and now - LEASE["t"] > LEASE_IDLE_S:
                log(f"lease of {LEASE['holder']!r} expired")
                LEASE["holder"] = None
            if command == "lease_release":
                if LEASE["holder"] in (None, token):
                    LEASE["holder"] = None
                    router.send_multipart(env + [reply("released")])
                else:
                    router.send_multipart(env + [reply(error=f"lease held by {LEASE['holder']}")])
                continue
            if command == "lease_status":
                router.send_multipart(env + [reply({"holder": LEASE["holder"], "idle_s": round(now - LEASE["t"], 1),
                                                     "expires_after_idle_s": LEASE_IDLE_S})])
                continue
            if command in LEASED:
                if LEASE["holder"] is None:
                    LEASE["holder"] = token
                    log(f"lease taken by {token!r}")
                if LEASE["holder"] != token:
                    log(f"REFUSED {command} from {token!r}: lease held by {LEASE['holder']!r}")
                    router.send_multipart(env + [reply(error=f"{command}: lease held by {LEASE['holder']} (SimCell: one controller at a time)")])
                    continue
                LEASE["t"] = now
            elif token == LEASE["holder"]:
                LEASE["t"] = now
            if command in LONG:
                if not busy.acquire(blocking=False):
                    router.send_multipart(env + [reply(error=f"{command}: the arm is busy with another move")])
                    continue
                log(command, json.dumps(a)[:160])
            threading.Thread(target=work, args=(env, command, a), daemon=True).start()


if __name__ == "__main__":
    main()
