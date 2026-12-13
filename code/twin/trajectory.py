"""Trajectories as timed joint lists, and one player that streams them to any cell (SimCell or the real Cell) through
the servo: the same code for the rehearsal in sim and the replay on the robot (KIT-ADR-006, rehearse then replay)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence

import numpy as np

from sim_cell import chain, tool

Traj = list[tuple[float, list[float]]]  # (s from the start, joints rad)


def tcp_pose(q: Sequence[float]) -> np.ndarray:
    """The gripper's TCP (4x4, base frame) at joints q."""
    return chain().fk(np.asarray(q, float)) @ tool()


def straight_path(q0: Sequence[float], offsets_m: Sequence[Sequence[float]], speed_m_s: float = 0.03,
                  step_m: float = 0.002) -> Traj:
    """From q0, the TCP moved through the given (dx, dy, dz) offsets (base frame, relative to the start, the tool's
    orientation kept) in straight lines at speed_m_s, eased in and out on every segment; a point every step_m."""
    ch, t0 = chain(), tool()
    start = tcp_pose(q0)
    corners = [start[:3, 3].copy()] + [start[:3, 3] + np.asarray(o, float) for o in offsets_m]
    poses, times, t = [], [], 0.0
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            continue
        n = max(2, math.ceil(length / step_m))
        duration = 1.5 * length / speed_m_s  # smoothstep's peak speed is 1.5x the mean
        for k in range(1, n + 1):
            s = k / n
            e = s * s * (3 - 2 * s)  # ease in and out
            p = start.copy()
            p[:3, 3] = a + e * (b - a)
            poses.append(p)
            times.append(t + s * duration)
        t += duration
    joints = ch.pose_joints(np.asarray(q0, float), t0, poses)
    return [(0.0, list(map(float, q0)))] + list(zip(times, joints, strict=True))


def free_square(q0: Sequence[float], up_m: float = 0.05, side_m: float = 0.06, speed_m_s: float = 0.03) -> Traj:
    """The null run's free-space path: up, a square in the horizontal plane, back down to the start. Never goes
    below the start height, so from a pose above the table it stays in free space."""
    s, u = side_m, up_m
    return straight_path(q0, [(0, 0, u), (s, 0, u), (s, s, u), (0, s, u), (0, 0, u), (0, 0, 0)], speed_m_s)


def peak_joint_speed(traj: Traj) -> float:
    return max(
        max(abs(b - a) for a, b in zip(qa, qb, strict=True)) / max(tb - ta, 1e-9)
        for (ta, qa), (tb, qb) in zip(traj[:-1], traj[1:], strict=True)
    )


def at(traj: Traj, t: float) -> list[float]:
    """Joints at time t, linear between points, held at the ends."""
    if t <= traj[0][0]:
        return list(traj[0][1])
    for (ta, qa), (tb, qb) in zip(traj[:-1], traj[1:], strict=True):
        if t <= tb:
            f = (t - ta) / max(tb - ta, 1e-9)
            return [a + f * (b - a) for a, b in zip(qa, qb, strict=True)]
    return list(traj[-1][1])


Monitor = Callable[[float, dict], str | None]  # (t, state) -> a reason to stop, or None


def _unreachable(e: BaseException) -> bool:
    """cell_api's Unreachable: the connection could not be opened, so NOTHING was sent (safe to send again). By name:
    SimCell and the tests do not import cell_api."""
    return any(c.__name__ == "Unreachable" for c in type(e).__mro__)


def play(cell, traj: Traj, window_s: float = 1.5, send_every_s: float = 0.1, read_every_s: float = 0.02,
         monitor: Monitor | None = None, on_state: Callable[[float, dict], None] | None = None,
         on_start: Callable[[float], None] | None = None, link_retry_s: float = 0.8) -> tuple[list, str]:
    """Stream traj to the cell through the servo, then stop. A sender thread sends, every send_every_s, the next
    window_s of points timed from now (as the guide's policy loop); the calling thread reads the state and runs the
    monitor. Separate threads because one state() over the event Wi-Fi takes 75 ms typical, up to ~0.5 s
    (2026-12-12): reading must never starve the servo (it stops itself 1 s after its last batch). A monitor's reason
    -> stop() at once (never gated). on_start(began): called with the stream's time 0 (time.monotonic()) as it
    begins (the Jetson L0 watchdog's start). Returns (log [(t, joints, mode)], outcome).
    link_retry_s: a batch or a state() whose connection could not be opened (cell_api Unreachable: nothing was sent;
    over the event Wi-Fi one connect sometimes misses, 2026-12-13 run 2 of the wave) is tried again at once, for up to
    link_retry_s after the last call that got through; the servo still holds window_s of the plan meanwhile. Any other
    error, or a link down for longer, stops the arm as before. 0 = no retry."""
    import sys
    import threading

    cell.servo_start()
    cell.servo([2.0], [traj[0][1]])  # hold where the path starts while we begin
    end = traj[-1][0]
    log: list = []
    began = time.monotonic()
    if on_start:
        on_start(began)
    halt = threading.Event()
    errors: list[BaseException] = []

    def sender() -> None:
        due = 0.0
        last_ok = time.monotonic()
        while not halt.is_set():
            now = time.monotonic() - began
            if now > end + 0.6:
                return
            pts = [(t - now, q) for t, q in traj if now + 0.02 < t <= now + window_s]
            if not pts:
                pts = [(max(0.05, min(window_s, end - now + 0.2)), traj[-1][1])]
            try:
                cell.servo([t for t, _ in pts], [q for _, q in pts])
                last_ok = time.monotonic()
            except BaseException as e:  # noqa: BLE001  # a refused batch: the reader stops the arm
                gap = time.monotonic() - last_ok
                if _unreachable(e) and gap < link_retry_s and not halt.is_set():
                    print(f"[play] servo batch not sent (link), {gap:.2f} s since the last one: again", file=sys.stderr)
                    continue  # nothing was sent: the same window again, from now
                errors.append(e)
                halt.set()
                return
            due += send_every_s
            halt.wait(max(0.0, due - (time.monotonic() - began)))

    thread = threading.Thread(target=sender, name="servo sender", daemon=True)
    thread.start()
    last_read = time.monotonic()
    try:
        while True:
            asked = time.monotonic() - began
            try:
                state = cell.state()
                last_read = time.monotonic()
            except BaseException as e:
                gap = time.monotonic() - last_read
                if _unreachable(e) and gap < link_retry_s and not errors:
                    print(f"[play] state() not sent (link), {gap:.2f} s since the last one: again", file=sys.stderr)
                    continue
                raise
            now = time.monotonic() - began  # the reply's time: a slow call must not look like a tracking error
            log.append((now, list(state["position"]), state.get("mode"), asked, state.get("stamp")))
            if on_state:
                on_state(now, state)
            why = monitor(now, state) if monitor else None
            if errors:
                why = f"servo batch refused: {errors[0]}"
            if why:
                halt.set()
                cell.stop()
                return log, f"stopped: {why}"
            if now > end + 0.6 and not thread.is_alive():
                break
            time.sleep(read_every_s)
    except BaseException:
        halt.set()
        cell.stop()  # Ctrl-C or an error: the arm stops at once
        raise
    halt.set()
    thread.join(timeout=1.0)
    cell.servo_stop()
    return log, "done"


def joint_band_monitor(expected: Traj, band_rad: float, grace_s: float = 0.3) -> Monitor:
    """L0: stop when any joint is further than band_rad from where the rehearsal had it at the same time."""

    def check(t: float, state: dict) -> str | None:
        mode = state.get("mode")
        if mode != "ready":  # state(): "ready", "protective_stop", "emergency_stop", ... (cell_api guide)
            return f"robot mode {mode}"
        if state.get("age_s", 0.0) > 0.25:  # heartbeat: the state is stale (Wi-Fi, gateway)
            return f"state {state['age_s']:.2f} s old"
        if t < grace_s:
            return None
        err = max(abs(a - b) for a, b in zip(state["position"], at(expected, t), strict=True))
        return f"joint error {err:.3f} rad > {band_rad} rad at t={t:.2f} s" if err > band_rad else None

    return check


def joint_path(q0: Sequence[float], offsets: Sequence[Sequence[float]], speed_rad_s: float = 0.05,
               step_s: float = 0.05) -> Traj:
    """From q0 through joint offsets (rad, relative to q0) in joint space, eased in and out per segment, the fastest
    joint at speed_rad_s on average. No inverse kinematics, so no singularity."""
    corners = [np.asarray(q0, float)] + [np.asarray(q0, float) + np.asarray(o, float) for o in offsets]
    traj, t = [(0.0, list(map(float, q0)))], 0.0
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        span = float(np.max(np.abs(b - a)))
        if span < 1e-9:
            continue
        duration = 1.5 * span / speed_rad_s
        n = max(2, math.ceil(duration / step_s))
        for k in range(1, n + 1):
            s = k / n
            e = s * s * (3 - 2 * s)
            traj.append((t + s * duration, list(map(float, a + e * (b - a)))))
        t += duration
    return traj


def lift_direction(q0: Sequence[float], joint: int = 1, delta: float = 0.05) -> float:
    """+1 or -1: the sign of a turn of `joint` that raises the TCP from q0."""
    up = [*q0]
    up[joint] += delta
    return 1.0 if tcp_pose(up)[2, 3] > tcp_pose(q0)[2, 3] else -1.0


def joint_wiggle(q0: Sequence[float], lift_rad: float = 0.08, yaw_rad: float = 0.05, wrist_rad: float = 0.2,
                 speed_rad_s: float = 0.05) -> Traj:
    """The null run's motion in joint space: J2 lifts the TCP, J1 turns left and right, J6 turns the wrist, all back.
    Every joint stays within its offset of q0."""
    lift = lift_direction(q0) * lift_rad
    offsets = [(0, lift, 0, 0, 0, 0), (yaw_rad, lift, 0, 0, 0, 0), (-yaw_rad, lift, 0, 0, 0, 0), (0, lift, 0, 0, 0, 0),
               (0, lift, 0, 0, 0, wrist_rad), (0, lift, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0)]
    return joint_path(q0, offsets, speed_rad_s)
