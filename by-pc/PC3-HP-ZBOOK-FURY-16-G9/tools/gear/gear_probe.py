"""Yellow sun gear (24 teeth, tip dia 51.0 mm, height 16.0 mm, bore 22.0 mm) as a calibration object on cell 04.

Run from code/twin with its venv and the cell env (token only from CELL_TOKEN):
  cd /home/eeschner/duzy-robot/code/twin
  uv run --env-file ~/.config/forgis/cell.env python <this> state                       # read-only
  ... python <this> grab RUN                                                             # read-only: cam1 + cam2 + joints into RUN
  ... python <this> find RUN/<stem>-cam2.jpg RUN/<stem>.json                             # no cell: gear in a wrist frame
  ... python <this> look X Y Z [--yaw-from-gear]  --run RUN [--yes] [--jetson HOST]      # MOTION: TCP straight down over (X,Y), TCP z=Z (base, m)
  ... python <this> line DX DY DZ --mm-s 2 --run RUN [--yes] [--jetson HOST]             # MOTION: TCP straight line, tool orientation kept
  ... python <this> grip WIDTH_MM FORCE_N --run RUN [--yes]                              # gripper only
Every MOTION: planned from the arm's joints, rehearsed in SimCell (Isaac twin on UDP 5570 if running; its /stats collisions
read before and after), summary printed, then (with --yes, which the operator gives only when someone is at the e-stop)
the Jetson L0 is armed and the SAME stream is played on the real arm with the laptop band check. Each command ends at
its own target: staged stops are separate commands.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/eeschner/duzy-robot/code/twin")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import pick_plan as pp  # noqa: E402
import socket  # noqa: E402

import sim_cell  # noqa: E402
from rehearse_replay import fit_dead_time, real_cell  # noqa: E402
from sim_cell import Lag, SimCell  # noqa: E402
from trajectory import at, joint_band_monitor, joint_path, peak_joint_speed, play, straight_path, tcp_pose  # noqa: E402

GEAR = {"tip_d": 0.0510, "h": 0.0160, "bore_d": 0.0220}
TABLE_Z = -pp.MEASURED_BASE_OVER_TABLE_M  # white tabletop in the base frame (ruler: base 24 mm over it)
CAL = yaml.safe_load(open("/home/eeschner/duzy-robot/configs/calibration/cell04_cameras.yaml"))["cam2"]
K = np.array(CAL["K"], float)
D = np.array(CAL["D"][:8], float)
TWIN_STATS = "http://127.0.0.1:8081/stats"  # this driver's own twin: isaac_twin.py --udp 127.0.0.1:5571 --http 127.0.0.1:8081
sim_cell.TWIN_ADDR = ("127.0.0.1", 5571)  # not 5570: another console's twin may own that one


def ghost_sender():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(t, state):
        try:
            sock.sendto(json.dumps({"t": time.time(), "ghost": state["position"]}).encode(), sim_cell.TWIN_ADDR)
        except OSError:
            pass
    return send


def qR(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


T_TCP_CAM = np.eye(4)
T_TCP_CAM[:3, :3] = qR(CAL["hand_eye"]["T_tcp_cam"]["quat_xyzw"])
T_TCP_CAM[:3, 3] = CAL["hand_eye"]["T_tcp_cam"]["xyz"]


def now():
    return time.strftime("%H%M%S")


def log(run: Path, text: str) -> None:
    print(text)
    with (run / "gear.log").open("a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {text}\n")


def twin_stats():
    try:
        return json.loads(urllib.request.urlopen(TWIN_STATS, timeout=2).read())
    except Exception:  # noqa: BLE001
        return None


def grab(cell, run: Path, tag: str) -> str:
    st = cell.state()
    stem = f"{now()}-{tag}"
    q = list(st["position"])
    rec = {"t": time.time(), "mode": st["mode"], "q": q, "tcp": tcp_pose(q).tolist(),
           "gripper": cell.gripper_state()}
    (run / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
    for cam in ("cam1", "cam2"):
        try:
            (run / f"{stem}-{cam}.jpg").write_bytes(bytes(cell.image(cam)))
        except Exception as e:  # noqa: BLE001
            print(f"{cam}: {e}")
    p = tcp_pose(q)[:3, 3]
    log(run, f"grab {stem}: mode {st['mode']}, TCP {np.round(p, 4).tolist()} m, jaws {rec['gripper'].get('width')}")
    return stem


def find(img_path: str, q) -> dict:
    """Gear in a wrist frame: yellow blob -> its centre ray hits the gear's top plane (table + h) -> base x, y; and
    the apparent tip diameter -> range along the ray -> a height that does not assume the table."""
    img = cv2.imread(img_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (18, 90, 90), (38, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return {"found": False}
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    und = cv2.undistortPoints(c.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)  # normalised
    (cx, cy), r_n = cv2.minEnclosingCircle(und.astype(np.float32))
    T = tcp_pose(q) @ T_TCP_CAM
    ray = T[:3, :3] @ np.array([cx, cy, 1.0])
    ray /= np.linalg.norm(ray)
    o = T[:3, 3]
    z_top = TABLE_Z + GEAR["h"]
    s = (z_top - o[2]) / ray[2]
    p_plane = o + s * ray
    # range from size: the tip circle (radius 25.5 mm) subtends r_n (tan of the half angle), seen near-axially
    rng = (GEAR["tip_d"] / 2) * math.sqrt(1 + r_n * r_n) / r_n
    p_size = o + rng * ray
    tilt = math.degrees(math.acos(abs(ray[2])))
    vis = img.copy()
    cv2.drawContours(vis, [c], -1, (0, 0, 255), 3)
    out = Path(img_path).with_name(Path(img_path).stem + "-find.jpg")
    cv2.imwrite(str(out), vis)
    return {"found": True, "area_px": float(area), "r_n": float(r_n), "ray_tilt_deg": tilt,
            "xy_on_plane": p_plane[:2].round(4).tolist(), "z_top_assumed": round(z_top, 4),
            "range_from_size_m": round(rng, 4), "range_on_plane_m": round(float(s), 4),
            "p_from_size": p_size.round(4).tolist(),
            "z_top_from_size": round(float(p_size[2]), 4),
            "table_z_from_size": round(float(p_size[2] - GEAR["h"]), 4), "overlay": str(out)}


def down_pose(x, y, z, yaw):
    """TCP pose with the tool z straight down, jaw axis (tool x) at yaw about base z."""
    R = np.array([[math.cos(yaw), math.sin(yaw), 0], [math.sin(yaw), -math.cos(yaw), 0], [0, 0, -1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (x, y, z)
    return T


def plan_look(q0, x, y, z, speed):
    best = None
    for deg in range(-180, 180, 15):
        try:
            q = pp.choose(down_pose(x, y, z, math.radians(deg)), q0)
        except RuntimeError:
            continue
        cost = float(np.max(np.abs(np.asarray(q) - np.asarray(q0))))
        if best is None or cost < best[0]:
            best = (cost, deg, q)
    if best is None:
        raise SystemExit("no IK for a straight-down pose there")
    traj = joint_path(q0, [np.asarray(best[2]) - np.asarray(q0)], speed_rad_s=speed)
    return traj, best[1]


def rehearse(q0, traj):
    """SimCell rehearsal; a thread polls the twin's active collisions (~5 Hz) and keeps every unexpected pair with its
    deepest contact. Returns (log, outcome, err, seen) with seen {(a, b): depth_mm}, or seen None if the twin is down."""
    import threading
    seen, stop = {}, threading.Event()
    up = twin_stats() is not None

    def poll():
        while not stop.is_set():
            s = twin_stats()
            for c in (s or {}).get("collisions", {}).get("active", []):
                if not c.get("expected"):
                    k = (c["a"], c["b"])
                    seen[k] = max(seen.get(k, 0.0), float(c.get("depth_mm") or 0.0))
            stop.wait(0.2)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    sim = SimCell(start=list(q0), lag=Lag(0.05, 0.05))
    slog, outcome = play(sim, traj, on_state=None)
    time.sleep(0.6)
    stop.set()
    th.join()
    sim.close()
    err = max(max(abs(a - b) for a, b in zip(qq, at(traj, t), strict=True)) for t, qq, *_ in slog)
    return slog, outcome, err, (seen if up and twin_stats() is not None else None)


def blocking(seen, allow_jaw_table_mm):
    """Unexpected contacts that block a replay: all, except jaw vs the table up to allow_jaw_table_mm deep (the twin's
    jaws reach ~18 mm further than the real fingers: 0.172 TCP + 5.7 mm ForceSensor part vs ~0.160 real, 2026-12-13)."""
    out, ignored = {}, {}
    for (a, b), d in seen.items():
        jaw_table = ("Jaw" in a and b.endswith("/Station/Table")) or ("Jaw" in b and a.endswith("/Station/Table"))
        (ignored if jaw_table and d <= allow_jaw_table_mm else out)[(a, b)] = d
    return out, ignored


def run_motion(cell, run, name, q0, traj, args):
    zs = [tcp_pose(q)[2, 3] for _, q in traj]
    p0, p1 = tcp_pose(q0)[:3, 3], tcp_pose(traj[-1][1])[:3, 3]
    slog, outcome, err, seen = rehearse(q0, traj)
    fingertip_min = min(zs)
    block, ignored = ({}, {}) if seen is None else blocking(seen, args.allow_jaw_table_mm)
    log(run, f"{name}: plan {traj[-1][0]:.1f} s, {len(traj)} pts, peak joint {peak_joint_speed(traj):.3f} rad/s; "
             f"TCP {np.round(p0, 4).tolist()} -> {np.round(p1, 4).tolist()} m; TCP z min {fingertip_min:.4f} "
             f"(table {TABLE_Z:.3f}: {1000 * (fingertip_min - TABLE_Z):.1f} mm over it, model TCP 0.172); rehearsal "
             f"{outcome}, sim err {err * 1000:.1f} mrad; twin unexpected contacts: "
             f"{'TWIN DOWN' if seen is None else {f'{a.split(chr(47))[-1]}-{b.split(chr(47))[-1]}': round(d, 1) for (a, b), d in seen.items()}}"
             f"{f'; ignored (jaw-table <= {args.allow_jaw_table_mm} mm): {len(ignored)}' if ignored else ''}")
    (run / f"{name}-plan.json").write_text(json.dumps({"traj": traj, "args": vars(args)}, default=str))
    if seen is None:
        raise SystemExit("twin not reachable (stats on 8081): no collision check, not replayed")
    if block:
        raise SystemExit("twin reported collisions: not replayed")
    if not args.yes:
        print("dry run (no --yes): nothing moved")
        return
    st = cell.state()
    if st["mode"] != "ready":
        raise SystemExit(f"arm not ready ({st['mode']}): nothing moved")
    if max(abs(a - b) for a, b in zip(st["position"], q0, strict=True)) > 0.005:
        raise SystemExit("the arm moved since planning: re-plan")
    l0 = None
    if args.jetson:
        from l0_link import JetsonL0
        l0 = JetsonL0(args.jetson)
        log(run, f"Jetson L0 armed: {l0.arm(traj, 0.05, 0.1)}")
    try:
        rlog, out = play(cell, traj, monitor=joint_band_monitor(traj, args.band), on_state=ghost_sender(),
                         on_start=l0.on_start if l0 else None)
    finally:
        if l0:
            try:
                l0.disarm()
            except RuntimeError as e:
                print("WARNING", e)
    raw = max(max(abs(a - b) for a, b in zip(qq, at(traj, t), strict=True)) for t, qq, *_ in rlog)
    shift, ferr = fit_dead_time(slog, rlog)
    (run / f"{name}-real.json").write_text(json.dumps(rlog, default=float))
    log(run, f"{name}: REAL {out}; vs plan max {raw * 1000:.1f} mrad; vs rehearsal {ferr * 1000:.1f} mrad "
             f"(shift {shift * 1000:.0f} ms)")
    grab(cell, run, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["state", "grab", "find", "look", "line", "grip"])
    ap.add_argument("vals", nargs="*")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--jetson")
    ap.add_argument("--speed", type=float, default=0.05, help="look: joint peak rad/s")
    ap.add_argument("--mm-s", type=float, default=2.0, help="line: mean TCP speed")
    ap.add_argument("--band", type=float, default=0.05)
    ap.add_argument("--tag", default="")
    ap.add_argument("--allow-jaw-table-mm", type=float, default=0.0,
                    help="ignore twin contacts jaw vs table up to this depth (twin fingers ~18 mm too long); default off")
    a = ap.parse_args()
    if a.cmd == "find":
        rec = json.loads(Path(a.vals[1]).read_text())
        print(json.dumps(find(a.vals[0], rec["q"]), indent=1))
        return
    cell = real_cell()
    if a.cmd == "state":
        st = cell.state()
        q = list(st["position"])
        print("mode", st["mode"], "q", np.round(q, 4).tolist(), "TCP", np.round(tcp_pose(q)[:3, 3], 4).tolist(),
              "tool z", np.round(tcp_pose(q)[:3, 2], 3).tolist(), "jaws", cell.gripper_state().get("width"))
        return
    a.run.mkdir(parents=True, exist_ok=True)
    if a.cmd == "grab":
        grab(cell, a.run, a.tag or "grab")
        return
    q0 = list(cell.state()["position"])
    if a.cmd == "look":
        x, y, z = map(float, a.vals[:3])
        traj, yaw = plan_look(q0, x, y, z, a.speed)
        log(run=a.run, text=f"look: straight down over ({x}, {y}) at TCP z {z}, jaw yaw {yaw} deg")
        run_motion(cell, a.run, f"look{a.tag}", q0, traj, a)
    elif a.cmd == "line":
        d = [float(v) / 1000 for v in a.vals[:3]]  # mm in
        traj = straight_path(q0, [d], speed_m_s=a.mm_s / 1000, step_m=min(0.002, a.mm_s / 1000 * 0.25))  # >= 4 points/s: never an empty servo window
        run_motion(cell, a.run, f"line{a.tag}", q0, traj, a)
    elif a.cmd == "grip":
        w, f = float(a.vals[0]) / 1000, float(a.vals[1])
        if not a.yes:
            print(f"dry run: gripper_move({w}, {f})")
            return
        r = cell.gripper_move(w, f)
        time.sleep(1.0)
        g = cell.gripper_state()
        log(a.run, f"grip {w * 1000:.1f} mm {f} N -> {r}; state width {g.get('width')}, grip_detected "
                   f"{g.get('grip_detected')}")


if __name__ == "__main__":
    main()
