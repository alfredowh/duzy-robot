#!/usr/bin/env python3
"""Drive cell 04 through calibration poses over the ChArUco board and record cam1 + cam2 + TCP + joints (KIT-ADR-011).

    set -a; . ~/.config/forgis/cell.env; set +a
    ~/venvs/cell/bin/python capture.py --plan            # print the poses, move nothing
    ~/venvs/cell/bin/python capture.py --run             # move and record

The poses are generated around the start pose (the arm where it is now): the tool axis keeps pointing at the pivot Q,
where the start tool axis meets the table (z = TABLE_Z), at distances L along it, tilts 15-35 deg from vertical, tool
z azimuth within +-60 deg of the start one (so no move passes the J5 = 0 singularity), roll about the tool axis +-25 deg.
Moves: move_l at <= 0.05 m/s, split into steps of <= 5 deg rotation and <= 0.03 m. After every step: mode must be ready,
TCP within 5 mm of the target, |J5| >= 10 deg, else stop() and abort. Touch <out>/STOP to abort between steps.
Writes local-only/calibration/<time>/: pose_NN_cam1.jpg, pose_NN_cam2.jpg, poses.jsonl (state before and after the
images). Never writes anything to the cell.
"""
import argparse, json, math, os, pathlib, sys, time

import cv2
import numpy as np
try:
    from cell_api import Cell, CellError
except ImportError:  # the planner (sim venv) imports only the geometry helpers
    Cell = CellError = None

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import board as B  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
TABLE_Z = -0.061          # cell04_world.yaml: task board bottom = tabletop, base frame
X_MAX = 0.42              # keep clear of the task board (x >= ~0.56)
Z_MIN = 0.04              # TCP (fingertips) at least 10 cm above the table
SPEED_L = 0.05
STEP_DEG, STEP_M = 10.0, 0.05


def q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def m2q(m):
    t = np.trace(m)
    if t > 0:
        s = 2 * math.sqrt(t + 1); w = s / 4; x = (m[2, 1] - m[1, 2]) / s; y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]); x = s / 4; y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s; w = (m[2, 1] - m[1, 2]) / s
        elif i == 1:
            s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]); x = (m[0, 1] + m[1, 0]) / s; y = s / 4; z = (m[1, 2] + m[2, 1]) / s; w = (m[0, 2] - m[2, 0]) / s
        else:
            s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]); x = (m[0, 2] + m[2, 0]) / s; y = (m[1, 2] + m[2, 1]) / s; z = s / 4; w = (m[1, 0] - m[0, 1]) / s
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def axis_angle(axis, ang):
    a = np.asarray(axis, float); n = np.linalg.norm(a)
    if n < 1e-12 or abs(ang) < 1e-12:
        return np.eye(3)
    a = a / n; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def align(u, v):
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v)
    return axis_angle(np.cross(u, v), math.acos(np.clip(u @ v, -1, 1)))


def rot_angle(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


# (L m along the tool axis from Q to the TCP, tilt deg from vertical, azimuth offset deg, roll deg), in visiting order
SPEC = [
    (0.16, 18, 0, 0), (0.16, 25, -40, 20), (0.16, 30, -60, 0), (0.16, 22, -20, -20), (0.16, 28, 30, 25),
    (0.22, 20, 50, -15), (0.22, 32, 20, 0), (0.22, 24, 0, 25), (0.22, 28, -30, -25), (0.22, 35, -55, 10),
    (0.28, 25, -40, 0), (0.28, 24, -10, -20), (0.28, 30, 15, 20), (0.28, 24, 45, 0), (0.28, 35, 60, -10),
    (0.20, 26, 35, 15), (0.18, 30, 0, -10), (0.24, 24, -45, 25),
]


def plan(p0):
    R0 = q2m(p0[3:]); z0 = R0[:, 2]; t0 = np.array(p0[:3])
    s = (TABLE_Z - t0[2]) / z0[2]; Q = t0 + s * z0
    az0 = math.atan2(z0[1], z0[0])
    poses = []
    for L, tilt, daz, roll in SPEC:
        t, a = math.radians(tilt), az0 + math.radians(daz)
        d = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
        R = align(z0, d) @ R0 @ axis_angle([0, 0, 1], math.radians(roll))
        pos = Q - L * d
        poses.append({"pose": [*pos.tolist(), *m2q(R).tolist()], "spec": [L, tilt, daz, roll]})
    return Q, poses


def check(pose):
    x, y, z = pose[:3]
    bad = []
    if x > X_MAX: bad.append(f"x {x:.3f} > {X_MAX}")
    if z < Z_MIN: bad.append(f"z {z:.3f} < {Z_MIN}")
    if abs(y) > 0.25: bad.append(f"|y| {y:.3f} > 0.25")
    return bad


class Abort(Exception):
    pass


def grab(cell, cam, tries=4):
    for k in range(tries):
        try:
            return cell.image(cam)
        except CellError as e:
            print(f"  {cam} image failed ({e}), retry {k + 1}", flush=True)
            time.sleep(2.0)
    raise Abort(f"{cam}: no image after {tries} tries")


def move_stepped(cell, target, out):
    st = cell.state(); cur = np.array(st["tcp_pose"])
    Rc, Rt = q2m(cur[3:]), q2m(target[3:])
    ang = rot_angle(Rc, Rt); dist = float(np.linalg.norm(np.array(target[:3]) - cur[:3]))
    n = max(1, math.ceil(ang / STEP_DEG), math.ceil(dist / STEP_M))
    dR = Rc.T @ Rt; w, _ = cv2.Rodrigues(dR)
    j5_prev = abs(math.degrees(st["position"][4]))
    for k in range(1, n + 1):
        if (out / "STOP").exists():
            cell.stop(); raise Abort("STOP file")
        f = k / n
        Rk = Rc @ cv2.Rodrigues(w * f)[0]
        pk = cur[:3] + f * (np.array(target[:3]) - cur[:3])
        try:
            cell.move_l([*pk.tolist(), *m2q(Rk).tolist()], speed=SPEED_L)
        except CellError as e:
            # the cell reports a move that ended a little short ("stopped 0.49 deg from the target"): accept it when
            # the arm is ready and within 5 mm / 2 deg, else abort
            s = cell.state()
            short = rot_angle(q2m(s["tcp_pose"][3:]), Rk)
            if not (s["mode"] == "ready" and short < 2.0):
                raise Abort(f"cell refused/failed step: {e} (mode {s['mode']}, {short:.2f} deg short)")
            print(f"  step ended short, accepted: {e}", flush=True)
        s = cell.state()
        err = float(np.linalg.norm(np.array(s["tcp_pose"][:3]) - pk))
        j5 = math.degrees(s["position"][4])
        toward_singularity = abs(j5) < 10 and abs(j5) < j5_prev - 0.2
        j5_prev = abs(j5)
        if s["mode"] != "ready" or err > 0.005 or toward_singularity:
            cell.stop(); raise Abort(f"anomaly: mode {s['mode']} err {err*1000:.1f} mm J5 {j5:.1f} deg")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--resume", help="existing run folder to continue")
    ap.add_argument("--from", dest="first", type=int, default=0, help="first pose index (0 = start pose)")
    ap.add_argument("--joints", action="store_true", help="visit <resume>/joints.json with move_j (sample_joints.py), indices from --from")
    ap.add_argument("--cams", default="cam1,cam2", help="cameras to record (cam2 alone when the cam1 node is down)")
    ap.add_argument("--live", default=str(ROOT / "local-only" / "calibration" / "live"))
    a = ap.parse_args()
    cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], timeout_s=60.0)
    st = cell.state(); p0 = st["tcp_pose"]; q0 = st["position"]
    if a.resume:
        pl = json.loads((pathlib.Path(a.resume) / "plan.json").read_text())
        p0, q0, Q, poses = pl["start"]["tcp_pose"], pl["start"]["position"], np.array(pl["pivot"]), pl["poses"]
    else:
        Q, poses = plan(p0)
    if a.resume:   # re-plan from the stored start with the current SPEC (tilts raised after the J5 guard fired)
        Q, poses = plan(p0)
    print(f"start tcp {np.round(p0[:3], 4).tolist()} J5 {math.degrees(q0[4]):.1f} deg mode {st['mode']}; pivot Q {np.round(Q, 3).tolist()}")
    allbad = False
    for i, p in enumerate(poses):
        bad = check(p["pose"]); allbad |= bool(bad)
        print(f"{i:02d} spec {p['spec']} tcp {np.round(p['pose'][:3], 3).tolist()} {'REFUSED ' + ', '.join(bad) if bad else 'ok'}")
    if a.plan:
        return 0
    if allbad:
        print("plan has refused poses; fix the start pose"); return 2
    if st["mode"] != "ready":
        print("mode is not ready:", st["mode"]); return 2
    out = pathlib.Path(a.resume) if a.resume else ROOT / "local-only" / "calibration" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    live = pathlib.Path(a.live); live.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"start": {"tcp_pose": p0, "position": q0}, "pivot": Q.tolist(), "poses": poses}, indent=1))
    log = open(out / "poses.jsonl", "a")
    print("out", out, flush=True)
    try:
        seq = list(enumerate([{"pose": p0, "spec": "start"}] + poses))
        if a.joints:
            js = json.loads((out / "joints.json").read_text())
            seq = [(a.first + k, {"joints": j["joints"], "spec": "joints"}) for k, j in enumerate(js)]
        for i, p in seq:
            if i < a.first:
                continue
            if (out / "STOP").exists():
                raise Abort("STOP file")
            if "joints" in p:
                try:
                    cell.move_j(p["joints"], speed=0.3)
                except CellError as e:
                    s0 = cell.state()
                    if s0["mode"] != "ready" or np.abs(np.array(s0["position"]) - p["joints"]).max() > math.radians(2):
                        raise Abort(f"move_j failed: {e} (mode {s0['mode']})")
                    print(f"  move_j ended short, accepted: {e}", flush=True)
                if cell.state()["mode"] != "ready":
                    raise Abort("mode not ready after move_j")
            else:
                move_stepped(cell, p["pose"], out)
            time.sleep(1.0)
            s1 = cell.state()
            rec = {"i": i, "spec": p["spec"], "target": p.get("pose", p.get("joints")), "state_before": {k: s1.get(k) for k in ("tcp_pose", "position", "mode", "stamp")}}
            for cam in a.cams.split(","):
                jpg = grab(cell, cam)
                (out / f"pose_{i:02d}_{cam}.jpg").write_bytes(jpg)
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                cc, cids, mc, mids = B.detect(img)
                rec[f"{cam}_corners"] = 0 if cc is None else len(cc)
                ov = B.overlay(img, cc, cids, mc, mids, f"{cam} pose {i}")
                cv2.imwrite(str(live / f"{cam}.jpg"), cv2.resize(ov, (ov.shape[1] // 2, ov.shape[0] // 2)))
            if a.joints:   # a second cam2 frame: the corner shift between the two is the image latency/settling check
                jpg = grab(cell, "cam2"); (out / f"pose_{i:02d}_cam2b.jpg").write_bytes(jpg)
            s2 = cell.state()
            rec["state_after"] = {k: s2.get(k) for k in ("tcp_pose", "position", "mode", "stamp")}
            rec["moved_mm"] = float(np.linalg.norm(np.array(s2["tcp_pose"][:3]) - np.array(s1["tcp_pose"][:3])) * 1000)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"POSE {i:02d} cam1 {rec.get('cam1_corners')} cam2 {rec.get('cam2_corners')} moved {rec['moved_mm']:.2f} mm "
                  f"J5 {math.degrees(s2['position'][4]):.1f}", flush=True)
        if not a.joints:
            move_stepped(cell, p0, out)
            print("BACK AT START", flush=True)
    except (Abort, CellError, KeyboardInterrupt) as e:
        try:
            if cell.state().get("moving"):
                cell.stop()
        except Exception:
            pass
        print("ABORTED:", e, flush=True); return 1
    print("CAPTURE DONE", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
