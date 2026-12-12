#!/usr/bin/env python3
"""Touch check of the cam2 hand-eye (KIT-ADR-011 am. 3): ours vs the organisers'/Michal's tool_from_camera.

From one cam2 image at a look pose, a ChArUco corner (default: the board's outer corner id 0, else the first seen) is located
in base with each calibration: p_base = T_base_tcp @ X @ p_cam (p_cam from the board PnP with that calibration's own
intrinsics). The gripper tip (the controller TCP, fingertips) is then brought --above-mm (15; a tilted finger edge sits below the TCP, and the two calibrations differ by ~7 mm in z) above each point in turn, keeping
the look pose's orientation (no wrist singularity), with move_l: first 40 mm above at 0.02 m/s, then down at 0.005 m/s; at
each target cam1 + cam2 are saved and the script waits for Enter (BB measures the offset of the tip from the corner, mm in
x/y) before it retreats. Default is a dry run: it prints both points and the targets and moves nothing.

    set -a; . ./cell.env; set +a   # your own file exporting CELL_HOST and CELL_TOKEN
    ~/venvs/sim/bin/python touch_check.py --image <cam2.jpg> --tcp '<tcp_pose json>'      # offline, from a stored image
    ~/venvs/cell/bin/python touch_check.py --live                                         # dry run on the live cell (reads only)
    ~/venvs/cell/bin/python touch_check.py --live --run                                   # MOVES: only when BB has said so
"""
import argparse, json, math, os, pathlib, sys, time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import board as B  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent
OURS = ROOT / "results" / "cell04_cameras.yaml"
MICHAL = pathlib.Path.home() / "Downloads" / "cam2_tool_final_1024x768.json"


def T7(xyz, q):
    x, y, z, w = q
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = xyz; return T


def calibs(michal_path):
    import yaml
    c = yaml.safe_load(OURS.read_text())["cam2"]
    ours = dict(name="ours", K=np.array(c["K"]), D=np.array(c["D"]), fisheye=c["model"] == "fisheye",
                X=T7(c["hand_eye"]["T_tcp_cam"]["xyz"], c["hand_eye"]["T_tcp_cam"]["quat_xyzw"]))
    refine = ROOT / "results" / "20261212-run2" / "refine.json"
    out = [ours]
    if refine.exists():
        r = json.loads(refine.read_text())
        out.append(dict(name="ours-refined", K=np.array(r["K"]), D=np.array(r["D"]), fisheye=False, X=T7(r["X"]["xyz"], r["X"]["quat_xyzw"])))
    m = json.loads(pathlib.Path(michal_path).read_text()); s = 2048 / m["image_size"][0]
    Km = np.array(m["intrinsics"]["K"], float); Km[0, 0] *= s; Km[1, 1] *= s; Km[0, 2] = (Km[0, 2] + 0.5) * s - 0.5; Km[1, 2] = (Km[1, 2] + 0.5) * s - 0.5
    tf = m["tool_from_camera"]
    out.append(dict(name="michal", K=Km, D=np.array(m["intrinsics"]["D"], float), fisheye=True, X=T7(tf["translation"], tf["quaternion_xyzw"])))
    return out


KNOWN_BOARD = ROOT / "results" / "20261212-run2" / "refine.json"   # where the board lies (run 2)
SAFE = dict(x_max=0.45, y_abs=0.25, z_min=-0.042 + 0.010, max_from_look=0.25, table_z=-0.042, table_tol=0.015, max_between=0.040)


def check_targets(pts, targets, look_tcp, corner_obj):
    """Refuse any motion unless every point is plausible (2026-12-12 21:37: a mis-labelled detection sent the arm toward
    (795, 425) mm; the arm was stopped). Returns a list of problems, empty when safe."""
    bad = []
    names = list(pts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = np.linalg.norm(pts[names[i]] - pts[names[j]])
            if d > SAFE["max_between"]:
                bad.append(f"{names[i]} vs {names[j]} {d*1000:.0f} mm apart (> {SAFE['max_between']*1000:.0f})")
    # the board may be moved between runs (BB: work with the board as it lies), so the physical check is the table plane:
    # the board lies flat on the table, its corner must be at the table height (run 2: -0.042 m in base)
    for n, p in pts.items():
        if abs(p[2] - SAFE["table_z"]) > SAFE["table_tol"]:
            bad.append(f"{n}: corner z {p[2]*1000:.0f} mm, the table is at {SAFE['table_z']*1000:.0f} +- {SAFE['table_tol']*1000:.0f} mm")
    for n, t in targets.items():
        x, y, z = t[:3]
        if x > SAFE["x_max"] or abs(y) > SAFE["y_abs"] or z < SAFE["z_min"]:
            bad.append(f"{n}: target {np.round(np.array(t[:3])*1000).tolist()} mm outside the safe box")
        if np.linalg.norm(np.array(t[:3]) - np.array(look_tcp[:3])) > SAFE["max_from_look"]:
            bad.append(f"{n}: target more than {SAFE['max_from_look']*1000:.0f} mm from the look pose")
    return bad


CAL_W = 2048   # every calibration here is expressed at the full 2048 x 1536 cam2 resolution


def scaled_K(K, img_w):
    """K for the image actually received: after the cell's first recording image() returns the recording-mode frame
    (1024 x 768, 2 x 2 binning), and the 2048-px intrinsics must be scaled (this is what sent the arm wrong at 21:37)."""
    s = CAL_W / img_w
    if abs(s - round(s)) > 1e-6 or round(s) not in (1, 2, 4):
        raise SystemExit(f"cam2 image width {img_w}: no known scale to the 2048-px calibration")
    K = np.array(K, float).copy(); K[0, 0] /= s; K[1, 1] /= s; K[0, 2] = (K[0, 2] + 0.5) / s - 0.5; K[1, 2] = (K[1, 2] + 0.5) / s - 0.5
    return K


def locate(img, tcp_pose, cals, corner_id=0):
    cals = [dict(c, K=scaled_K(c["K"], img.shape[1])) for c in cals]
    print(f"cam2 image {img.shape[1]} x {img.shape[0]}: intrinsics scaled by 1/{CAL_W // img.shape[1]}")
    cc, ids, _, _ = B.detect(img)
    if cc is None or len(cc) < 12:
        raise SystemExit(f"cam2: {0 if cc is None else len(cc)} corners, need >= 12 (open the gripper so the fingers do not hide the board)")
    ids = ids.ravel(); obj_all = B.make_board().getChessboardCorners()
    cid = corner_id if corner_id in ids else int(ids[0])
    obj, im = obj_all[ids].astype(np.float32), cc.reshape(-1, 2).astype(np.float64)
    T_tcp = T7(tcp_pose[:3], tcp_pose[3:])
    pts = {}
    for c in cals:
        if c["fisheye"]:
            und = cv2.fisheye.undistortPoints(im.reshape(-1, 1, 2), c["K"], c["D"]).reshape(-1, 2)
            ok, r, t = cv2.solvePnP(obj, und, np.eye(3), None)
        else:
            ok, r, t = cv2.solvePnP(obj, im, c["K"], c["D"])
        if c["fisheye"]:
            pr, _ = cv2.projectPoints(obj, r, t, np.eye(3), None); e = np.linalg.norm(pr.reshape(-1, 2) - und, axis=1) * c["K"][0, 0]
        else:
            pr, _ = cv2.projectPoints(obj, r, t, c["K"], c["D"]); e = np.linalg.norm(pr.reshape(-1, 2) - im, axis=1)
        if np.sqrt(np.mean(e ** 2)) > 2.0:
            raise SystemExit(f"{c['name']}: board PnP reprojection {np.sqrt(np.mean(e**2)):.1f} px > 2 px: detection not trusted")
        R = cv2.Rodrigues(r)[0]; p_cam = R @ obj_all[cid] + t.ravel()
        pts[c["name"]] = (T_tcp @ c["X"] @ np.r_[p_cam, 1])[:3]
    return cid, pts, obj_all[cid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--tcp"); ap.add_argument("--live", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--look-joints", help="JSON joints (rad) of a look pose to move_j to first (0.2 rad/s), e.g. run 2 pose 00")
    ap.add_argument("--corner", type=int, default=0); ap.add_argument("--above-mm", type=float, default=15.0); ap.add_argument("--michal", default=str(MICHAL))
    a = ap.parse_args()
    cals = calibs(a.michal)
    cell = None
    if a.live:
        from cell_api import Cell
        cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], timeout_s=90.0)
        if a.look_joints and a.run:
            st = cell.state()
            if st["mode"] != "ready":
                raise SystemExit(f"mode {st['mode']}: not ready")
            if st["tcp_pose"][2] < 0.12:   # low (e.g. left by freedrive next to the board): straight up first
                up0 = list(st["tcp_pose"]); up0[2] = 0.15
                print(f"-> lift TCP from z {st['tcp_pose'][2]*1000:.0f} mm to 150 mm (move_l 0.02 m/s)", flush=True); cell.move_l(up0, speed=0.02)
            print("-> look pose (move_j 0.2 rad/s)", flush=True); cell.move_j(json.loads(a.look_joints), speed=0.2); time.sleep(1.5)
        st = cell.state(); tcp = st["tcp_pose"]
        img = cv2.imdecode(np.frombuffer(cell.image("cam2"), np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(a.image); tcp = json.loads(a.tcp)
    cid, pts, corner_obj = locate(img, tcp, cals, a.corner)
    print(f"corner id {cid}; look TCP {np.round(np.array(tcp[:3]) * 1000, 1).tolist()} mm")
    names = list(pts)
    for n in names:
        print(f"  {n:13s} corner in base {np.round(pts[n] * 1000, 1).tolist()} mm")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print(f"  {names[i]} vs {names[j]}: {np.linalg.norm(pts[names[i]] - pts[names[j]]) * 1000:.1f} mm apart")
    targets = {n: [float(p[0]), float(p[1]), float(p[2] + a.above_mm / 1000), *tcp[3:]] for n, p in pts.items()}
    for n, t in targets.items():
        print(f"  target {n:13s} TCP {np.round(np.array(t[:3]) * 1000, 1).tolist()} mm (orientation of the look pose)")
    bad = check_targets(pts, targets, tcp, corner_obj)
    if bad:
        print("REFUSED, nothing moves:\n  " + "\n  ".join(bad)); return 3
    if not a.run:
        print("dry run: nothing moved"); return 0
    if cell is None:
        raise SystemExit("--run needs --live")
    out = ROOT / "results" / time.strftime("touch-%Y%m%d-%H%M%S"); out.mkdir(parents=True)
    cv2.imwrite(str(out / "look_cam2.jpg"), img)
    log = dict(look_tcp=tcp, corner=cid, points={n: p.tolist() for n, p in pts.items()}, targets=targets, results={})
    look = list(tcp)
    for n, t in targets.items():
        if cell.state()["mode"] != "ready":
            raise SystemExit("mode not ready: stopped")
        up = list(t); up[2] += 0.035
        print(f"-> {n}: above", flush=True); cell.move_l(up, speed=0.02)
        print(f"-> {n}: down to {a.above_mm} mm", flush=True); cell.move_l(t, speed=0.005)
        time.sleep(1.0)
        s = cell.state()
        for cam in ("cam1", "cam2"):
            try:
                (out / f"{n}_{cam}.jpg").write_bytes(cell.image(cam))
            except Exception as e:
                print(cam, e)
        print(f"WAITING {n}: measure the tip-to-corner offset; touch {out}/NEXT_{n} to go on", flush=True)
        while not (out / f"NEXT_{n}").exists():   # the session asks BB and records the measurement
            if (out / "STOP").exists():
                raise SystemExit("STOP file")
            time.sleep(0.5)
        log["results"][n] = dict(tcp=s["tcp_pose"], measured=(out / f"NEXT_{n}").read_text().strip())
        (out / "touch.json").write_text(json.dumps(log, indent=1, default=float))   # after every target (an E-stop must not lose it)
        cell.move_l(up, speed=0.005); cell.move_l(look, speed=0.02)
        print(f"DONE {n}", flush=True)
    (out / "touch.json").write_text(json.dumps(log, indent=1, default=float)); print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
