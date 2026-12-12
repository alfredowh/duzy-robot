#!/usr/bin/env python3
"""Solve cell 04 camera calibration from a capture.py run (KIT-ADR-011). Reads only local files, writes nothing to the cell.

    ~/venvs/sim/bin/python solve.py local-only/calibration/<run> [--write]

1. cam2 (gripper, fisheye): intrinsics with cv2.fisheye and with the rational pinhole model; the lower RMS model is kept.
2. cam2 hand-eye: cv2.calibrateHandEye (Tsai, Park, Horaud, Andreff, Daniilidis), gripper = controller TCP pose;
   each method scored by the spread of the board pose in base over all views; the most consistent kept.
3. Board pose in base = mean over views of T_base_tcp * T_tcp_cam2 * T_cam2_board.
4. cam1 (fixed): the board does not move, so all cam1 views are one view: intrinsics nominal (8 mm / 5.86 um,
   principal point at the centre, no distortion) unless --cam1-fit, extrinsics T_base_cam1 = T_base_board * inv(T_cam1_board).
5. Compensation model: per-pose residual of the board (seen by cam2 through the chain) against its mean, in mm and deg,
   and a leave-one-out affine fit of the residual against the TCP position; kept only if it beats the constant model.
6. Checks: the TCP projected into every cam1 image (written as check_cam1_*.jpg) and the board corners seen in cam2
   projected into cam1 (px error).
--write: configs/calibration/cell04_cameras.yaml and the camera entries of code/sim/world/cell04_world.yaml.
"""
import argparse, json, math, pathlib, sys, time

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import board as B  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
WORLD = ROOT / "code" / "sim" / "world" / "cell04_world.yaml"
OUT_YAML = ROOT / "configs" / "calibration" / "cell04_cameras.yaml"
MIN_CORNERS = 10


def T_from_pose7(p):
    x, y, z, qx, qy, qz, qw = p
    T = np.eye(4)
    T[:3, :3] = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                          [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                          [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    T[:3, 3] = [x, y, z]
    return T


def T_rt(rvec, tvec):
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0]; T[:3, 3] = np.asarray(tvec, float).ravel(); return T


def inv(T):
    Ti = np.eye(4); Ti[:3, :3] = T[:3, :3].T; Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]; return Ti


def quat(R):
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(t + 1); q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]); q = [0, 0, 0, 0]
        q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q); return (q / np.linalg.norm(q) * (1 if q[3] >= 0 else -1)).tolist()


def rot_deg(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def mean_T(Ts):
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Ts)); R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M


def spread(Ts, M):
    dp = [np.linalg.norm(T[:3, 3] - M[:3, 3]) * 1000 for T in Ts]
    dr = [rot_deg(M[:3, :3].T @ T[:3, :3]) for T in Ts]
    return dp, dr


def load(run, first=0, last=10**6):
    recs = [json.loads(l) for l in (run / "poses.jsonl").read_text().splitlines() if l.strip()]
    by_i = {}
    for r in recs:
        by_i[r["i"]] = r          # a resumed run may repeat an index: keep the last
    board = B.make_board(); obj_all = board.getChessboardCorners()
    views = []
    for i in sorted(by_i):
        if i < first or i > last:
            continue
        r = by_i[i]; v = {"i": i, "tcp": T_from_pose7(r["state_before"]["tcp_pose"]), "q": r["state_before"]["position"]}
        for cam in ("cam1", "cam2"):
            img = cv2.imread(str(run / f"pose_{i:02d}_{cam}.jpg"))
            if img is None:
                v[cam] = None; continue
            cc, ids, _, _ = B.detect(img)
            v[cam] = None if cc is None or len(cc) < MIN_CORNERS else (obj_all[ids.ravel()].astype(np.float32), cc.reshape(-1, 2).astype(np.float32), ids.ravel())
            v[cam + "_size"] = (img.shape[1], img.shape[0])
        views.append(v)
    return views, obj_all


def calib_cam2(views, extra=()):
    """extra: views of other runs, used for the intrinsics only (each view has its own board pose anyway)."""
    vs = [v for v in views if v["cam2"] is not None]
    n_main = len(vs)
    vs = vs + [v for v in extra if v["cam2"] is not None]
    size = vs[0]["cam2_size"]
    obj = [v["cam2"][0].reshape(-1, 1, 3).astype(np.float64) for v in vs]
    img = [v["cam2"][1].reshape(-1, 1, 2).astype(np.float64) for v in vs]
    res = {}
    # fisheye (equidistant + k1..k4)
    K0 = np.array([[600.0, 0, size[0] / 2], [0, 600.0, size[1] / 2], [0, 0, 1]]); D0 = np.zeros((4, 1))
    try:
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
        rms, K, Dd, rv, tv = cv2.fisheye.calibrate(obj, img, size, K0, D0, flags=flags,
                                                   criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9))
        per = []
        for o, im, r, t in zip(obj, img, rv, tv):
            p, _ = cv2.fisheye.projectPoints(o, r, t, K, Dd); per.append(float(np.sqrt(np.mean(np.sum((p - im) ** 2, axis=2)))))
        res["fisheye"] = dict(rms=rms, K=K, D=Dd, rvecs=rv, tvecs=tv, per_view=per, fisheye=True)
    except cv2.error as e:
        print("fisheye calibrate failed:", e)
    # rational pinhole
    o32 = [o.astype(np.float32) for o in obj]; i32 = [i.astype(np.float32) for i in img]
    rms, K, Dd, rv, tv, _, _, per = cv2.calibrateCameraExtended(o32, i32, size, K0.copy(), np.zeros(8), flags=cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_USE_INTRINSIC_GUESS)[:8]
    res["rational"] = dict(rms=rms, K=K, D=Dd, rvecs=rv, tvecs=tv, per_view=per.ravel().tolist())
    for r in res.values():
        r["n_views_intrinsics"] = len(vs)
        r["rvecs"], r["tvecs"], r["per_view"] = list(r["rvecs"])[:n_main], list(r["tvecs"])[:n_main], list(r["per_view"])[:n_main]
    best = min(res, key=lambda k: res[k]["rms"])
    return vs[:n_main], res, best


def hand_eye(vs, cal, scale=1.0):
    """scale: true board size / nominal; scaling the board scales every camera-board translation by it."""
    R_g = [v["tcp"][:3, :3] for v in vs]; t_g = [v["tcp"][:3, 3] for v in vs]
    R_t = [cv2.Rodrigues(r)[0] for r in cal["rvecs"]]; t_t = [np.asarray(t).ravel() * scale for t in cal["tvecs"]]
    out = {}
    for name, m in [("tsai", cv2.CALIB_HAND_EYE_TSAI), ("park", cv2.CALIB_HAND_EYE_PARK), ("horaud", cv2.CALIB_HAND_EYE_HORAUD),
                    ("andreff", cv2.CALIB_HAND_EYE_ANDREFF), ("daniilidis", cv2.CALIB_HAND_EYE_DANIILIDIS)]:
        try:
            R, t = cv2.calibrateHandEye(R_g, t_g, R_t, t_t, method=m)
        except cv2.error as e:
            continue
        X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
        Tb = [v["tcp"] @ X @ T_rt(r, np.asarray(tt).ravel() * scale) for v, r, tt in zip(vs, cal["rvecs"], cal["tvecs"])]
        M = mean_T(Tb); dp, dr = spread(Tb, M)
        out[name] = dict(X=X, board=M, Tb=Tb, pos_rms_mm=float(np.sqrt(np.mean(np.square(dp)))), pos_max_mm=float(max(dp)),
                         rot_rms_deg=float(np.sqrt(np.mean(np.square(dr)))), rot_max_deg=float(max(dr)))
    best = min(out, key=lambda k: out[k]["pos_rms_mm"] + 2 * out[k]["rot_rms_deg"])
    return out, best


def loo_check(vs, cal, method, scale):
    """Solve the hand-eye without pose k, predict pose k's cam2 corners from the robot pose and the board, px + mm."""
    m = dict(tsai=cv2.CALIB_HAND_EYE_TSAI, park=cv2.CALIB_HAND_EYE_PARK, horaud=cv2.CALIB_HAND_EYE_HORAUD,
             andreff=cv2.CALIB_HAND_EYE_ANDREFF, daniilidis=cv2.CALIB_HAND_EYE_DANIILIDIS)[method]
    R_t = [cv2.Rodrigues(r)[0] for r in cal["rvecs"]]; t_t = [np.asarray(t).ravel() * scale for t in cal["tvecs"]]
    px, mm = [], []
    for k in range(len(vs)):
        idx = [i for i in range(len(vs)) if i != k]
        R, t = cv2.calibrateHandEye([vs[i]["tcp"][:3, :3] for i in idx], [vs[i]["tcp"][:3, 3] for i in idx],
                                    [R_t[i] for i in idx], [t_t[i] for i in idx], method=m)
        X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
        Bm = mean_T([vs[i]["tcp"] @ X @ T_rt(cal["rvecs"][i], t_t[i]) for i in idx])
        T_c_b = inv(vs[k]["tcp"] @ X) @ Bm
        o, im = vs[k]["cam2"][0] * scale, vs[k]["cam2"][1]
        pc = (T_c_b @ np.c_[o, np.ones(len(o))].T)[:3].T
        if cal.get("fisheye"):
            p, _ = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal["K"], cal["D"])
        else:
            p, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), cal["K"], cal["D"])
        px.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - im) ** 2, axis=1)))))
        T_obs = T_rt(cal["rvecs"][k], t_t[k])
        mm.append(float(np.linalg.norm(T_obs[:3, 3] - T_c_b[:3, 3]) * 1000))
    return dict(px_rms=float(np.sqrt(np.mean(np.square(px)))), px_max=float(max(px)), mm_rms=float(np.sqrt(np.mean(np.square(mm)))), mm_max=float(max(mm)))


def compare_other(path, X, K):
    """Deltas against another cam2 calibration file (e.g. the organisers' wizard output at 1024x768)."""
    try:
        d = json.loads(pathlib.Path(path).read_text())
    except Exception as e:
        return {"error": str(e)}
    f = 2048 / d["image_size"][0]
    t = np.array(d["tool_from_camera"]["translation"]); Ro = np.array(d["tool_from_camera"]["matrix"])[:3, :3]
    return dict(file=str(path), fx_full=round(d["intrinsics"]["fx"] * f, 2), fx_ours=round(float(K[0, 0]), 2),
                t_other_mm=np.round(t * 1000, 1).tolist(), t_ours_mm=np.round(X[:3, 3] * 1000, 1).tolist(),
                dt_mm=round(float(np.linalg.norm(t - X[:3, 3]) * 1000), 2), drot_deg=round(rot_deg(Ro.T @ X[:3, :3]), 3))


def compensation(vs, he):
    """Residual of the board seen through the chain, per pose, and an affine fit against the TCP position (LOO)."""
    M = he["board"]; res = np.array([T[:3, 3] - M[:3, 3] for T in he["Tb"]]) * 1000
    P = np.array([v["tcp"][:3, 3] for v in vs])
    A = np.c_[P, np.ones(len(P))]
    loo = []
    for k in range(len(P)):
        m = np.arange(len(P)) != k
        W, *_ = np.linalg.lstsq(A[m], res[m], rcond=None)
        loo.append(np.linalg.norm(res[k] - A[k] @ W))
    W, *_ = np.linalg.lstsq(A, res, rcond=None)
    const = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    affine_loo = float(np.sqrt(np.mean(np.square(loo))))
    return dict(per_pose_mm=[[round(float(x), 2) for x in r] for r in res], const_rms_mm=const, affine_loo_rms_mm=affine_loo,
                affine_W=W.T.tolist(), use_affine=bool(affine_loo < 0.8 * const))


def cam1_solve(views, board_base, fit):
    vs = [v for v in views if v["cam1"] is not None]
    size = vs[0]["cam1_size"]
    o = np.concatenate([v["cam1"][0] for v in vs]); im = np.concatenate([v["cam1"][1] for v in vs])
    f = 0.008 / 5.86e-6
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]]); Dd = np.zeros(5)
    if fit:   # one static board: fit focal + k1 only, principal point fixed
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
                 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        _, K, Dd, _, _ = cv2.calibrateCamera([vs[0]["cam1"][0]], [vs[0]["cam1"][1]], size, K, Dd, flags=flags)
        Dd = Dd.ravel()
    ok, rv, tv = cv2.solvePnP(o, im, K, Dd, flags=cv2.SOLVEPNP_ITERATIVE)
    p, _ = cv2.projectPoints(o, rv, tv, K, Dd)
    rms = float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - im) ** 2, axis=1))))
    T_c1_board = T_rt(rv, tv)
    T_base_c1 = board_base @ inv(T_c1_board)
    # per-view stability of the static board (camera noise)
    jit = []
    for v in vs:
        _, r1, t1 = cv2.solvePnP(v["cam1"][0], v["cam1"][1], K, Dd)
        jit.append(np.linalg.norm(t1.ravel() - tv.ravel()) * 1000)
    return dict(K=K, D=Dd, rms=rms, T_base_cam=T_base_c1, size=size, board_jitter_mm=float(max(jit)), n_views=len(vs))


def checks(run, views, cam1, board_base, obj_all):
    """Board corners from the chain projected into cam1 (px), and the TCP drawn into each cam1 image."""
    K, Dd, Tc = cam1["K"], cam1["D"], inv(cam1["T_base_cam"])
    pts_base = (board_base @ np.c_[obj_all, np.ones(len(obj_all))].T)[:3].T
    errs = []
    for v in views:
        if v["cam1"] is None:
            continue
        pc = (Tc @ np.c_[pts_base, np.ones(len(pts_base))].T)[:3].T
        p, _ = cv2.projectPoints(pc[v["cam1"][2]], np.zeros(3), np.zeros(3), K, Dd)
        errs.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - v["cam1"][1]) ** 2, axis=1)))))
    for v in [v for v in views if v["cam1"] is not None][::3]:
        img = cv2.imread(str(run / f"pose_{v['i']:02d}_cam1.jpg"))
        tcp = (Tc @ np.r_[v["tcp"][:3, 3], 1])[:3]
        p, _ = cv2.projectPoints(tcp.reshape(1, 3), np.zeros(3), np.zeros(3), K, Dd)
        u, w = p.ravel().astype(int)
        cv2.drawMarker(img, (u, w), (0, 0, 255), cv2.MARKER_CROSS, 60, 4)
        cv2.putText(img, "TCP (controller) projected", (u + 20, w - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imwrite(str(run / f"check_cam1_tcp_{v['i']:02d}.jpg"), img)
    return dict(board_chain_in_cam1_px=float(np.mean(errs)) if errs else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--write", action="store_true"); ap.add_argument("--cam1-fit", action="store_true")
    ap.add_argument("--intrinsics-from", nargs="*", help="other run folders whose cam2 views join the intrinsics only")
    ap.add_argument("--first", type=int, default=0, help="ignore poses before this index (e.g. the board was moved)")
    ap.add_argument("--last", type=int, default=10**6)
    ap.add_argument("--compare", help="another cam2 calibration json (tool_from_camera, intrinsics) to compare with")
    ap.add_argument("--scale", type=float, help="board scale (true/nominal); default: the one the robot chain finds")
    a = ap.parse_args()
    run = pathlib.Path(a.run).resolve()
    views, obj_all = load(run, a.first, a.last)
    print(f"views {len(views)}: cam1 ok {sum(v['cam1'] is not None for v in views)}, cam2 ok {sum(v['cam2'] is not None for v in views)}")
    extra = []
    for d in a.intrinsics_from or []:
        extra += load(pathlib.Path(d).resolve())[0]
    vs2, cals, best = calib_cam2(views, extra)
    for k, c in cals.items():
        print(f"cam2 {k}: rms {c['rms']:.3f} px, worst view {max(c['per_view']):.3f} px, fx {c['K'][0,0]:.1f} fy {c['K'][1,1]:.1f} cx {c['K'][0,2]:.1f} cy {c['K'][1,2]:.1f}")
    print("cam2 model kept:", best)
    # board print scale: the scale that makes the board stand still in base through the robot chain (Park)
    scales = np.arange(0.85, 1.10, 0.0025)
    sc_err = []
    for sc in scales:
        h, _ = hand_eye(vs2, cals[best], sc); sc_err.append(h["park"]["pos_rms_mm"])
    k0 = int(np.argmin(sc_err)); scale = float(scales[k0])
    scale = a.scale if a.scale else 1.0   # board.py holds the ruler-measured size; the chain's scale is only reported
    print(f"board scale (robot chain): best {scales[k0]:.4f} (spread {sc_err[k0]:.2f} mm; at 1.0: {sc_err[int(np.argmin(abs(scales-1)))]:.2f} mm) -> "
          f"square {B.BOARD_SQUARE_M*scales[k0]*1000:.2f} mm; used {scale:.4f}")
    he_all = {}
    for k in cals:
        he, hb = hand_eye(vs2, cals[k], scale); he_all[k] = (he, hb)
        for n, h in he.items():
            print(f"  [{k}] hand-eye {n:10s}: board spread pos rms {h['pos_rms_mm']:.2f} max {h['pos_max_mm']:.2f} mm, rot rms {h['rot_rms_deg']:.3f} max {h['rot_max_deg']:.3f} deg, t {np.round(h['X'][:3,3]*1000,1).tolist()} mm")
    he, hb = he_all[best]; H = he[hb]
    print(f"hand-eye kept: {best}/{hb}")
    # agreement between methods
    agree_t = max(np.linalg.norm(h["X"][:3, 3] - H["X"][:3, 3]) * 1000 for h in he.values())
    agree_r = max(rot_deg(H["X"][:3, :3].T @ h["X"][:3, :3]) for h in he.values())
    print(f"method agreement: translation within {agree_t:.2f} mm, rotation within {agree_r:.3f} deg")
    loo = loo_check(vs2, cals[best], hb, scale)
    print(f"leave-one-out hand-eye: cam2 corners predicted from the robot pose: rms {loo['px_rms']:.2f} px (max {loo['px_max']:.2f}), board position {loo['mm_rms']:.2f} mm rms (max {loo['mm_max']:.2f})")
    other = compare_other(a.compare, H["X"], cals[best]["K"]) if a.compare else None
    if other:
        print("vs other calibration:", other)
    comp = compensation(vs2, H)
    print(f"compensation: constant rms {comp['const_rms_mm']:.2f} mm, affine LOO rms {comp['affine_loo_rms_mm']:.2f} mm, use affine {comp['use_affine']}")
    for v in views:   # apply the board scale to every object point (cam1 PnP and checks use them)
        for cam in ("cam1", "cam2"):
            if v[cam] is not None:
                v[cam] = (v[cam][0] * scale, v[cam][1], v[cam][2])
    obj_all = obj_all * scale
    c1 = cam1_solve(views, H["board"], a.cam1_fit)
    print(f"cam1: rms {c1['rms']:.3f} px (fx {c1['K'][0,0]:.1f}, {'fitted' if a.cam1_fit else 'nominal'}), static board jitter {c1['board_jitter_mm']:.2f} mm, position in base {np.round(c1['T_base_cam'][:3,3],4).tolist()}")
    chk = checks(run, views, c1, H["board"], obj_all)
    print(f"check: board (chain via cam2 + robot) projected into cam1: mean {chk['board_chain_in_cam1_px']:.2f} px")
    # flange frame for the world model: T_flange_tcp from the world's tcp_offset
    w = yaml.safe_load(WORLD.read_text()); to = w["robot"]["tcp_offset"]
    T_ft = np.eye(4); T_ft[:3, 3] = to["xyz"]
    T_flange_cam2 = T_ft @ H["X"]
    c2 = cals[best]
    summary = dict(run=str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run), solved=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   board=dict(squares=list(B.BOARD_SQUARES), square_m=round(B.BOARD_SQUARE_M * scale, 6), marker_m=round(B.BOARD_MARKER_M * scale, 6),
                              dictionary="DICT_4X4_50", scale_vs_nominal=round(scale, 4),
                              scale_source="board.py: BB's ruler measurement of a marker (21 mm vs 22 nominal); robot-chain best scale reported in chain_scale",
                              chain_scale=round(float(scales[k0]), 4),
                              T_base_board=dict(xyz=H["board"][:3, 3].round(5).tolist(), quat_xyzw=np.round(quat(H["board"][:3, :3]), 6).tolist())),
                   cam2=dict(size=list(vs2[0]["cam2_size"]), model=best, rms_px=round(float(c2["rms"]), 4),
                             per_view_px=[round(float(x), 3) for x in c2["per_view"]],
                             K=np.round(c2["K"], 3).tolist(), D=np.round(np.ravel(c2["D"]), 6).tolist(),
                             other_model={k: round(float(c["rms"]), 4) for k, c in cals.items() if k != best},
                             hand_eye=dict(method=hb, parent="tcp (controller tcp_pose)",
                                           T_tcp_cam=dict(xyz=H["X"][:3, 3].round(5).tolist(), quat_xyzw=np.round(quat(H["X"][:3, :3]), 6).tolist()),
                                           T_flange_cam=dict(xyz=T_flange_cam2[:3, 3].round(5).tolist(), quat_xyzw=np.round(quat(T_flange_cam2[:3, :3]), 6).tolist()),
                                           board_spread_pos_rms_mm=round(H["pos_rms_mm"], 3), board_spread_pos_max_mm=round(H["pos_max_mm"], 3),
                                           board_spread_rot_rms_deg=round(H["rot_rms_deg"], 4), board_spread_rot_max_deg=round(H["rot_max_deg"], 4),
                                           methods_agree_mm=round(agree_t, 3), methods_agree_deg=round(agree_r, 4),
                                           all_methods={n: dict(pos_rms_mm=round(h["pos_rms_mm"], 3), rot_rms_deg=round(h["rot_rms_deg"], 4)) for n, h in he.items()}),
                             n_views=len(vs2), n_views_intrinsics=c2.get("n_views_intrinsics", len(vs2))),
                   cam1=dict(size=list(c1["size"]), model="pinhole", rms_px=round(c1["rms"], 4), K=np.round(c1["K"], 3).tolist(), D=np.round(c1["D"], 6).tolist(),
                             intrinsics_source="fitted focal + k1 on one static board view" if a.cam1_fit else "nominal 8 mm / 5.86 um, centre, no distortion (one static board view cannot calibrate it)",
                             T_base_cam=dict(xyz=c1["T_base_cam"][:3, 3].round(5).tolist(), quat_xyzw=np.round(quat(c1["T_base_cam"][:3, :3]), 6).tolist()),
                             static_board_jitter_mm=round(c1["board_jitter_mm"], 3), n_views=c1["n_views"]),
                   checks=dict(leave_one_out_hand_eye=loo, other_calibration=other,
                               cam1_tcp_projection_images="check_cam1_tcp_*.jpg in the run folder",
                               note="cam1 extrinsics come from the same board pose, so its 0.2 px is cam1's own PnP fit, not an independent check"),
                   compensation=comp)
    (run / "solve.json").write_text(json.dumps(summary, indent=1, default=float))
    print("wrote", run / "solve.json")
    if a.write:
        write(summary, T_flange_cam2, c1, H["board"])
    return 0


def write(s, T_flange_cam2, c1, board_base):
    s = json.loads(json.dumps(s, default=float))
    OUT_YAML.parent.mkdir(parents=True, exist_ok=True)
    hdr = ("# Cell 04 (UFactory_850_3) camera calibration, our own (KIT-ADR-011, task 01.1.T7). Solved by\n"
           "# code/vision/calibration/solve.py from a capture.py run; nothing was written to the cell or the Jetson\n"
           "# (the organisers' calibration is untouched). Units: m, px; quaternions x,y,z,w; OpenCV camera axes.\n")
    OUT_YAML.write_text(hdr + yaml.safe_dump(s, sort_keys=False, width=140))
    w = yaml.safe_load(WORLD.read_text())
    date = s["solved"]
    c2 = s["cam2"]; he = c2["hand_eye"]
    w["frames"]["cam2"] = dict(parent="flange_mount", xyz=he["T_flange_cam"]["xyz"], quat_xyzw=he["T_flange_cam"]["quat_xyzw"],
                               source=f"hand-eye ({he['method']}) from ChArUco, {c2['n_views']} poses, solve.py {date}; flange = tcp * inv(tcp_offset)",
                               confidence="high" if he["board_spread_pos_rms_mm"] < 2 else "medium",
                               note=f"board spread {he['board_spread_pos_rms_mm']} mm rms / {he['board_spread_rot_rms_deg']} deg rms; methods agree {he['methods_agree_mm']} mm")
    # cam1 frame: keep parent board (the world's convention), computed from base
    T_base_wb = np.eye(4)
    fb = w["frames"]["board"]
    T_base_wb = T_from_pose7([*fb["xyz"], *fb["quat_xyzw"]]) if fb.get("parent") == "base" else T_base_wb
    T_wb_c1 = inv(T_base_wb) @ c1["T_base_cam"]
    w["frames"]["cam1"] = dict(parent=fb and "board", xyz=T_wb_c1[:3, 3].round(5).tolist(), quat_xyzw=np.round(quat(T_wb_c1[:3, :3]), 6).tolist(),
                               source=f"ChArUco: T_base_cam1 = board (via robot + cam2 hand-eye) * inv(PnP in cam1), solve.py {date}",
                               confidence="medium", note=f"T_base_cam1 xyz {s['cam1']['T_base_cam']['xyz']}; intrinsics {s['cam1']['intrinsics_source']}")
    K2 = c2["K"]
    # the world keeps cam2 at the recorded/dataset size 1024 x 768 (2x2 binning): fx/2, (c + 0.5)/2 - 0.5;
    # the full 2048 x 1536 intrinsics go under intrinsics_full
    w["cameras"]["cam2"]["intrinsics_full"] = dict(size=c2["size"], fx=K2[0][0], fy=K2[1][1], cx=K2[0][2], cy=K2[1][2], dist=c2["D"])
    K2 = [[K2[0][0] / 2, 0, (K2[0][2] + 0.5) / 2 - 0.5], [0, K2[1][1] / 2, (K2[1][2] + 0.5) / 2 - 0.5], [0, 0, 1]]
    w["cameras"]["cam2"]["size"] = [c2["size"][0] // 2, c2["size"][1] // 2]
    w["cameras"]["cam2"]["intrinsics"] = dict(fx=round(K2[0][0], 3), fy=round(K2[1][1], 3), cx=round(K2[0][2], 3), cy=round(K2[1][2], 3), dist=c2["D"],
                                              model="opencv fisheye (equidistant, k1..k4)" if c2["model"] == "fisheye" else "opencv rational (k1..k6, p1, p2)",
                                              rms_px=c2["rms_px"], source=f"ChArUco, solve.py {date}", confidence="high" if c2["rms_px"] < 1 else "medium")
    K1 = s["cam1"]["K"]
    w["cameras"]["cam1"]["intrinsics"] = dict(fx=K1[0][0], fy=K1[1][1], cx=K1[0][2], cy=K1[1][2], dist=s["cam1"]["D"], rms_px=s["cam1"]["rms_px"],
                                              source=s["cam1"]["intrinsics_source"] + f", solve.py {date}", confidence="medium")
    w["calibration"] = dict(file="configs/calibration/cell04_cameras.yaml", solved=date, adr="KIT-ADR-011")
    WORLD.write_text(yaml.safe_dump(w, sort_keys=False, width=140))
    print("wrote", OUT_YAML, "and", WORLD)


if __name__ == "__main__":
    sys.exit(main())
