"""The team's insertion networks behind our estimator interface, and the agreement gate (KIT-ADR-008 am.21 add.1).

Two networks give a 6-DoF correction with a confidence for the plug above Port A (`port_a`); NVIDIA Cosmos Reason only confirms or vetoes:
  kosma   Kosma's fused cam1 + cam2 insertion network (duzy-robot `insertion-net` 9f056f9, FusionNet, vendored code in
          code/vision/estimators/vendor_duzy/insertion_net/). Weights {SFP,SC}_{coarse,fine}.pt (not in git).
  michal  Michal's wrist CNN (duzy-robot `feature/cable-insertion-sim` 725e401, vendored in vendor_duzy/cable_insertion_sim/):
          relative192 / relative256 (6-DoF) or jitter256 (v3, dx / dy / dyaw). Only jitter256 is in git (correction_models_cuda/).
Both answer in socket axes about the plug tip (a lateral shift d and a rotation phi that bring the plug onto the socket axis); this module
turns that into a TOOL-frame relative move D (X_new = X @ D) with Kosma's tool_delta at gain 1, no clamp and no height change, so it can be
set side by side with our port-local estimate (`residual` of insert_stage.look_once: the tool-frame move ours wants from the look pose).

    net = load(cfg)                                   # NetworkEstimator; never raises: missing weights = that net answers "unavailable"
    a = net.estimate(cam2_bgr, cam1_bgr, tcp_pose)    # {"dx_mm","dy_mm","dz_mm","dyaw_deg","conf","info":{"D", "tilt_deg", ...}} or {"error"}
    g = gate(a, ours_residual, min_conf)              # {"decision": "apply" | "fallback", "reason", "d_xy_mm", "d_yaw_deg", ...}
    v = cosmos_pre_insert(cam1_path, cam2_path)       # {"veto": True | False, "verdict": ...}: good False = veto; unreachable = no veto

DECISIONS MADE HERE (the brief did not fix them; named constants, logged in every record, listed in the report):
  * The gate compares the RAW network answer (its mean mu, mapped at gain 1), never Kosma's controller step (gain 0.85, 3 mm clamp, zero
    on aligned / look_again, a height move on a stage switch): those would agree falsely at zero or disagree on the gain alone.
  * Combining the two networks (NETS_AGREE_MM / NETS_AGREE_DEG): both answer and agree with each other -> inverse-variance mean;
    both answer and disagree -> no network answer (fallback to ours, logged); one answers -> that one alone.
  * Tilt (rx, ry: ours cannot see it): applied only when BOTH networks answer and agree on it within NETS_AGREE_DEG; else zeroed (logged).
  * Michal's net has no confidence output: its sigma is the spread of its answers over MICHAL_SHIFTS_PX image shifts (it was trained
    jitter-invariant, +-6 px), then the same conf formula as Kosma's adapter; plus wrist_servo's own range gate.
  * FUSION_MIN_CONF = exp(-(0.35 / 1.0 + 1.5 / 3.0)) = 0.427: Kosma's SIGMA_MAX (0.35 mm, 1.5 deg, the sigma above which his controller
    does not trust "aligned") put into his adapter's conf formula.
  * Kosma's stage (coarse / fine) is chosen from the MEASURED tip height above the mouth (tcp + frames), not from his controller's state;
    outside both training ranges there is no answer.
  * cam2: both networks get the native 1024x768 frame; our stream delivers 960x720 (same 4:3 aspect): resized EXPLICITLY here (the
    resize is logged in info.cam2). Michal's preprocess only crops an exact 1024x768 frame. A frame of another aspect is refused.
    cam1: resized to the native 1920x1200 (the stream gives 960x600).
  * Michal's frame: his relative action is taken as socket axes about the tip, the same as Kosma's (ASSUMED: his `grip` virtual point =
    the tip in the seated socket orientation); sign check on the cell before trusting it (FUSION_RUNBOOK step 2).
Frames: fusion_frames_cell04.json (frames_check.py: Kosma's export moved onto our port_a / port_b, 11.8 mm datum fixed).
cam1 calibration: ours, configs/calibration/cell04_cam1_20261213-0539.json (identical to his calibrations/cam1_20261213.json).
torch is imported only when weights are loaded (the offline tests run in ~/venvs/sim without torch, with stub networks).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
TASK = HERE.parents[2]
EST_DIR = VISION / "estimators"
VENDOR_KOSMA = EST_DIR / "vendor_duzy" / "insertion_net"
VENDOR_MICHAL = EST_DIR / "vendor_duzy" / "cable_insertion_sim"
FRAMES = EST_DIR / "fusion_frames_cell04.json"
CAM1_CAL = TASK / "configs" / "calibration" / "cell04_cam1_20261213-0539.json"
PLUG = "SFP"                    # Port A takes the SFP plug (owner, am.21 add.1: target = port_a)

GATE_MM, GATE_DEG = 0.5, 1.0    # the brief: the network is applied only within 0.5 mm and 1 deg of our port-local estimate
FUSION_MIN_CONF = round(math.exp(-(0.35 / 1.0 + 1.5 / 3.0)), 3)   # 0.427, see the module text
NETS_AGREE_MM, NETS_AGREE_DEG = 0.5, 1.0
FINE_RANGE_MM = (2.0, 22.0)     # Kosma: fine 3-20 mm (runbook), coarse 25-50 mm; small margins, outside = no answer
COARSE_RANGE_MM = (23.0, 52.0)
MICHAL_RANGE_MM = (9.0, 21.0)   # wrist_servo: the tip must stay 9-21 mm above the rim
MICHAL_SHIFTS_PX = ((0, 0), (4, 0), (-4, 0), (0, 4), (0, -4))
MICHAL_LIMITS = {"mm": 12.0, "deg": 10.0, "dz_mm": 3.0}   # wrist_servo: outside the training range
MICHAL_KINDS = ("relative192", "relative256", "jitter256")
NATIVE = {"cam1": (1920, 1200), "cam2": (1024, 768)}
STEP_MAX_MM, STEP_MAX_DEG = 3.0, 3.0   # correct.MAX_STEP_MM / MAX_STEP_DEG: the network step is clamped like ours
KEYS = ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg")


def _vendor(path):
    p = str(path)
    if p not in sys.path:
        sys.path.append(p)      # appended: a vendored module never shadows one of ours


def _fc():
    _vendor(VENDOR_KOSMA)
    import fusion_controller
    return fusion_controller


def native(frame, cam):
    """(frame at the native size of `cam`, info). Same aspect ratio only (a crop or a letterbox would change the geometry)."""
    import cv2
    W, H = NATIVE[cam]
    h, w = frame.shape[:2]
    if abs(h / w - H / W) > 0.01 * H / W:
        raise ValueError(f"{cam}: frame {w}x{h} does not have the aspect ratio of {W}x{H}")
    info = {"in": [w, h], "native": [W, H], "scale": round(W / w, 4), "resized": (w, h) != (W, H)}
    if (w, h) == (W, H):
        return frame, info
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR if w < W else cv2.INTER_AREA), info


def conf_of(sigma):
    """Kosma's adapter formula: exp(-(|sigma_xy| / 1 mm + |sigma_rot| / 3 deg))"""
    s = np.asarray([sigma[k] for k in KEYS], float)
    return float(math.exp(-(np.linalg.norm(s[:2]) / 1.0 + np.linalg.norm(s[2:5]) / 3.0)))


class Frames:
    """Kosma's socket frames (fusion_frames_cell04.json) with his geometry (vendored fusion_controller)"""

    def __init__(self, path=FRAMES, seated_tcp=None, plug=PLUG):
        """seated_tcp: the TCP pose with the plug seated in the port (our program's lin_insert_deep). Kosma's Frames.calibrate then takes
        the tip-in-tool from it when it differs from his sim grasp by more than 10 mm (measured: 38 mm and a 52 deg grasp rotation on
        world-1020), or moves the socket onto the tip when it is closer (a board error). calib = his report."""
        self.path = str(path)
        self.fc = _fc()
        self.f = self.fc.Frames.load(path)
        self.calib = self.f.calibrate(plug, list(seated_tcp)) if seated_tcp is not None else None

    def tip_height_mm(self, tcp_pose, plug=PLUG):
        X = self.fc.T_from_pose(tcp_pose)
        tip = (X @ np.r_[self.f.tip_in_tool(plug), 1])[:3]
        R_S = self.f.socket_R(plug)
        return float(R_S[:, 2] @ (tip - self.f.socket_p(plug))) * 1000

    def tool_D(self, tcp_pose, mu, plug=PLUG):
        """tool-frame 4x4 of the raw answer: gain 1, no clamp, no height change"""
        d = [mu["dx_mm"], mu["dy_mm"]]
        phi = [mu["rx_deg"], mu["ry_deg"], mu["rz_deg"]]
        return self.fc.tool_delta(tcp_pose, self.f, plug, d, phi, None)


class KosmaNet:
    """FusionNet coarse + fine; nets = {"coarse": obj, "fine": obj} with estimate(cam2, cam1, cam1_centre) -> fusion_model.Estimator dict"""
    who = "kosma"

    def __init__(self, weights=None, frames=None, cal=CAM1_CAL, plug=PLUG, nets=None):
        self.frames, self.plug = frames, plug
        self.cal = json.loads(pathlib.Path(cal).read_text())
        self.nets, self.error = nets, None
        self.weights = str(weights) if weights else None
        if nets is None:
            self.nets = {}
            if not weights:
                self.error = "no weights given (--fusion-kosma-weights)"
            else:
                missing = [s for s in ("coarse", "fine") if not (pathlib.Path(weights) / f"{plug}_{s}.pt").is_file()]
                if missing:
                    self.error = f"weights missing in {weights}: " + ", ".join(f"{plug}_{s}.pt" for s in missing)
                else:
                    try:
                        _vendor(VENDOR_KOSMA)
                        from fusion_model import Estimator
                        self.nets = {s: Estimator(pathlib.Path(weights) / f"{plug}_{s}.pt") for s in ("coarse", "fine")}
                    except Exception as e:  # noqa: BLE001  (no torch, a bad checkpoint: the net is unavailable, logged)
                        self.error = f"{type(e).__name__}: {e}"
        self.ctl = self.frames.fc.Controller() if self.frames else None

    def reset(self):
        if self.ctl:
            self.ctl.reset()

    def estimate(self, cam2, cam1, tcp_pose):
        if self.error:
            return {"who": self.who, "error": self.error}
        h = self.frames.tip_height_mm(tcp_pose, self.plug)
        stage = "fine" if FINE_RANGE_MM[0] <= h <= FINE_RANGE_MM[1] else "coarse" if COARSE_RANGE_MM[0] <= h <= COARSE_RANGE_MM[1] else None
        if stage is None:
            return {"who": self.who, "height_mm": round(h, 2), "error": f"tip {h:.1f} mm above the mouth: outside fine {FINE_RANGE_MM} and "
                                                                          f"coarse {COARSE_RANGE_MM} mm"}
        try:
            centre = self.frames.fc.cam1_centre(tcp_pose, self.frames.f, self.plug, self.cal) if cam1 is not None else None
            r = self.nets[stage].estimate(cam2, cam1, centre)
        except Exception as e:  # noqa: BLE001
            return {"who": self.who, "stage": stage, "height_mm": round(h, 2), "error": f"{type(e).__name__}: {e}"}
        mu = {k: float(r[k]) for k in KEYS}
        sigma = {k: float(r["sigma"][k]) for k in KEYS}
        out = {"who": self.who, "stage": stage, "height_mm": round(h, 2), "mu": mu, "sigma": sigma, "conf": conf_of(sigma),
               "net_height_mm": float(r.get("height_mm", float("nan"))), "views": r.get("views_used"),
               "cam1_centre": None if centre is None else [float(v) for v in centre]}
        try:   # his controller's decision, LOGGED ONLY (it never drives the gate)
            act = self.ctl.update([mu[k] for k in KEYS] + [out["net_height_mm"]], [sigma[k] for k in KEYS] + [1.0])
            out["kosma_status"] = act["status"]
        except Exception as e:  # noqa: BLE001
            out["kosma_status"] = f"n/a ({type(e).__name__})"
        return out


class MichalNet:
    """wrist CNN; predictor(bgr_1024x768) -> array of 6 (relative: local x, y, z mm, rotvec deg) or 3 (jitter256: dx, dy mm, dyaw deg)"""
    who = "michal"

    def __init__(self, weights=None, kind=None, plug=PLUG, predictor=None, frames=None):
        self.plug, self.frames, self.predictor, self.error, self.kind = plug, frames, predictor, None, kind
        self.weights = str(weights) if weights else None
        if predictor is None:
            if not weights:
                self.error = "no weights given (--fusion-michal-weights)"
            else:
                kinds = [kind] if kind else list(MICHAL_KINDS)
                found = [k for k in kinds if (pathlib.Path(weights) / f"{plug}_{k}.pt").is_file()]
                if not found:
                    self.error = f"no {plug}_{{{','.join(kinds)}}}.pt in {weights}"
                else:
                    self.kind = found[0]
                    try:
                        _vendor(VENDOR_MICHAL)
                        from predict_correction import Predictor
                        self.predictor = Predictor(plug, self.kind, pathlib.Path(weights))
                    except Exception as e:  # noqa: BLE001
                        self.error = f"{type(e).__name__}: {e}"

    @staticmethod
    def shifted(bgr, dx, dy):
        if not dx and not dy:
            return bgr
        import cv2
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(bgr, M, (bgr.shape[1], bgr.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    def estimate(self, cam2, cam1, tcp_pose):
        if self.error:
            return {"who": self.who, "error": self.error}
        h = self.frames.tip_height_mm(tcp_pose, self.plug) if self.frames else None
        if h is not None and not MICHAL_RANGE_MM[0] <= h <= MICHAL_RANGE_MM[1]:
            return {"who": self.who, "height_mm": round(h, 2), "error": f"tip {h:.1f} mm above the mouth: outside {MICHAL_RANGE_MM} mm"}
        try:
            preds = np.array([np.asarray(self.predictor(self.shifted(cam2, dx, dy)), float).ravel() for dx, dy in MICHAL_SHIFTS_PX])
        except Exception as e:  # noqa: BLE001
            return {"who": self.who, "error": f"{type(e).__name__}: {e}"}
        p, s = preds[0], preds.std(0)
        if p.shape == (6,):
            mu = {"dx_mm": p[0], "dy_mm": p[1], "rx_deg": p[3], "ry_deg": p[4], "rz_deg": p[5]}
            sigma = {"dx_mm": s[0], "dy_mm": s[1], "rx_deg": s[3], "ry_deg": s[4], "rz_deg": s[5]}
            dz, dist, ang = float(p[2]), float(np.linalg.norm(p[:3])), float(np.linalg.norm(p[3:]))
        elif p.shape == (3,):
            mu = {"dx_mm": p[0], "dy_mm": p[1], "rx_deg": 0.0, "ry_deg": 0.0, "rz_deg": p[2]}
            sigma = {"dx_mm": s[0], "dy_mm": s[1], "rx_deg": 0.0, "ry_deg": 0.0, "rz_deg": s[2]}
            dz, dist, ang = 0.0, float(np.hypot(p[0], p[1])), abs(float(p[2]))
        else:
            return {"who": self.who, "error": f"unexpected output shape {p.shape}"}
        mu = {k: float(v) for k, v in mu.items()}
        sigma = {k: float(v) for k, v in sigma.items()}
        out = {"who": self.who, "kind": self.kind, "height_mm": None if h is None else round(h, 2), "mu": mu, "sigma": sigma,
               "conf": conf_of(sigma), "local_dz_mm": dz, "tilt_observed": p.shape == (6,)}
        if not np.isfinite(preds).all() or dist > MICHAL_LIMITS["mm"] or ang > MICHAL_LIMITS["deg"] or abs(dz) > MICHAL_LIMITS["dz_mm"]:
            out["error"] = f"outside the training range (|d| {dist:.2f} mm, angle {ang:.2f} deg, local dz {dz:.2f} mm)"
        return out


def nets_disagree(a, b):
    """(lateral mm, yaw deg, tilt deg) between two answers"""
    ma, mb = a["mu"], b["mu"]
    return (math.hypot(ma["dx_mm"] - mb["dx_mm"], ma["dy_mm"] - mb["dy_mm"]), abs(ma["rz_deg"] - mb["rz_deg"]),
            math.hypot(ma["rx_deg"] - mb["rx_deg"], ma["ry_deg"] - mb["ry_deg"]))


def combine(answers):
    """the network answer from Kosma's and Michal's: {"mu", "sigma", "conf", "sources", "tilt"} or {"error", "sources"}"""
    ok = [a for a in answers if not a.get("error")]
    rec = {"sources": [a["who"] for a in ok]}
    if not ok:
        return {**rec, "error": "no network answer: " + "; ".join(f"{a['who']}: {a.get('error')}" for a in answers)}
    if len(ok) == 1:
        a = ok[0]
        mu = dict(a["mu"], rx_deg=0.0, ry_deg=0.0)
        return {**rec, "mu": mu, "sigma": a["sigma"], "conf": a["conf"],
                "tilt": f"zeroed: one network only ({a['who']}); tilt needs both to agree"}
    a, b = ok
    lat, yaw, tilt = nets_disagree(a, b)
    rec["nets_disagree"] = {"lateral_mm": round(lat, 3), "yaw_deg": round(yaw, 3), "tilt_deg": round(tilt, 3)}
    if lat > NETS_AGREE_MM or yaw > NETS_AGREE_DEG:
        return {**rec, "error": f"the networks disagree: {lat:.2f} mm, yaw {yaw:.2f} deg (limit {NETS_AGREE_MM} mm, {NETS_AGREE_DEG} deg)"}
    mu, sigma = {}, {}
    for k in KEYS:
        va, vb = max(a["sigma"][k], 1e-3) ** 2, max(b["sigma"][k], 1e-3) ** 2
        mu[k] = (a["mu"][k] / va + b["mu"][k] / vb) / (1 / va + 1 / vb)
        sigma[k] = math.sqrt(1 / (1 / va + 1 / vb))
    both_tilt = all(x.get("tilt_observed", True) for x in ok)
    if tilt > NETS_AGREE_DEG or not both_tilt:
        mu["rx_deg"] = mu["ry_deg"] = 0.0
        rec["tilt"] = "zeroed: " + ("one network does not observe tilt (jitter256)" if not both_tilt else f"networks disagree on it by {tilt:.2f} deg")
    else:
        rec["tilt"] = "applied: both networks agree"
    return {**rec, "mu": mu, "sigma": sigma, "conf": min(a["conf"], b["conf"])}


def clamp_D(D, max_mm=STEP_MAX_MM, max_deg=STEP_MAX_DEG):
    """the relative move scaled down (translation and rotation vector) to the step limits; (D, clamped?)"""
    from scipy.spatial.transform import Rotation as Rot
    t = D[:3, 3] * 1000
    rv = Rot.from_matrix(D[:3, :3]).as_rotvec(degrees=True)
    k = min(1.0, max_mm / max(np.linalg.norm(t), 1e-9), max_deg / max(np.linalg.norm(rv), 1e-9))
    if k >= 1.0:
        return D, False
    out = np.eye(4)
    out[:3, :3] = Rot.from_rotvec(rv * k, degrees=True).as_matrix()
    out[:3, 3] = t * k / 1000
    return out, True


class NetworkEstimator:
    ref = "success"   # the answer IS the move (no compose with a prior)
    name = "fusion"

    def __init__(self, nets, frames, min_conf=FUSION_MIN_CONF, notes=None):
        self.nets, self.frames, self.min_conf, self.notes = nets, frames, float(min_conf), notes or []

    def describe(self):
        return {n.who: ({"error": n.error} if n.error else {"weights": n.weights, "kind": getattr(n, "kind", None)}) for n in self.nets} | \
            {"frames": getattr(self.frames, "path", None), "seated_calibration": getattr(self.frames, "calib", None), "min_conf": self.min_conf, "gate": [GATE_MM, GATE_DEG],
             "nets_agree": [NETS_AGREE_MM, NETS_AGREE_DEG]}

    def reset(self):
        for n in self.nets:
            getattr(n, "reset", lambda: None)()

    def estimate(self, cam2_bgr, cam1_bgr=None, tcp_pose=None):
        if tcp_pose is None:
            return {"error": "the networks need tcp_pose"}
        if cam2_bgr is None:
            return {"error": "no cam2 frame"}
        try:
            c2, i2 = native(cam2_bgr, "cam2")
            c1, i1 = native(cam1_bgr, "cam1") if cam1_bgr is not None else (None, None)
        except ValueError as e:
            return {"error": str(e)}
        answers = [n.estimate(c2, c1, tcp_pose) for n in self.nets]
        comb = combine(answers)
        info = {"cam2": i2, "cam1": i1, "answers": answers, "combined": {k: v for k, v in comb.items() if k not in ("mu", "sigma")}}
        if comb.get("error"):
            return {"error": comb["error"], "info": info}
        D = self.frames.tool_D(tcp_pose, comb["mu"])
        from scipy.spatial.transform import Rotation as Rot
        rv = Rot.from_matrix(D[:3, :3]).as_rotvec(degrees=True)
        info.update(D=D.tolist(), mu=comb["mu"], sigma=comb["sigma"], tilt_deg=float(np.linalg.norm(rv[:2])))
        return {"dx_mm": float(D[0, 3] * 1000), "dy_mm": float(D[1, 3] * 1000), "dz_mm": float(D[2, 3] * 1000), "dyaw_deg": float(rv[2]),
                "conf": float(comb["conf"]), "info": info}


def gate(net, ours, min_conf=FUSION_MIN_CONF, mm=GATE_MM, deg=GATE_DEG):
    """apply the network only when it answers, is confident and agrees with our port-local residual (tool frame, x / y and yaw;
    z and tilt are not observable by ours and are not compared)"""
    out = {"min_conf": min_conf, "limit_mm": mm, "limit_deg": deg}
    if not net or net.get("error"):
        return {**out, "decision": "fallback", "reason": f"no network answer ({(net or {}).get('error', 'none')})"}
    if not ours or ours.get("dx_mm") is None:
        return {**out, "decision": "fallback", "reason": "no port-local estimate of ours to check the network against"}
    dxy = math.hypot(net["dx_mm"] - ours["dx_mm"], net["dy_mm"] - ours["dy_mm"])
    dyaw = abs(net["dyaw_deg"] - ours.get("dyaw_deg", 0.0))
    out.update(d_xy_mm=round(dxy, 3), d_yaw_deg=round(dyaw, 3), conf=round(float(net["conf"]), 3))
    if net["conf"] < min_conf:
        return {**out, "decision": "fallback", "reason": f"network confidence {net['conf']:.2f} < {min_conf}"}
    if dxy > mm or dyaw > deg:
        return {**out, "decision": "fallback", "reason": f"disagree: {dxy:.2f} mm, yaw {dyaw:.2f} deg (limit {mm} mm, {deg} deg)"}
    return {**out, "decision": "apply", "reason": f"agree within {dxy:.2f} mm, yaw {dyaw:.2f} deg; conf {net['conf']:.2f}"}


def plan_relative(fk, q_now, tcp_now, D, tcp_nominal, kind="correction"):
    """joints for the relative tool move D from the current pose through correct.solve_relative; the target X_now @ D is checked by
    guard.check_target against the taught look pose (nominal) and the current pose. Same dict as correct.joint_delta_for_tool_delta."""
    import correct
    from common import T_from_pose, delta_of_T, pose_from_T
    Dc, clamped = clamp_D(np.asarray(D, float))
    q, e_mm, e_deg, sig = correct.solve_relative(fk, q_now, Dc)
    dq = np.degrees(np.asarray(q, float) - np.asarray(q_now, float))
    d = delta_of_T(Dc)
    use = {k: d[k] for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}
    reasons = []
    if not (e_mm <= correct.PRED_TOL_MM and e_deg <= correct.PRED_TOL_DEG):
        reasons.append(f"FK prediction off the request by {e_mm:.3f} mm / {e_deg:.3f} deg")
    lim = correct.JOINT_SLACK_DEG + abs(use["dyaw_deg"]) + d["tilt_deg"] + correct.JOINT_DEG_PER_MM * float(np.linalg.norm(Dc[:3, 3]) * 1000)
    if float(np.abs(dq).max()) > lim:
        reasons.append(f"joint J{int(np.abs(dq).argmax()) + 1} moves {float(np.abs(dq).max()):.2f} deg > {lim:.2f} deg")
    target = pose_from_T(T_from_pose(tcp_now) @ Dc)
    g = correct._guard(target, list(tcp_nominal), list(tcp_now), kind)
    if not g.ok:
        reasons += ["guard: " + r for r in g.reasons]
    return {"q_target": [float(v) for v in q], "dq_deg": [float(v) for v in dq], "request": delta_of_T(np.asarray(D, float)), "used": use,
            "clamped": clamped, "pred_err_mm": e_mm, "pred_err_deg": e_deg, "sigma_min": sig, "target_tcp": target, "guard": g,
            "ok": not reasons, "reasons": reasons, "D": Dc.tolist(), "tilt_deg": d["tilt_deg"]}


def load(cfg=None, nets=None, frames=None):
    """the NetworkEstimator of the cfg (fusion_kosma_weights, fusion_michal_weights, fusion_michal_kind, fusion_min_conf, fusion_frames);
    nets: injected stubs (tests). Never raises for missing weights: such a net answers with its error and the gate falls back."""
    cfg = cfg or {}
    fr = frames or Frames(cfg.get("fusion_frames") or FRAMES, seated_tcp=cfg.get("fusion_seated_tcp"))
    if nets is None:
        nets = [KosmaNet(cfg.get("fusion_kosma_weights"), fr),
                MichalNet(cfg.get("fusion_michal_weights"), cfg.get("fusion_michal_kind"), frames=fr)]
    return NetworkEstimator(nets, fr, cfg.get("fusion_min_conf") or FUSION_MIN_CONF)


# ---------------------------------------------------------------- Cosmos Reason: confirm or veto the pre-insert view
COSMOS_WHAT = ("the gripper holds the SFP plug just above the opening of the target port (the upper SFP cage of the NIC, Port A), "
               "right before the insertion; nothing should touch yet")


def cosmos_pre_insert(cam1_path, cam2_path, judge=None, log_path=None):
    """{"veto": bool, "verdict": ...}. The neutral fact question of the am.20 judge (trajplan/cosmos_judge.py, port=True: is the plug axis
    lined up with the opening, is anything touching, is the cable bad); good False = veto (no insert). good None or the server unreachable
    = NO veto (Cosmos can make a run stricter, never looser), logged."""
    if judge is None:
        sys.path.insert(0, str(VISION))
        from trajplan import cosmos_judge
        judge = cosmos_judge.judge
    imgs = {}
    for name, p in (("cam1", cam1_path), ("cam2", cam2_path)):
        if p and pathlib.Path(p).is_file():
            imgs[name] = pathlib.Path(p).read_bytes()
    if not imgs:
        return {"veto": False, "verdict": None, "note": "no stills: Cosmos not asked"}
    try:
        v = judge(imgs, COSMOS_WHAT, port=True, log_path=log_path, tag="pre_insert")
    except Exception as e:  # noqa: BLE001
        return {"veto": False, "verdict": None, "note": f"Cosmos error {type(e).__name__}: {e}: no veto"}
    if v is None:
        return {"veto": False, "verdict": None, "note": "Cosmos unreachable: no veto"}
    return {"veto": v.get("good") is False, "verdict": {k: v.get(k) for k in ("good", "confidence", "reasons", "n_good", "n_bad", "facts")}}
