"""Look-and-correct controller for the fused insertion network: one decision core for the sim test and the robot.

Decision core (socket axes, about the plug tip):
    ctl = Controller(); ctl.reset()
    act = ctl.update(mu, sigma)   # mu, sigma: network outputs (dx, dy mm, rx, ry, rz deg, height mm)
    act["status"] in {"move", "look_again", "aligned", "give_up"}; act["stage"] = network for the NEXT look;
    act["d_mm"], act["phi_deg"]: the correction to apply now (socket axes, about the tip), already gained and clamped;
    act["height_mm"]: wanted tip height above the mouth for the next look (stage change) or None.

Robot side:
    frames = Frames.load("fusion_frames.json")        # socket axes in the robot base frame, tip in the tool frame (from the CAD)
    D = tool_delta(tcp_pose, frames, plug, d_mm, phi_deg, height_mm)   # 4x4 relative tool transform: X_new = X @ D
    centre = cam1_centre(tcp_pose, frames, plug, cal)  # where to crop cam1 (1920x1200 grid)
PR #11 (adaptive/correct.py) moves with joints from solve_relative(fk, q_now, D) and checks guard.check_target(X @ D, ...):
D may contain roll and pitch, which its tool_delta_T (x, y, z, yaw only) cannot express.

    python fusion_controller.py export-frames --out fusion_frames.json   # from the CAD at the measured board pose
"""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation as Rot

TARGET = (0.25, 1.0)          # mm, deg: the alignment we want (true error)
STOP = (0.15, 1.0)            # mm, deg: PREDICTED error at which to stop (sim: SC 47 % vs 35 % at 0.25; SFP unchanged; 0.10 runs out of looks)
NEAR = (0.6, 2.0)             # within this the fine stage averages looks before moving or declaring alignment
SWITCH_IN = (2.5, 4.0)        # coarse -> fine
SWITCH_OUT = (3.5, 5.0)       # fine -> coarse
STEP_MAX = (3.0, 3.0)         # mm, deg per correction
GAIN = 0.85
AVERAGE = 1                   # looks averaged near the target (3 tested in sim: no gain, errors are per-scene bias)
MAX_LOOKS = 14
FINE_HEIGHT = 12.0            # mm above the mouth for fine looks
COARSE_HEIGHT = 35.0
SIGMA_MAX = (0.35, 1.5)       # mean predicted sigma (lateral mm, angle deg) above which "aligned" is not trusted


def _norms(v):
    return float(np.linalg.norm(v[:2])), float(np.linalg.norm(v[2:5]))


class Controller:
    def __init__(self, gain=GAIN, average=AVERAGE, max_looks=MAX_LOOKS, target=STOP):
        self.gain, self.average, self.max_looks, self.target = gain, average, max_looks, target
        self.reset()

    def reset(self, stage="coarse"):
        self.stage, self.looks, self.buffer = stage, 0, []

    def update(self, mu, sigma):
        mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
        self.looks += 1
        pd, pa = _norms(mu)
        info = dict(look_stage=self.stage, look=self.looks, pred_mm=pd, pred_deg=pa)
        if self.stage == "coarse":
            if pd <= SWITCH_IN[0] and pa <= SWITCH_IN[1]:
                self.stage, self.buffer = "fine", []
                return self._act("move", mu, info, height=FINE_HEIGHT)
            return self._act("move", mu, info)
        # fine
        if pd > SWITCH_OUT[0] or pa > SWITCH_OUT[1]:
            self.stage, self.buffer = "coarse", []
            return self._act("move", mu, info, height=COARSE_HEIGHT)
        if self.average > 1 and pd <= NEAR[0] and pa <= NEAR[1]:
            self.buffer.append((mu, sigma))
            if len(self.buffer) < self.average:
                return self._act("look_again", None, info)
            m = np.mean([b[0] for b in self.buffer], 0)
            s = np.mean([b[1] for b in self.buffer], 0) / math.sqrt(len(self.buffer))
            self.buffer = []
            md, ma = _norms(m)
            sd, sa = _norms(s)
            info.update(mean_mm=md, mean_deg=ma, mean_sigma_mm=sd, mean_sigma_deg=sa)
            if md <= self.target[0] and ma <= self.target[1] and sd <= SIGMA_MAX[0] and sa <= SIGMA_MAX[1]:
                return self._act("aligned", None, info)
            return self._act("move", m, info)
        self.buffer = []
        if self.average <= 1 and pd <= self.target[0] and pa <= self.target[1]:
            return self._act("aligned", None, info)
        return self._act("move", mu, info)

    def _act(self, status, mu, info, height=None):
        if status == "move" and self.looks >= self.max_looks:
            status = "give_up"
        d = np.zeros(2)
        phi = np.zeros(3)
        if status == "move":
            d = self.gain * mu[:2]
            d *= min(1.0, STEP_MAX[0] / max(np.linalg.norm(d), 1e-9))
            phi = self.gain * mu[2:5]
            phi *= min(1.0, STEP_MAX[1] / max(np.linalg.norm(phi), 1e-9))
        return dict(status=status, stage=self.stage, d_mm=d, phi_deg=phi, height_mm=height, **info)


# ------------------------------------------------------------------ robot geometry
class Frames:
    """socket axes in the robot base frame (R_S, columns x y z; z out of the socket) and the plug tip in the tool frame"""
    def __init__(self, data):
        self.data = data

    @classmethod
    def load(cls, path, seated=None):
        """seated: {plug: seated TCP pose file} recorded on the cell -> calibrate (see calibrate())"""
        f = cls(json.loads(open(path).read()))
        for plug, sp in (seated or {}).items():
            if sp:
                # a "mouth" record (plug tip just touching the socket mouth, aligned) is the sim's reference point itself
                f.report = f.calibrate(plug, json.loads(open(sp).read()),
                                       tcp_differs_mm=1e9 if "mouth" in str(sp) else 10.0)
        return f

    def calibrate(self, plug, seated_tcp, tcp_differs_mm=10.0):
        """with the plug seated the tip sits at the socket frame origin (CAD). Compare where the sim grasp puts the tip:
        a small difference (< tcp_differs_mm) is the board pose error -> move the socket onto the seated tip;
        a large one means the cell's TCP is defined differently from the sim's -> take the tip-in-tool from the seated pose."""
        X = T_from_pose(seated_tcp)
        d = self.data[plug]
        tip_sim = (X @ np.r_[d["tool_p_tip_m"], 1])[:3]
        diff = (tip_sim - np.array(d["base_p_socket_m"])) * 1000
        rep = {"plug": plug, "tip_vs_socket_mm": diff.round(2).tolist(), "distance_mm": round(float(np.linalg.norm(diff)), 2)}
        if "base_R_tool_seated" in d:
            dR = X[:3, :3].T @ np.array(d["base_R_tool_seated"])
            rep["grasp_rotation_vs_sim_deg"] = round(float(np.degrees(np.linalg.norm(Rot.from_matrix(dR).as_rotvec()))), 2)
        if np.linalg.norm(diff) < tcp_differs_mm:
            d["base_p_socket_m"] = tip_sim.tolist()
            rep["action"] = "board error: socket moved onto the seated tip"
        else:
            d["tool_p_tip_m"] = (np.linalg.inv(X) @ np.r_[d["base_p_socket_m"], 1])[:3].tolist()
            rep["action"] = "TCP differs from the sim: tip-in-tool taken from the seated pose " + str(np.round(np.array(d["tool_p_tip_m"]) * 1000, 1))
        return rep

    def socket_R(self, plug):
        return np.array(self.data[plug]["base_R_socket"])

    def socket_p(self, plug):
        return np.array(self.data[plug]["base_p_socket_m"])

    def tip_in_tool(self, plug):
        return np.array(self.data[plug]["tool_p_tip_m"])


def T_from_pose(p):
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(p[3:7]).as_matrix()   # [x, y, z, w], as PR #11's common.rot_from_quat
    T[:3, 3] = p[:3]
    return T


def tool_delta(tcp_pose, frames, plug, d_mm, phi_deg, height_mm=None):
    """relative tool transform D (X_new = X @ D) that turns the plug about its tip by phi (socket axes) and shifts the tip by d across
    the socket axis; with height_mm, also moves the tip along the socket axis to that height above the mouth (using the CAD socket
    position, so the height is as good as the board pose)"""
    X = T_from_pose(tcp_pose)
    R_S = frames.socket_R(plug)
    p = (X @ np.r_[frames.tip_in_tool(plug), 1])[:3]
    shift = R_S @ np.r_[np.asarray(d_mm, float) / 1000, 0]
    if height_mm is not None:
        h_now = float(R_S[:, 2] @ (p - frames.socket_p(plug))) * 1000
        shift = shift + R_S[:, 2] * (height_mm - h_now) / 1000
    A = np.eye(4)
    A[:3, :3] = R_S @ Rot.from_rotvec(np.radians(phi_deg)).as_matrix() @ R_S.T
    A[:3, 3] = p + shift - A[:3, :3] @ p          # rotate about the tip, then shift
    return np.linalg.inv(X) @ A @ X


def cam1_centre(tcp_pose, frames, plug, cal):
    """cam1 crop centre (1920x1200 grid, pixel-boundary coordinates) of the tip the robot expects from its TCP and the taught grasp"""
    import fusion_prep as fp
    X = T_from_pose(tcp_pose)
    tip = (X @ np.r_[frames.tip_in_tool(plug), 1])[:3]
    K = np.array(cal["intrinsics"]["K"], float)
    s = fp.REF["cam1"][0] / cal["intrinsics"]["width"]
    K[:2] *= s
    return fp.project_cam1(K, cal["intrinsics"]["D"], cal["base_from_camera"]["matrix"], tip)


# ------------------------------------------------------------------ export from the CAD
def export_frames(out, board_centre=(-4.5, -4.0, 2.7), cam1_calibration="../calibrations/cam1_20261213.json"):
    from pxr import Gf
    import fusion_render as fr
    import gripper_frames
    sc = fr.FusionScene(0, cam1_calibration=cam1_calibration, board_centre=board_centre)
    x, y, yaw = board_centre
    sc.board = fr.pose([x, y, 0], [0, 0, yaw])
    sc.station_op.Set(Gf.Matrix4d((sc.board @ sc.station_scale).T.tolist()))
    base = fr.frame(sc.m.stage.GetPrimAtPath("/World/Cell/UF850/Arm"))
    data = {"board_centre_vs_model": list(board_centre), "frame": "robot base (state()['tcp_pose']); tool = TCP",
            "note": "socket z points out of the socket; network d/phi are in these socket axes about the plug tip"}
    rep = {}
    for plug, target in (("SFP", "port"), ("SC", "port"), ("SFP", "holder"), ("SC", "holder")):
        sc.prepare(plug)
        sc.set_task(target, "insert")
        key = plug if target == "port" else plug + "_holder"
        rim = sc.s.rim                                  # the socket frame the labels use (turned, FLIP_ABOUT_AXIS_DEG)
        S = np.linalg.inv(base) @ rim
        sc.slip = sc.nominal_slip()
        lab = sc.place([0, 0, 0], [0, 0, 0], None, cable=False)   # seated, nominal (measured) grasp, the turned approach included
        # the CONTROLLER's TCP (cell state()["tcp_pose"]): the sim tool frame is the repaired grasp TCP (gripper_frames.py)
        tool = lab["hand_wanted"] @ sc.s.housing_tool @ gripper_frames.REPAIRED_TCP_FROM_CONTROLLER
        tip = fr.frame(sc.s.tip)                         # the plug is placed exactly (it does not depend on the arm)
        rep[key] = dict(ik_err_mm=round(lab["ik_err_mm"], 3))
        tool_tip = np.linalg.inv(tool) @ tip
        data[key] = {"base_R_socket": S[:3, :3].round(6).tolist(), "base_p_socket_m": S[:3, 3].round(5).tolist(),
                      "tool_p_tip_m": tool_tip[:3, 3].round(5).tolist(),
                      "base_R_tool_seated": (np.linalg.inv(base) @ tool)[:3, :3].round(6).tolist(),
                      "socket_z_in_base": S[:3, 2].round(4).tolist()}
    open(out, "w").write(json.dumps(data, indent=1))
    print("export IK at the seated pose:", rep)
    return data


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["export-frames"])
    p.add_argument("--out", default="fusion_frames.json")
    p.add_argument("--board-centre", default="-4.5,-4,2.7")
    a = p.parse_args()
    d = export_frames(a.out, tuple(float(v) for v in a.board_centre.split(",")))
    print(json.dumps({k: v["base_p_socket_m"] for k, v in d.items() if isinstance(v, dict)}, indent=1))
