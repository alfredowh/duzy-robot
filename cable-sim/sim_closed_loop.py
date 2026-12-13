"""Closed-loop test of the look-and-correct controller in the sim (no robot).

    python sim_closed_loop.py --weights fusion_runs/<run>/results --plug SFP --trials 50 --gains 0.6 0.85 1.0

Each trial: a random scene (board, grasp, lighting, cable, stream resolution), the plug starts at a random offset in
the coarse range at coarse height. Every look renders cam1 + cam2 exactly like the training data, the network for the
current stage predicts (d, phi), and the controller moves the plug about its tip by gain x prediction (clamped per
step). Stage logic (hysteresis): coarse -> fine below SWITCH_IN (the plug then descends to fine height),
fine -> coarse above SWITCH_OUT. The loop declares "aligned" when the fine prediction is inside the target; the true
error at that moment decides success. Reports success rate, looks used and the true final error.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

import fusion_render as fr
import fusion_prep as fp
import fusion_controller as fc
from fusion_model import FusionNet, to_tensor

TARGET = fc.TARGET         # success is judged on the TRUE error against this


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = FusionNet(pretrained=False).to(device).eval()
    net.load_state_dict(ck["model"])
    return net, ck["config"]


@torch.no_grad()
def predict(net, cfg, img1, img2, device):
    a = fp.prep(np.ascontiguousarray(img1[:, :, ::-1]))
    b = fp.prep(np.ascontiguousarray(img2[:, :, ::-1]))
    x1, x2 = to_tensor([a]).to(device), to_tensor([b]).to(device)
    mu, ls = net(x1, x2, torch.ones(1, 2, device=device))
    scale, offset = np.array(cfg["scale"]), np.array(cfg["offset"])
    return mu[0].cpu().numpy() * scale + offset, np.exp(ls[0].cpu().numpy()) * scale


def look(scene, rng, stage, xyz, R):
    """render the network inputs for the plug tip at xyz (mm) with orientation R in socket axes"""
    cfg = fr.STAGES[stage]
    lab = scene.place(list(xyz), Rot.from_matrix(R).as_euler("xyz", degrees=True), rng)
    scene.light(rng)
    c2, v2 = scene.cam2_crop(cfg["cam2_box"], centre=np.add(fp.CAM2_CENTRE, rng.normal(0, 4, 2)))
    P = scene.mast_K @ np.linalg.inv(scene.cam1_world)[:3]
    u = P @ np.r_[lab["nominal_tip"], 1]
    c1, v1 = scene.cam1_crop(u[:2] / u[2] + 0.5 + rng.normal(0, fr.CAM1_CENTRE_NOISE_PX, 2), cfg["cam1_box"])
    img1 = fr.stream(fr.photometric(c1, rng), rng.uniform(*fr.STREAM_SCALE["cam1"]), rng)
    img2 = fr.stream(fr.photometric(c2, rng), rng.uniform(*fr.STREAM_SCALE["cam2"]), rng)
    return img1, img2, lab


def errors(xyz, R):
    """true lateral (mm) and angle (deg) error of the tip vs the socket axis"""
    return float(np.hypot(xyz[0], xyz[1])), float(np.degrees(np.linalg.norm(Rot.from_matrix(R).as_rotvec())))


def trial(scene, nets, rng, gain, max_looks, device, average=1, stop=None, task=None):
    """one approach with the shared controller (fusion_controller.Controller); task = (target, mode) or None (random)"""
    scene.randomize(rng)
    if task is not None:
        scene.set_task(*task)
    xyz = np.r_[rng.uniform(-1, 1, 2) * fr.STAGES["coarse"]["xy"], fc.COARSE_HEIGHT]
    R = Rot.from_euler("xyz", rng.uniform(-1, 1, 3) * 15.0, degrees=True).as_matrix()   # approach tilt < 15 deg
    ctl = fc.Controller(gain=gain, average=average, max_looks=max_looks, target=stop or fc.TARGET)
    history = []
    while True:
        img1, img2, lab = look(scene, rng, ctl.stage, xyz, R)
        if lab["ik_err_mm"] > 0.05:
            return dict(result="unreachable", looks=ctl.looks, history=history, task=[scene.target, scene.mode])
        mu, sigma = predict(*nets[ctl.stage], img1, img2, device)
        act = ctl.update(mu, sigma)
        history.append(dict(stage=act["stage"], status=act["status"], true=errors(xyz, R)))
        if act["status"] == "aligned":
            e = errors(xyz, R)
            ok = e[0] <= TARGET[0] and e[1] <= TARGET[1]
            return dict(result="aligned" if ok else "false_aligned", looks=ctl.looks, final=e, history=history,
                        task=[scene.target, scene.mode])
        if act["status"] == "give_up":
            return dict(result="out_of_looks", looks=ctl.looks, final=errors(xyz, R), history=history,
                        task=[scene.target, scene.mode])
        if act["status"] == "move":
            xyz = xyz + np.r_[act["d_mm"], 0]
            R = Rot.from_rotvec(np.radians(act["phi_deg"])).as_matrix() @ R
            if act["height_mm"] is not None:
                xyz[2] = act["height_mm"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--plug", choices=("SFP", "SC"), default="SFP")
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--gains", type=float, nargs="+", default=[0.85])
    p.add_argument("--max-looks", type=int, default=fc.MAX_LOOKS)
    p.add_argument("--stop-mm", type=float, nargs="+", default=[fc.STOP[0]], help="predicted lateral error at which to stop")
    p.add_argument("--average", type=int, nargs="+", default=[1], help="looks averaged near the target (1 = none)")
    p.add_argument("--cam1-calibration", default="../calibrations/cam1_20261213.json")
    p.add_argument("--board-centre", default="-4.5,-4,2.7")
    p.add_argument("--task", choices=("port-insert", "holder-insert", "holder-pick", "port-pick", "mixed"), default="port-insert",
                   help="mixed: the training mix (fusion_render.TASKS)")
    p.add_argument("--part-jitter", default="0,0,0", help="run B socket offsets mm,yaw,tilt (e.g. 10,5,2)")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_num_threads(max(1, (torch.get_num_threads())))
    fr.PART_JITTER = tuple(float(v) for v in a.part_jitter.split(","))
    task = None if a.task == "mixed" else tuple(a.task.split("-"))
    nets = {s: load(a.weights / f"{a.plug}_{s}.pt", a.device) for s in ("coarse", "fine")}
    scene = fr.FusionScene(a.seed, cam1_calibration=a.cam1_calibration,
                           board_centre=tuple(float(v) for v in a.board_centre.split(",")))
    scene.prepare(a.plug)
    summary = {}
    for gain, avg, stop_mm in [(g, v, m) for g in a.gains for v in a.average for m in a.stop_mm]:
        rng = np.random.default_rng([a.seed, int(gain * 100)])   # same scenes for every variant of one gain
        res, t0 = [], time.time()
        for i in range(a.trials):
            res.append(trial(scene, nets, rng, gain, a.max_looks, a.device, avg, (stop_mm, fc.STOP[1]), task))
        counts = {k: sum(r["result"] == k for r in res) for k in ("aligned", "false_aligned", "out_of_looks", "unreachable")}
        fin = np.array([r["final"] for r in res if "final" in r])
        looks = np.array([r["looks"] for r in res if r["result"] == "aligned"])
        s = dict(task=a.task, part_jitter=a.part_jitter, gain=gain, average=avg, stop_mm=stop_mm, trials=a.trials, **counts,
                 success=counts["aligned"] / a.trials,
                 # stopped as aligned AND truly within a looser band (ASSUMED insertable: chamfer capture not measured)
                 stopped_within_0p4mm_1p5deg=sum(r["result"] in ("aligned", "false_aligned") and r["final"][0] <= 0.4
                                                 and r["final"][1] <= 1.5 for r in res) / a.trials,
                 stopped_within_0p5mm_2deg=sum(r["result"] in ("aligned", "false_aligned") and r["final"][0] <= 0.5
                                               and r["final"][1] <= 2.0 for r in res) / a.trials,
                 looks_median=float(np.median(looks)) if len(looks) else None,
                 final_lateral_mm_p50=float(np.median(fin[:, 0])) if len(fin) else None,
                 final_lateral_mm_p95=float(np.percentile(fin[:, 0], 95)) if len(fin) else None,
                 final_angle_deg_p50=float(np.median(fin[:, 1])) if len(fin) else None,
                 final_angle_deg_p95=float(np.percentile(fin[:, 1], 95)) if len(fin) else None,
                 seconds=round(time.time() - t0, 1))
        summary[f"gain{gain}_avg{avg}_stop{stop_mm}"] = s
        print(json.dumps(s), flush=True)
    out = a.weights / f"closed_loop_{a.plug}_{a.task}_jit{a.part_jitter.replace(',', '-')}.json"
    out.write_text(json.dumps(summary, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
