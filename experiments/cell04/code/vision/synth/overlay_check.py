#!/usr/bin/env python3
"""Draw the world model (keypoints and board outline of scene_config.yaml) over REAL stills, offline (usd-core + cv2, no Isaac Sim).

    ~/venvs/sim/bin/python overlay_check.py --run <run folder with stills.jsonl, cam1/, cam2/> --tag r1_0b_approach1 --plug holder --out DIR

For a still the recorded `tcp_pose` places both cameras (cam2 through the hand-eye); the scene of replicator_cell04.Scene is built on a pxr stage, the keypoints are
projected with the calibrated models and drawn on the real image (dot = keypoint, polygon = board / port mouth). The distance between a drawn point and the feature it
should mark is the error of the world model + calibration + hand-eye for that pose; the synthetic labels have at least this error against the real cell.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replicator_cell04 as rc  # noqa: E402
import synth_core as sc  # noqa: E402

COL = {"sfp_plug": (0, 0, 255), "sc_plug": (255, 0, 255), "port_a": (0, 255, 0), "port_b": (255, 128, 0), "board": (0, 255, 255), "plug_holder": (255, 255, 0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(sc.DEFAULT_CONFIG))
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True, help="tag of a line in stills.jsonl")
    ap.add_argument("--plug", choices=["holder", "gripper"], required=True, help="where the plug is in that still")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from pxr import Usd
    cfg = sc.load_config(a.config)
    rig = sc.Rig(cfg)
    cs = sc.find_cable_sim(cfg)
    if cs is None:
        raise SystemExit("cable-sim not found (CABLE_SIM_DIR)")
    scene = rc.Scene(cfg, rig, cs, argparse.Namespace(allow_pinhole_fallback=False), stage=Usd.Stage.Open(str(cs / cfg["paths"]["scene_usd"])))
    run = Path(a.run)
    st = {json.loads(line)["tag"]: json.loads(line) for line in (run / "stills.jsonl").read_text().splitlines() if line.strip()}
    r = st[a.tag]
    Tb = rig.T_board_base @ sc.T_from_pose7(r["tcp_pose"])
    spec = sc.make_spec(cfg, 0, 1)
    spec["plug_state"], spec["plug_slide_mm"] = a.plug, 0.0
    spec["board_shift"] = {k: 0.0 for k in spec["board_shift"]}
    geom = {"T_board_tcp": Tb, "T_board_cam2": Tb @ rig.T_tcp_cam2, "T_board_cam1": rig.T_board_cam1, "T_board_flange": Tb @ np.linalg.inv(rig.tcp_offset),
            "joints_look_pose_nominal": r["position"], "gripper_width_m": r["gripper"]["width"]}
    scene.apply(spec, geom)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cam in ("cam1", "cam2"):
        m = rig.cam[cam]
        W, H = m["size"]
        img = cv2.resize(cv2.imread(str(run / cam / f"{a.tag}.jpg")), (W, H))
        for o in cfg["objects"]:
            kps, _ = scene.object_points(o, spec)
            if not kps:
                continue
            names = list(kps)
            uv, front = sc.project_world(m["K"], m["D"], geom["T_board_" + cam], np.array([kps[n] for n in names]))
            for n, p, f in zip(names, uv, front):
                if f and -50 < p[0] < W + 50 and -50 < p[1] < H + 50:
                    cv2.circle(img, (int(p[0]), int(p[1])), 5, COL[o["category"]], -1)
                    cv2.putText(img, n[:8], (int(p[0]) + 6, int(p[1])), 0, 0.4, COL[o["category"]], 1)
            if o["category"] in ("port_a", "port_b", "board") and front.all():
                cv2.polylines(img, [uv.astype(np.int32)], True, COL[o["category"]], 1)
        cv2.imwrite(str(out / f"overlay_{a.tag}_{cam}.png"), img)
        print("wrote", out / f"overlay_{a.tag}_{cam}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
