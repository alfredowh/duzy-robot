"""Feature-local registration helpers (coordinator 2026-12-13): a box around a world-model frame (code/sim/world, cell04_world.yaml) projected
into cam2 at a pose through the hand-eye and K / rational distortion, and the analytic Jacobian of that feature at its own depth.
Why: the whole-scene goal image is dominated by what did not move with the feature (board, table, post): in the station-now sim it read
(+6.4, -2.4) mm / -5.3 deg at approach1 against a truth of 0 with an old-scene goal (run adaptive-sim-1010 H2); at the port it saw 26-45 % of a
real port shift (B-real). The port box of insert_stage.py is the same construction (PORT_BOX_M around port_a).

HOLDER_BOX_M: the SFP holder and the standing plug, in the holder_sfp frame (axes = board axes): x -15..+20 mm, y -45..+15 mm, z 0..65 mm
(holder disc at board z 12 mm, the parked SFP grip point sfp_grip_parked +7 / -30 / +54 mm from it)."""
from __future__ import annotations

import numpy as np

HOLDER_FRAME = "holder_sfp"
HOLDER_BOX_M = ((-0.015, 0.020), (-0.045, 0.015), (0.0, 0.065))
ROI_PAD_PX = 15
ROI_MIN_PX = 400


def _cam(w):
    cam = w.cameras["cam2"]
    return w.K("cam2"), np.array(cam["intrinsics"].get("dist") or [], float), cam["size"]


def project(w, joints, pts, size):
    """base-frame points -> pixels of `size` (w, h) in cam2 at the joints"""
    import cv2
    from world import fk_flange
    K, D, csize = _cam(w)
    Tbc = fk_flange(np.asarray(joints, float)) @ w.T("flange_mount", "cam2")
    pc = (np.linalg.inv(Tbc) @ np.c_[pts, np.ones(len(pts))].T)[:3].T
    if (pc[:, 2] <= 0.01).any():
        raise ValueError("feature behind cam2")
    uv, _ = cv2.projectPoints(pc.astype(np.float64), np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2) * [size[0] / float(csize[0]), size[1] / float(csize[1])]


def box_points(w, frame, box, z=None):
    T = w.T("base", frame)
    zs = box[2] if z is None else (z,)
    return np.array([(T @ np.array([x, y, zz, 1.0]))[:3] for x in box[0] for y in box[1] for zz in zs])


def project_roi(joints, size, frame=HOLDER_FRAME, box=HOLDER_BOX_M, world=None, pad=ROI_PAD_PX):
    """(x0, y0, x1, y1): the box corners projected, padded, clipped to the frame; ValueError when too small or outside"""
    from world import World
    w = world or World.load()
    uv = project(w, joints, box_points(w, frame, box), size)
    x0, y0 = np.floor(uv.min(0)) - pad
    x1, y1 = np.ceil(uv.max(0)) + pad
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(size[0], x1)), int(min(size[1], y1))
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < ROI_MIN_PX:
        raise ValueError(f"projected {frame} ROI too small or outside the frame: {(x0, y0, x1, y1)}")
    return x0, y0, x1, y1


def analytic_jacobian(joints, tcp_taught, size, frame=HOLDER_FRAME, box=HOLDER_BOX_M, depth_z=None, world=None, fk=None, step_mm=1.0):
    """J (px per mm of tool x / y) of the feature points (a 3 x 3 grid of the box at depth_z of the frame, default the box's mid height) under
    +-step_mm tool moves (correct.py) -> {"J", "Jinv", "cond", "source"}"""
    import correct
    from world import World
    w = world or World.load()
    fk = fk or correct.default_fk()
    z = 0.5 * (box[2][0] + box[2][1]) if depth_z is None else depth_z
    pts = box_points(w, frame, (np.linspace(*box[0], 3), np.linspace(*box[1], 3), (z,)), z=z)
    cols = []
    for dx, dy in ((step_mm, 0.0), (0.0, step_mm)):
        up = correct.joint_delta_for_tool_delta(joints, dx, dy, 0.0, 0.0, tcp_taught=tcp_taught, kind="offset", fk=fk)
        um = correct.joint_delta_for_tool_delta(joints, -dx, -dy, 0.0, 0.0, tcp_taught=tcp_taught, kind="offset", fk=fk)
        cols.append((project(w, up["q_target"], pts, size) - project(w, um["q_target"], pts, size)).mean(0) / (2 * step_mm))
    J = np.array(cols).T
    return {"J": J.tolist(), "Jinv": np.linalg.inv(J).tolist(), "cond": float(np.linalg.cond(J)),
            "source": f"analytic ({frame} box at z {z * 1000:.0f} mm, hand-eye, K / D)"}
