"""Network skills for an orchestrator (Cosmos, a script, a person): the fused cam1+cam2 networks align a plug (or the open
gripper) to a socket or start holder and insert / pick. Every function returns a plain JSON-serialisable dict.

    from fusion_skills import Skills
    sk = Skills(weights="cable-sim/fusion_runs/<run>/results")     # or env FUSION_WEIGHTS
    sk.ready("SFP", "port")                 # one look, no motion: is the plug within the network's reach?
    sk.align_and_insert("SFP", "port")      # align, slide in, release, back out
    sk.align_and_pick("SFP", "holder")      # align the open gripper, slide to the grasp, close, check, pull out
    sk.abort()                              # stop the arm

Preconditions (the skill checks and returns out_of_range instead of moving): insert: the plug in the gripper, its tip roughly
25-50 mm in front of the target and within about +-20 mm / +-20 deg of its axis. pick: the open gripper the same way in front
of the plug. Targets: "port" (SFP: Port A, SC: the SC port) or "holder" (the plug's start holder).
confirm=True (default) asks for Enter before every motion; confirm=False moves on its own: someone must be at the e-stop.
Cell access: env CELL_HOST, CELL_TOKEN (~/.config/forgis/cell.env), never in the repo. Seated records (fusion_dryrun.py
--record-seated) in env FUSION_SEATED_DIR as seated_<PLUG>_<target>.json make the final slide end at the real seated depth.
"""
import json
import os
import pathlib
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import fusion_controller as fc

HERE = pathlib.Path(__file__).resolve().parent
KEYS = ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")
REACH = (20.0, 20.0)          # mm, deg: what the coarse network was trained on
SIGMA_REACH = 4.0             # mm: mean lateral sigma above which the network does not see the plug well enough
GRIP_WIDTH_MM = {"SFP": (11.0, 18.0), "SC": (7.0, 13.0)}   # clamped plug (sim: SFP 14.7, SC 10.1 mm)
PULL_MM = {"port": 60.0, "holder": 65.0}
BACK_OUT_MM = 40.0


def _pose(T):
    return [*map(float, T[:3, 3]), *map(float, Rot.from_matrix(T[:3, :3]).as_quat())]


class Skills:
    def __init__(self, weights=None, frames=None, cam1_calibration=None, seated_dir=None, cell=None, gain=0.7,
                 step_max=(2.0, 2.0), speed=0.01, slide_speed=0.004, max_looks=fc.MAX_LOOKS, use_cam1=True, log_dir=None):
        self.weights = pathlib.Path(weights or os.environ["FUSION_WEIGHTS"])
        self.frames_path = frames or str(HERE / "fusion_frames.json")
        self.cal = json.loads(open(cam1_calibration or HERE.parent / "calibrations/cam1_20261213.json").read())
        self.seated_dir = pathlib.Path(seated_dir or os.environ.get("FUSION_SEATED_DIR", HERE / "seated"))
        self._cell, self.gain, self.step_max = cell, gain, tuple(step_max)
        self.speed, self.slide_speed, self.max_looks, self.use_cam1 = speed, slide_speed, max_looks, use_cam1
        self.log_dir = pathlib.Path(log_dir) if log_dir else None
        self._est, self._frames = {}, {}

    # ---- plumbing
    @property
    def cell(self):
        if self._cell is None:
            from fusion_dryrun import connect
            self._cell = connect()
        return self._cell

    def _estimators(self, plug):
        if plug not in self._est:
            from fusion_model import Estimator
            self._est[plug] = {s: Estimator(self.weights / f"{plug}_{s}.pt") for s in ("coarse", "fine")}
        return self._est[plug]

    def _key(self, plug, target):
        if plug not in ("SFP", "SC") or target not in ("port", "holder"):
            raise ValueError(f"plug SFP|SC, target port|holder (got {plug!r}, {target!r})")
        return plug if target == "port" else plug + "_holder"

    def _seated(self, plug, target):
        f = self.seated_dir / f"seated_{plug}_{target}.json"
        return f if f.is_file() else None

    def _framesfor(self, plug, target):
        key = self._key(plug, target)
        if key not in self._frames:
            s = self._seated(plug, target)
            self._frames[key] = fc.Frames.load(self.frames_path, {key: str(s) if s else None})
        return key, self._frames[key]

    def _ready_arm(self):
        st = self.cell.state()
        if st.get("mode") != "ready":
            raise RuntimeError(f"arm mode {st.get('mode')!r}, not 'ready'")
        return st

    def _move(self, T, speed, what, confirm):
        X = fc.T_from_pose(self.cell.state()["tcp_pose"])
        D = np.linalg.inv(X) @ T
        desc = (f"{what}: tool move {np.round(D[:3, 3] * 1000, 2).tolist()} mm, "
                f"{np.round(np.degrees(Rot.from_matrix(D[:3, :3]).as_rotvec()), 2).tolist()} deg at {speed * 1000:.0f} mm/s")
        print("  ", desc, flush=True)
        if confirm:
            r = input("   move?  [Enter = do it, s = skip, q = quit] ").strip().lower()
            if r == "q":
                raise KeyboardInterrupt
            if r == "s":
                return False
        self._ready_arm()
        self.cell.move_l(_pose(T), speed=speed)
        return True

    def _look(self, plug, target, stage):
        key, frames = self._framesfor(plug, target)
        st = self._ready_arm()
        tcp = list(st["tcp_pose"])
        c2 = self.cell.image_array("cam2")
        c1 = self.cell.image_array("cam1") if self.use_cam1 else None
        centre = fc.cam1_centre(tcp, frames, key, self.cal) if c1 is not None else None
        r = self._estimators(plug)[stage].estimate(c2, c1, centre)
        mu = [float(r[k]) for k in KEYS]
        sg = [float(r["sigma"][k]) for k in KEYS]
        if self.log_dir:
            import cv2
            self.log_dir.mkdir(parents=True, exist_ok=True)
            stem = self.log_dir / f"{time.strftime('%H%M%S')}_{plug}_{target}_{stage}"
            cv2.imwrite(f"{stem}_cam2.jpg", c2)
            if c1 is not None:
                cv2.imwrite(f"{stem}_cam1.jpg", c1)
            pathlib.Path(f"{stem}.json").write_text(json.dumps(dict(tcp=tcp, pred=mu, sigma=sg)))
        return tcp, mu, sg

    # ---- skills
    def ready(self, plug, target, mode="insert"):
        """one coarse look, no motion. in_range: the network can take over from here."""
        try:
            tcp, mu, sg = self._look(plug, target, "coarse")
        except Exception as e:   # noqa: BLE001 - reported to the orchestrator
            return dict(skill="ready", ok=False, error=str(e))
        d, a = float(np.hypot(mu[0], mu[1])), float(np.linalg.norm(mu[2:5]))
        ok = d <= REACH[0] and a <= REACH[1] and (sg[0] + sg[1]) / 2 <= SIGMA_REACH
        return dict(skill="ready", ok=True, in_range=bool(ok), plug=plug, target=target, mode=mode,
                    predicted_offset_mm=round(d, 2), predicted_angle_deg=round(a, 2), height_mm=round(mu[5], 1),
                    sigma_mm=round((sg[0] + sg[1]) / 2, 2))

    def align(self, plug, target, confirm=True, stage="coarse"):
        """look-and-correct until aligned (coarse, then fine at 12 mm). Leaves the arm at the fine height, aligned."""
        key, frames = self._framesfor(plug, target)
        saved = fc.STEP_MAX
        fc.STEP_MAX = self.step_max
        ctl = fc.Controller(gain=self.gain, max_looks=self.max_looks)
        ctl.reset(stage)
        last = None
        try:
            while ctl.looks < self.max_looks:
                stage = ctl.stage
                tcp, mu, sg = self._look(plug, target, stage)
                act = ctl.update(mu, sg)
                last = dict(stage=stage, pred_mm=round(act["pred_mm"], 3), pred_deg=round(act["pred_deg"], 3))
                print(f"look {ctl.looks} [{stage}]: d ({mu[0]:+.2f}, {mu[1]:+.2f}) mm phi ({mu[2]:+.2f}, {mu[3]:+.2f}, "
                      f"{mu[4]:+.2f}) deg height {mu[5]:.1f} -> {act['status']}", flush=True)
                if ctl.looks == 1 and (np.hypot(mu[0], mu[1]) > REACH[0] * 1.25 or np.linalg.norm(mu[2:5]) > REACH[1] * 1.25):
                    return dict(skill="align", status="out_of_range", looks=ctl.looks, **last)
                if act["status"] in ("aligned", "give_up"):
                    return dict(skill="align", status=act["status"], looks=ctl.looks, **last)
                if act["status"] == "look_again":
                    continue
                D = fc.tool_delta(tcp, frames, key, act["d_mm"], act["phi_deg"], act["height_mm"])
                if not self._move(fc.T_from_pose(tcp) @ D, self.speed, f"correction ({act['stage']} next)", confirm):
                    ctl.reset(ctl.stage)
            return dict(skill="align", status="give_up", looks=ctl.looks, **(last or {}))
        finally:
            fc.STEP_MAX = saved

    def _slide(self, plug, target, height_mm, what, confirm):
        key, frames = self._framesfor(plug, target)
        tcp = list(self.cell.state()["tcp_pose"])
        D = fc.tool_delta(tcp, frames, key, [0, 0], [0, 0, 0], height_mm)
        return self._move(fc.T_from_pose(tcp) @ D, self.slide_speed, what, confirm)

    def align_and_insert(self, plug, target="port", confirm=True):
        """plug in the gripper -> aligned -> slide to the seated depth -> open -> back out along the axis"""
        try:
            r = self.align(plug, target, confirm)
            if r["status"] != "aligned":
                return dict(r, skill="align_and_insert")
            if not self._slide(plug, target, 0.0, "slide in to the seated depth", confirm):
                return dict(r, skill="align_and_insert", status="skipped_slide")
            self.cell.gripper_open()
            self._slide(plug, target, BACK_OUT_MM, f"back out {BACK_OUT_MM:.0f} mm", confirm)
            g = self.cell.gripper_state()
            return dict(r, skill="align_and_insert", status="inserted", seated_record=bool(self._seated(plug, target)),
                        gripper_holding=bool(g.get("grip_detected")))
        except KeyboardInterrupt:
            return self.abort("interrupted")
        except Exception as e:   # noqa: BLE001
            self._safe_stop()
            return dict(skill="align_and_insert", status="error", error=str(e))

    def align_and_pick(self, plug, target="holder", confirm=True):
        """open gripper -> aligned to the plug -> slide to the grasp -> close -> width check -> pull out along the axis"""
        try:
            self.cell.gripper_open()
            r = self.align(plug, target, confirm)
            if r["status"] != "aligned":
                return dict(r, skill="align_and_pick")
            if not self._slide(plug, target, 0.0, "slide down to the grasp", confirm):
                return dict(r, skill="align_and_pick", status="skipped_slide")
            self.cell.gripper_close()
            g = self.cell.gripper_state()
            w = float(g.get("width", float("nan"))) * 1000
            lo, hi = GRIP_WIDTH_MM[plug]
            if not (lo <= w <= hi):
                return dict(r, skill="align_and_pick", status="grip_failed", gripper_width_mm=round(w, 1),
                            expected_mm=[lo, hi])
            pull = PULL_MM[target]
            self._slide(plug, target, pull, f"pull out {pull:.0f} mm", confirm)
            return dict(r, skill="align_and_pick", status="picked", gripper_width_mm=round(w, 1))
        except KeyboardInterrupt:
            return self.abort("interrupted")
        except Exception as e:   # noqa: BLE001
            self._safe_stop()
            return dict(skill="align_and_pick", status="error", error=str(e))

    def _safe_stop(self):
        try:
            self.cell.stop()
        except Exception:   # noqa: BLE001
            pass

    def abort(self, why="abort"):
        self._safe_stop()
        return dict(skill="abort", status="stopped", why=why)


# JSON descriptions for an LLM orchestrator (OpenAI "tools" format; also usable as plain text in a prompt)
TOOLS = [
    dict(type="function", function=dict(name="ready", description="One look with the networks, no motion: is the plug (insert) or "
         "the open gripper (pick) within the network's reach of the target? Call before align_and_*.",
         parameters=dict(type="object", properties=dict(plug=dict(type="string", enum=["SFP", "SC"]),
                         target=dict(type="string", enum=["port", "holder"]), mode=dict(type="string", enum=["insert", "pick"])),
                         required=["plug", "target"]))),
    dict(type="function", function=dict(name="align_and_insert", description="Plug held in the gripper, roughly in front of the "
         "target: the network aligns it to 0.2-0.3 mm, slides it in, releases it and backs out.",
         parameters=dict(type="object", properties=dict(plug=dict(type="string", enum=["SFP", "SC"]),
                         target=dict(type="string", enum=["port", "holder"])), required=["plug", "target"]))),
    dict(type="function", function=dict(name="align_and_pick", description="Open gripper roughly in front of a plug sitting in a "
         "port or holder: the network aligns the gripper, slides down, grasps, checks the grip width and pulls the plug out.",
         parameters=dict(type="object", properties=dict(plug=dict(type="string", enum=["SFP", "SC"]),
                         target=dict(type="string", enum=["port", "holder"])), required=["plug", "target"]))),
    dict(type="function", function=dict(name="abort", description="Stop the arm now.",
         parameters=dict(type="object", properties={}))),
]
