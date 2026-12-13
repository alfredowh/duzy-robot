"""One dataset format for every pose method of the pull-out benchmark, and the loaders that make it.

Folder:
    meta.json        {"kind": "pullout-bench", "version": 1, "name", "pose", "intrinsics": {"cam1": ref, "cam2": ref}, "goals": {"cam1": rel, "cam2": rel},
                      "gt_convention", "notes": [...]}
    cam1/<id>.jpg, cam2/<id>.jpg
    goal/<pose>_cam1.jpg, goal/<pose>_cam2.jpg       the taught-pose frames (goal image of the goal-image methods)
    labels.jsonl     one line per sample:
        id, source ("synth" | "real"), pose (look pose name), gt {dx_mm, dy_mm, dz_mm, dyaw_deg}, state ("holder" | "gripper" | "unknown"),
        cam1, cam2 (relative paths or null), keypoints {cam: {name: [x, y]}} (optional), boxes {cam: [{"category", "xyxy"}]} (optional),
        intrinsics (ref "configs/calibration/cell04_cameras.yaml#cam2" style, per camera in meta.json), offset_cmd (commanded offset, when known),
        tags [..] ("goal_frame": this frame IS the goal image, its error is 0 by construction), extra {..}

`gt` is the CORRECTION that brings the gripper from where it stands back to the taught pose: tool frame, the sign convention of
code/vision/c1/geometry.py (`correction`, the C1 label; "displace(cur, gt) == taught pose"). It is minus the commanded offset (rotated into
the displaced tool frame). Methods answer in the same convention (see method.py).

Loaders (CLI: python dataset.py <loader> ...):
    from_c1(src, dst)            real or exported-synthetic C1 folder (collect_c1.py / to_coco.py c1 output: images/NNNN_cam2.jpg, labels.jsonl)
    from_synth_run(src, dst)     raw Isaac Sim generator output (replicator_cell04.py: meta.json + frames/NNNNNN.json; meta.label = the correction)
    build_taught_pose_real(dst)  frames we already have at the taught pose, offset assumed 0
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[3]  # TASK-realization
GT_KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")
CALIB_YAML = "configs/calibration/cell04_cameras.yaml"
STAGE_STATE = {"grasp": "holder", "pre_insert": "gripper"}  # what the real data shows at the two look poses
RUNS_REL = "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"


def task_roots():
    """the worktree's TASK-realization first, then the main checkout's (frames, calibration and local-only data live there)"""
    yield TASK
    try:
        common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True,
                                text=True, check=True).stdout.strip()
        p = pathlib.Path(common).parent / "TASK-realization"
        if p.is_dir():
            yield p
    except (OSError, subprocess.CalledProcessError):
        return


def find_task_file(rel):
    for r in task_roots():
        if (r / rel).exists():
            return r / rel
    return None


def _cv2():
    import cv2
    return cv2


def read_image(path):
    img = _cv2().imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return img


# ----------------------------------------------------------------------------------------------------------------- intrinsics
def load_intrinsics(ref):
    """ref "configs/calibration/cell04_cameras.yaml#cam2" -> {"K": 3x3 list, "D": list, "size": [w, h]} (None when the file is missing)"""
    if not ref:
        return None
    path, _, cam = ref.partition("#")
    f = find_task_file(path)
    if f is None:
        return None
    import yaml
    c = yaml.safe_load(f.read_text())[cam]
    return {"K": c["K"], "D": c.get("D", []), "size": c.get("size"), "ref": ref}


# ----------------------------------------------------------------------------------------------------------------- data model
@dataclass
class Sample:
    id: str
    source: str
    pose: str
    gt: dict
    state: str = "unknown"
    cam1_path: Optional[pathlib.Path] = None
    cam2_path: Optional[pathlib.Path] = None
    keypoints: dict = field(default_factory=dict)
    boxes: dict = field(default_factory=dict)
    intrinsics: Optional[str] = None
    offset_cmd: Optional[dict] = None
    tags: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    dataset: object = None

    def view(self, needs):
        """what a method with these `needs` may see; never the ground truth"""
        v = SimpleNamespace(id=self.id, pose=self.pose, source=self.source, state_hint=None, cam1=None, cam2=None, goal_cam1=None,
                            goal_cam2=None, intrinsics=None)
        cams = [c for c in ("cam1", "cam2") if c in needs]
        for c in cams:
            p = getattr(self, c + "_path")
            setattr(v, c, read_image(p) if p else None)
        if "goal" in needs and self.dataset is not None:
            for c in cams:
                setattr(v, "goal_" + c, self.dataset.goal(c, self.pose))
        if "intrinsics" in needs and self.dataset is not None:
            v.intrinsics = {c: self.dataset.intrinsics(c) for c in ("cam1", "cam2")}
        return v

    def row(self, root):
        rel = lambda p: str(pathlib.Path(p).relative_to(root)) if p else None  # noqa: E731
        r = {"id": self.id, "source": self.source, "pose": self.pose, "gt": {k: float(self.gt.get(k, 0.0)) for k in GT_KEYS}, "state": self.state,
             "cam1": rel(self.cam1_path), "cam2": rel(self.cam2_path), "tags": self.tags}
        for k in ("keypoints", "boxes", "offset_cmd", "extra"):
            if getattr(self, k):
                r[k] = getattr(self, k)
        if self.intrinsics:
            r["intrinsics"] = self.intrinsics
        return r


class Dataset:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.samples = []
        for ln in (self.root / "labels.jsonl").read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            self.samples.append(Sample(
                id=r["id"], source=r["source"], pose=r["pose"], gt=r["gt"], state=r.get("state", "unknown"),
                cam1_path=self.root / r["cam1"] if r.get("cam1") else None, cam2_path=self.root / r["cam2"] if r.get("cam2") else None,
                keypoints=r.get("keypoints", {}), boxes=r.get("boxes", {}), intrinsics=r.get("intrinsics"), offset_cmd=r.get("offset_cmd"),
                tags=r.get("tags", []), extra=r.get("extra", {}), dataset=self))
        self._goals, self._intr = {}, {}

    @property
    def name(self):
        return self.meta.get("name", self.root.name)

    def goal(self, cam, pose=None):
        rel = (self.meta.get("goals") or {}).get(pose or self.meta.get("pose"), {}).get(cam) or (self.meta.get("goals") or {}).get(cam)
        if not rel:
            return None
        if rel not in self._goals:
            self._goals[rel] = read_image(self.root / rel)
        return self._goals[rel]

    def intrinsics(self, cam):
        if cam not in self._intr:
            self._intr[cam] = load_intrinsics((self.meta.get("intrinsics") or {}).get(cam))
        return self._intr[cam]


def split_calibration(samples, frac=0.3, seed=0):
    """deterministic split by id hash: (calibration, evaluation). Samples tagged goal_frame never go to calibration."""
    import hashlib
    cal, ev = [], []
    for s in samples:
        h = int(hashlib.sha1(f"{seed}:{s.id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        (cal if (h < frac and "goal_frame" not in s.tags) else ev).append(s)
    return cal, ev


class Writer:
    """build a dataset folder: w = Writer(dst, name, pose, ...); w.add(...) ; w.close()"""

    def __init__(self, dst, name, pose, intrinsics=None, notes=None):
        self.root = pathlib.Path(dst)
        for d in ("cam1", "cam2", "goal"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.meta = {"kind": "pullout-bench", "version": 1, "name": name, "pose": pose,
                     "intrinsics": intrinsics or {"cam1": CALIB_YAML + "#cam1", "cam2": CALIB_YAML + "#cam2"}, "goals": {pose: {}},
                     "gt_convention": "tool-frame correction (move that returns the gripper to the taught pose), code/vision/c1/geometry.py",
                     "notes": list(notes or [])}
        self.rows, self.pose = [], pose
        (self.root / "labels.jsonl").write_text("")

    def set_goal(self, cam, img_or_path, pose=None):
        pose = pose or self.pose
        rel = f"goal/{pose}_{cam}.jpg"
        self._put(img_or_path, self.root / rel)
        self.meta["goals"].setdefault(pose, {})[cam] = rel

    @staticmethod
    def _put(src, dst):
        if isinstance(src, np.ndarray):
            _cv2().imwrite(str(dst), src, [_cv2().IMWRITE_JPEG_QUALITY, 95])
        elif pathlib.Path(src).suffix.lower() in (".jpg", ".jpeg") and pathlib.Path(dst).suffix == ".jpg":
            shutil.copyfile(src, dst)
        else:  # png etc.: re-encode
            _cv2().imwrite(str(dst), read_image(src), [_cv2().IMWRITE_JPEG_QUALITY, 95])

    def add(self, id, source, pose, gt, cam1=None, cam2=None, state="unknown", **kw):
        for cam, src in (("cam1", cam1), ("cam2", cam2)):
            if src is not None:
                self._put(src, self.root / cam / f"{id}.jpg")
        s = Sample(id=id, source=source, pose=pose, gt={k: float(gt.get(k, 0.0)) for k in GT_KEYS}, state=state,
                   cam1_path=self.root / "cam1" / f"{id}.jpg" if cam1 is not None else None,
                   cam2_path=self.root / "cam2" / f"{id}.jpg" if cam2 is not None else None, **kw)
        with open(self.root / "labels.jsonl", "a") as fh:
            fh.write(json.dumps(s.row(self.root)) + "\n")
        self.rows.append(id)
        return s

    def close(self):
        (self.root / "meta.json").write_text(json.dumps(self.meta, indent=1) + "\n")
        return Dataset(self.root)


# ----------------------------------------------------------------------------------------------------------------- goal frames
def load_program_goals(pose="approach1", program="pullplace-reference", stage="grasp"):
    """{cam: (image, path)} of the taught-pose frames of the program's teach run (code/vision/servo/goals.py)"""
    import sys
    sys.path.insert(0, str(TASK / "code" / "vision"))
    from servo import goals
    out = {}
    for cam in ("cam1", "cam2"):
        try:
            img, info = goals.load_goal(program, stage, cam)
            if img is not None:
                out[cam] = (img, info["path"])
        except (FileNotFoundError, KeyError):
            pass
    return out


# ----------------------------------------------------------------------------------------------------------------- loader (a), (b'): C1 folders
def from_c1(src, dst, name=None, pose=None, source=None, goal_program="pullplace-reference", limit=None, with_goal=True):
    """collect_c1.py output (real) or to_coco.py c1 output (synthetic): images/NNNN_cam2.jpg + NNNN_cam1.jpg, labels.jsonl, meta.json.
    gt = row["label"] (the correction measured after the move, real) - the same field for synthetic rows. source: "real" unless the rows say synthetic."""
    src = pathlib.Path(src)
    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").is_file() else {}
    rows = [json.loads(ln) for ln in (src / "labels.jsonl").read_text().splitlines() if ln.strip()]
    if limit:
        rows = rows[:limit]
    pose = pose or (rows[0]["pose"] if rows else meta.get("pose", "approach1"))
    stage = (rows[0].get("stage") if rows else None) or meta.get("stage") or "grasp"
    synthetic = bool(meta.get("synthetic")) or any(r.get("synthetic") for r in rows)
    w = Writer(dst, name or f"{src.name}", pose, notes=[f"from {src} ({'synthetic' if synthetic else 'real'} C1 folder)"])
    if with_goal:
        for cam, (img, path) in load_program_goals(pose, goal_program, stage).items():
            w.set_goal(cam, img)
            w.meta["notes"].append(f"goal {cam}: {path}")
    for r in rows:
        i = f"{src.name}-{int(r['i']):04d}"
        state = r.get("plug_state") or STAGE_STATE.get(r.get("stage"), "unknown")
        w.add(i, source or ("synth" if synthetic else "real"), r["pose"], r["label"], cam1=src / r["cam1"] if r.get("cam1") else None,
              cam2=src / r["cam2"], state={"in_holder": "holder"}.get(state, state), offset_cmd=r.get("offset_cmd"),
              extra={k: r[k] for k in ("tilt_deg", "label_from_cmd", "drift_mm_during_grab", "board_shift") if k in r})
    return w.close()


# ----------------------------------------------------------------------------------------------------------------- loader (b): raw synth run
def from_synth_run(src, dst, name=None, pose=None, max_tilt=None, goal_program="pullplace-reference", limit=None, with_goal=True):
    """raw generator output of code/vision/synth/replicator_cell04.py: DIR/meta.json, DIR/frames/NNNNNN.json (frame meta: label = the
    correction to the (retargeted) taught pose, offset_cmd = what was applied, tilt_deg), images at frame["cameras"][cam]["image"], 2D
    keypoints and boxes in frame["cameras"][cam]["annotations"]. Frames of other look poses than `pose` are skipped; a frame whose tilt
    exceeds max_tilt deg is skipped when max_tilt is given (the C1 label is yaw only)."""
    src = pathlib.Path(src)
    gmeta = json.loads((src / "meta.json").read_text())
    stage_of = dict(lp.split(":") for lp in gmeta.get("look_poses", []))
    frames = [json.loads(p.read_text()) for p in sorted((src / "frames").glob("*.json"))]
    pose = pose or (frames[0].get("look_pose") if frames else "approach1")
    w = Writer(dst, name or f"{src.name}-{pose}", pose, notes=[f"from {src} (raw Isaac Sim generator output, seed {gmeta.get('seed')})"])
    if with_goal:
        for cam, (img, path) in load_program_goals(pose, goal_program, stage_of.get(pose, "grasp")).items():
            w.set_goal(cam, img)
            w.meta["notes"].append(f"goal {cam}: REAL taught-pose frame {path} (the generator has no zero-offset frame)")
    n = 0
    for fr in frames:
        m = fr["meta"]
        if fr.get("look_pose", pose) != pose or "cam2" not in fr["cameras"]:
            continue
        if max_tilt is not None and m.get("tilt_deg", 0.0) > max_tilt:
            continue
        kps, boxes = {}, {}
        for cam, c in fr["cameras"].items():
            for a in c.get("annotations", []):
                boxes.setdefault(cam, []).append({"category": a["category"], "xyxy": a["bbox_xyxy"]})
                for k in a.get("keypoints", []):
                    if k.get("v", 2) > 0:
                        kps.setdefault(cam, {})[f"{a['category']}.{k['name']}"] = [k["x"], k["y"]]
        w.add(f"{src.name}-{fr['frame']:06d}", "synth", pose, m["label"], cam1=src / fr["cameras"]["cam1"]["image"] if "cam1" in fr["cameras"] else None,
              cam2=src / fr["cameras"]["cam2"]["image"], state={"holder": "holder", "gripper": "gripper"}.get(fr.get("plug_state"), "unknown"),
              keypoints=kps, boxes=boxes, offset_cmd=m.get("offset_cmd"),
              extra={"tilt_deg": m.get("tilt_deg"), "board_shift": m.get("board_shift"), "frame": fr["frame"]})
        n += 1
        if limit and n >= limit:
            break
    return w.close()


# ----------------------------------------------------------------------------------------------------------------- loader (c): taught-pose real
TAUGHT_STILLS = (("2026-12-12-repeat-pull-2234", ("r1_0b_approach1",)), ("2026-12-12-repeat-pull-2239", ("r1_0b_approach1", "r2_0b_approach1")))


def build_taught_pose_real(dst, pose="approach1", program="pullplace-reference", runs=TAUGHT_STILLS, include_goal_frame=True):
    """Real frames at the taught pose with offset 0: the repeat-pull stills at approach1 (the arm reached the taught joints within 0.01 deg, so
    gt = 0 for every axis) and the teach-run frame itself (the goal image, tagged goal_frame: its error is 0 by construction and it is left out of
    the evaluation by default). The measured residual of the stills' tcp_pose against the taught pose is kept in extra.tcp_residual."""
    import sys
    sys.path.insert(0, str(TASK / "code" / "vision"))
    sys.path.insert(0, str(TASK / "code" / "vision" / "c1"))
    import geometry as geo
    from servo import goals
    kp = goals.load_key_poses(program)
    taught = goals.pose_item(kp, pose)["tcp_pose"]
    g = load_program_goals(pose, program, "grasp")
    w = Writer(dst, "taught-pose-real", pose, notes=[
        "real frames at the taught pose approach1, offset assumed 0 (arm at the taught joints within 0.01 deg)",
        "goal image = the teach-run frame of programs/pullplace-reference (run 5)"])
    for cam, (img, path) in g.items():
        w.set_goal(cam, img)
    for run, tags in runs:
        rd = find_task_file(f"{RUNS_REL}/{run}")
        if rd is None:
            w.meta["notes"].append(f"MISSING run folder {run}")
            continue
        still = {json.loads(ln)["tag"]: json.loads(ln) for ln in (rd / "stills.jsonl").read_text().splitlines() if ln.strip()}
        for tag in tags:
            res = {k: v for k, v in geo.correction(still[tag]["tcp_pose"], taught).items()} if tag in still else None
            w.add(f"{run[-4:]}-{tag}", "real", pose, {}, cam1=rd / "cam1" / f"{tag}.jpg", cam2=rd / "cam2" / f"{tag}.jpg", state="holder",
                  extra={"run": run, "tcp_residual": res})
    if include_goal_frame and "cam2" in g:
        w.add("run5-approach1-goal", "real", pose, {}, cam1=g["cam1"][0] if "cam1" in g else None, cam2=g["cam2"][0], state="holder",
              tags=["goal_frame"], extra={"run": "2026-12-12-16-teach-run5", "path": g["cam2"][1]})
    return w.close()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="build a pull-out benchmark dataset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("c1", "synth"):
        s = sub.add_parser(n)
        s.add_argument("src")
        s.add_argument("dst")
        s.add_argument("--pose")
        s.add_argument("--limit", type=int)
    sub.add_parser("taught-pose-real").add_argument("dst")
    a = ap.parse_args(argv)
    if a.cmd == "c1":
        d = from_c1(a.src, a.dst, pose=a.pose, limit=a.limit)
    elif a.cmd == "synth":
        d = from_synth_run(a.src, a.dst, pose=a.pose, limit=a.limit)
    else:
        d = build_taught_pose_real(a.dst)
    print(f"{d.root}: {len(d.samples)} samples")


if __name__ == "__main__":
    main()
