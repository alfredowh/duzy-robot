"""Stage table and goal frames of the reference programs (KIT-ADR-008, KIT-ADR-010).

A stage is "look here, then decide": the arm stands at the named pose of the program and cam2 is compared with the goal frame that the
teach run stored at that pose. Port 2 of the programs is Port A; Port B has no taught program (entry present, None).

    STAGES[stage] = pose name;  PROGRAMS[program] = dict(path, source run id, frames known to be unreliable)
    load_goal(program, stage, cam="cam2") -> (bgr image, info dict)

Run 5b: its frames at approach1, grasp1, lin_pre_insert and lin_at_port2 were captured while the arm stood at the END of the touch-up
(the four frames show one scene, see OFFLINE-CHECK.md), so they are not goals. The tcp_pose of those poses is identical in run 5 and 5b
(checked on key_poses.json), therefore load_goal takes the run 5 frame for them and says so in info["frame_from"].
"""
from __future__ import annotations

import json
import pathlib
import subprocess

import cv2

TASK_REALIZATION = pathlib.Path(__file__).resolve().parents[3]
RUNS_REL = "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"

STAGES = {"grasp": "approach1", "pre_insert": "lin_at_port2", "insert": "insert"}
PORTS = {"A": "program port 2 (taught, run 5 / 5b)", "B": None}  # port B: not taught

PROGRAMS = {
    "pullplace-reference": {"path": "programs/pullplace-reference", "run_id": "2026-12-12-16-teach-run5", "bad_frames": set(), "fallback": None},
    "pullplace-reference-run5b": {"path": "programs/pullplace-reference-run5b", "run_id": "2026-12-12-23-touchup-run5b",
                                  "bad_frames": {"approach1", "grasp1", "lin_pre_insert", "lin_at_port2"},
                                  "fallback": "pullplace-reference"},
}

# stage table per port and program: (stage -> pose name); None = not taught (a program with its own stages.json is looked up there)
STAGE_TABLE = {
    "A": {p: dict(STAGES) for p in PROGRAMS},
    "B": {p: None for p in PROGRAMS},
}

# stages.json next to key_poses.json (optional): {"name": "end A", "grasp": look pose, "pull_out_end": pose that ends the pull-out stage,
# "pre_insert": look pose, "insert": insert pose}. Missing file or key: the run 5 names.
DEFAULT_STAGE_MAP = {"grasp": "approach1", "pull_out_end": "lift_up", "pre_insert": "lin_at_port2", "insert": "insert"}


def stage_map(program):
    """stage -> pose name of the program (stages.json over the run 5 defaults)"""
    m = dict(DEFAULT_STAGE_MAP)
    f = program_dir(program) / "stages.json"
    if f.is_file():
        m.update({k: v for k, v in json.loads(f.read_text()).items() if k in DEFAULT_STAGE_MAP and v})
    return m


def _roots():
    yield TASK_REALIZATION
    try:
        common = subprocess.run(["git", "-C", str(pathlib.Path(__file__).resolve().parent), "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], capture_output=True, text=True, check=True).stdout.strip()
        yield pathlib.Path(common).parent / "TASK-realization"
    except (OSError, subprocess.CalledProcessError):
        return


def find_file(rel):
    """first existing <root>/<rel> over the worktree and the main checkout"""
    for r in _roots():
        if (r / rel).is_file():
            return r / rel
    return None


def program_dir(program):
    return TASK_REALIZATION / PROGRAMS[program]["path"] if program in PROGRAMS else pathlib.Path(program)


def load_key_poses(program):
    return json.loads((program_dir(program) / "key_poses.json").read_text())


def pose_name_for(stage, program="pullplace-reference", port="A"):
    if port == "B" and program in PROGRAMS:
        raise KeyError(f"port B / {program}: not taught")
    return stage_map(program)[stage]


def pose_item(kp, name):
    return next(i for i in kp["items"] if i["kind"] == "pose" and i.get("name") == name)


def sim_frame_path(program, pose, cam="cam2"):
    """VISION_BACKEND=sim: the rendered goal frame autorun/refs/sim/goals/<program>/<pose>_<cam>.jpg, or None (KIT-ADR-015 am.1: a render is
    never compared with a photo of the real cell; a missing sim goal fails closed like a missing teach frame)"""
    p = TASK_REALIZATION / "code" / "vision" / "autorun" / "refs" / "sim" / "goals" / pathlib.Path(str(program)).name / f"{pose}_{cam}.jpg"
    return p if p.is_file() else None


def is_sim_backend():
    import os
    return (os.environ.get("VISION_BACKEND") or "cell").strip().lower() == "sim"


def frame_path(program, pose, cam="cam2"):
    """path of the goal frame of the pose in the program's source teach run, or None when it does not exist; under VISION_BACKEND=sim the
    rendered sim goal (sim_frame_path)"""
    import os
    if (os.environ.get("VISION_BACKEND") or "cell").strip().lower() == "sim":
        return sim_frame_path(program, pose, cam)
    kp = load_key_poses(program)
    seq = pose_item(kp, pose).get("frame_seq")
    fr = next((f for f in kp.get("frames", []) if f["seq"] == seq), None)
    if fr is None or cam not in fr["files"]:
        return None
    return find_file(f"{RUNS_REL}/{PROGRAMS[program]['run_id'] if program in PROGRAMS else kp['run_id']}/{fr['files'][cam]}")


def load_goal(program, stage, cam="cam2", port="A"):
    """(image, info): the goal frame of the stage; info has pose, tcp_pose, path, frame_from"""
    pose = pose_name_for(stage, program, port)
    src = program
    cfg = PROGRAMS.get(program, {})
    if pose in cfg.get("bad_frames", ()) and cfg.get("fallback"):
        src = cfg["fallback"]
    p = frame_path(src, pose, cam)
    if p is None:
        raise FileNotFoundError(f"no {cam} goal frame for {program} / {pose}")
    kp = load_key_poses(program)
    return cv2.imread(str(p)), {"program": program, "stage": stage, "pose": pose, "tcp_pose": pose_item(kp, pose)["tcp_pose"],
                                "path": str(p), "frame_from": src}
