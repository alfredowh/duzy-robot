#!/usr/bin/env python3
"""Real labelled cam2 frames at approach1 (stage grasp) as C1 datasets (collect_c1 format), for training and for the held-out real evaluation.

    ~/venvs/cell/bin/python code/vision/c1/build_real_c1.py --out local-only/datasets/c1-real-v1

Label = geometry.correction(still tcp_pose, taught approach1 tcp_pose) (the C1 convention: the tool-frame move back to the taught pose), so the
Jacobian probe frames of the adaptive rounds (r*_jac_approach1_px/mx/py/my, nominal +-2 mm) carry the offset the arm really reached, not the
nominal one. Every label assumes the plug and its holder did not move between runs (the label is the arm's offset, not the plug's).
Only approach1 frames qualify: C1 has no stage for the pull-out or put-back poses. Simulation runs (adaptive-sim-*) are excluded.
Split by WHOLE RUN (frames of one run are near-duplicates): HELDOUT_RUNS -> <out>-heldout, the rest -> <out>-train; the known miss
(cycle-pull-0022 r3, plug tilted in the holder) goes to neither and is written to <out>-knownmiss.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
TASK = VISION.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(VISION))
sys.path.insert(0, str(VISION / "bench" / "pullout"))
import geometry as geo  # noqa: E402

RUNS_REL = "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"
RUNS = {  # run -> approach1 still tags (cam2/<tag>.jpg)
    "2026-12-12-repeat-pull-2234": ("r1_0b_approach1",),
    "2026-12-12-repeat-pull-2239": ("r1_0b_approach1", "r2_0b_approach1"),
    "2026-12-13-batch-pull-0017": ("r1_1_approach1",),
    "2026-12-13-cycle-pull-0020": ("r1_1_approach1",),
    "2026-12-13-cycle-pull-0022": ("r1_1_approach1", "r2_1_approach1", "r3_1_approach1"),
    "2026-12-13-cycle-pull-0033": ("r1_1_approach1", "r2_1_approach1"),
    "2026-12-13-cycle-pull-0038": ("r1_1_approach1",),
    "2026-12-13-adaptive-0051": ("r1_1_approach1_jacref", "r1_jac_approach1_px", "r1_jac_approach1_mx", "r1_jac_approach1_py",
                                 "r1_jac_approach1_my", "r1_1_approach1_i0", "r1_1_approach1_i1"),
    "2026-12-13-adaptive-0104": ("r1_1_approach1_i0",),
}
# held out: the only run with known non-zero offsets (0051, Jacobian probe) and the two newest runs
HELDOUT_RUNS = ("2026-12-13-adaptive-0051", "2026-12-13-adaptive-0104", "2026-12-13-cycle-pull-0038")
KNOWN_MISS = {("2026-12-13-cycle-pull-0022", "r3_1_approach1")}


def main(argv=None):
    import dataset as ds
    from servo import goals
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="prefix; writes <out>-train, <out>-heldout, <out>-knownmiss")
    a = ap.parse_args(argv)
    taught = goals.pose_item(goals.load_key_poses("pullplace-reference"), "approach1")["tcp_pose"]
    sets = {"train": [], "heldout": [], "knownmiss": []}
    g = ds.load_program_goals("approach1", "pullplace-reference", "grasp")
    if "cam2" in g:  # the teach-run frame itself: offset 0 by definition
        sets["train"].append(("2026-12-12-16-teach-run5", "approach1_goal", pathlib.Path(g["cam2"][1]),
                              {k: 0.0 for k in geo.KEYS} | {"tilt_deg": 0.0}, taught))
    for run, tags in RUNS.items():
        rd = ds.find_task_file(f"{RUNS_REL}/{run}")
        if rd is None:
            print(f"MISSING run {run}")
            return 1
        still = {json.loads(ln)["tag"]: json.loads(ln) for ln in (rd / "stills.jsonl").read_text().splitlines() if ln.strip()}
        for tag in tags:
            lab = geo.correction(still[tag]["tcp_pose"], taught)
            key = "knownmiss" if (run, tag) in KNOWN_MISS else ("heldout" if run in HELDOUT_RUNS else "train")
            sets[key].append((run, tag, rd / "cam2" / f"{tag}.jpg", lab, still[tag]["tcp_pose"]))
    for key, rows in sets.items():
        d = pathlib.Path(f"{a.out}-{key}")
        if d.exists():
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True)
        with open(d / "labels.jsonl", "w") as fh:
            for i, (run, tag, src, lab, tcp) in enumerate(rows):
                name = f"images/{run[-4:]}_{tag}_cam2.jpg"
                shutil.copyfile(src, d / name)
                fh.write(json.dumps({"i": i, "id": f"real-{run[-4:]}-{tag}", "stage": "grasp", "cam2": name, "state": 1, "run": run, "tag": tag,
                                     "label": {k: round(float(lab[k]), 4) for k in geo.KEYS}, "tilt_deg": round(float(lab["tilt_deg"]), 4),
                                     "tcp_pose": tcp, "source": str(src)}) + "\n")
                print(f"{key:9s} {run} {tag:24s} " + " ".join(f"{k} {lab[k]:+6.2f}" for k in geo.KEYS))
        (d / "meta.json").write_text(json.dumps({"name": d.name, "pose": "approach1", "stage": "grasp", "split": key,
                                                 "label": "geometry.correction(still tcp_pose, taught approach1 tcp_pose of pullplace-reference)",
                                                 "assumption": "plug and holder did not move between runs", "heldout_runs": list(HELDOUT_RUNS)}, indent=1))
    print({k: len(v) for k, v in sets.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
