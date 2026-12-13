#!/usr/bin/env python3
"""P.T5 data sets (plan pose-pullout-benchmark): one held-out split used by C1, C2 and the benchmark, and the real evaluation set.

    ~/venvs/cell/bin/python make_sets.py split  <bench_labels.jsonl>            -> heldout_ids.txt (next to this file)
    ~/venvs/cell/bin/python make_sets.py synth  <synth jpg folder> <dst>        -> benchmark dataset of the HELD-OUT synth frames only
    ~/venvs/cell/bin/python make_sets.py real   <dst>                           -> taught-pose stills + 2026-12-13 cycle/batch approach1 stills

Split: 15 % of the synth ids, stratified by (state, design, empty_variant), deterministic (sha1 of "pt5:<id>"). C1 and C2 train on the
complement only; the benchmark scores only these ids (goal_image takes 30 % of them as its calibration split).
Real set: offset assumed 0 for every frame (the arm was at the taught approach1 joints); cycle-pull-0022 r3_1_approach1 is tagged
known_miss (the plug was tilted in its holder) and is reported separately.
"""
import hashlib
import json
import pathlib
import shutil
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path.insert(0, str(BENCH))
SPLIT = HERE / "heldout_ids.txt"
FRAC = 0.15
REAL_RUNS = (("2026-12-13-batch-pull-0017", ("r1_1_approach1",)), ("2026-12-13-cycle-pull-0020", ("r1_1_approach1",)),
             ("2026-12-13-cycle-pull-0022", ("r1_1_approach1", "r2_1_approach1", "r3_1_approach1")))
KNOWN_MISS = {"0022-r3_1_approach1"}


def make_split(labels):
    rows = [json.loads(ln) for ln in pathlib.Path(labels).read_text().splitlines() if ln.strip()]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["state"], r.get("design"), r.get("empty_variant"))].append(r["id"])
    held = []
    for k, ids in sorted(groups.items(), key=lambda kv: str(kv[0])):
        ids = sorted(ids, key=lambda i: hashlib.sha1(f"pt5:{i}".encode()).hexdigest())
        held += ids[:max(1, round(len(ids) * FRAC))]
        print(f"{k}: {len(ids)} -> held out {max(1, round(len(ids) * FRAC))}")
    SPLIT.write_text("\n".join(sorted(held)) + "\n")
    print(f"{len(held)} of {len(rows)} held out -> {SPLIT}")


def heldout():
    return set(SPLIT.read_text().split())


def synth(src, dst):
    import dataset as ds
    d = ds.from_synth_run(src, dst, name="bench-pullout-v1-heldout")
    keep = heldout()
    # dataset ids are "<folder name>-<frame:06d>"; the generator ids are "bench-pullout-v1-<frame:06d>": match on the frame number
    frames = {int(i.rsplit("-", 1)[1]) for i in keep}
    lab = pathlib.Path(dst) / "labels.jsonl"
    rows = [json.loads(ln) for ln in lab.read_text().splitlines() if ln.strip()]
    state = {int(json.loads(ln)["frame"]): json.loads(ln)["state"] for ln in (pathlib.Path(src) / "bench_labels.jsonl").read_text().splitlines() if ln.strip()}
    out = []
    for r in rows:
        f = int(r["extra"]["frame"])
        if f in frames:
            r["extra"]["bench_state"] = state[f]  # FULL / EMPTY (the loader maps EMPTY to "unknown")
            r["state"] = "holder" if state[f] == "FULL" else "empty"
            out.append(r)
        else:
            for cam in ("cam1", "cam2"):
                if r.get(cam):
                    (pathlib.Path(dst) / r[cam]).unlink(missing_ok=True)
    lab.write_text("".join(json.dumps(r) + "\n" for r in out))
    m = json.loads((pathlib.Path(dst) / "meta.json").read_text())
    m["notes"].append(f"P.T5 held-out split only: {len(out)} of {len(rows)} frames ({SPLIT.name}); C1 and C2 never trained on them")
    (pathlib.Path(dst) / "meta.json").write_text(json.dumps(m, indent=1) + "\n")
    print(f"{dst}: {len(out)} held-out samples")


def real(dst):
    import dataset as ds
    if pathlib.Path(dst).exists():
        shutil.rmtree(dst)
    d = ds.build_taught_pose_real(dst, runs=ds.TAUGHT_STILLS + REAL_RUNS)
    lab = pathlib.Path(dst) / "labels.jsonl"
    rows = [json.loads(ln) for ln in lab.read_text().splitlines() if ln.strip()]
    for r in rows:
        if r["id"] in KNOWN_MISS:
            r["tags"] = r.get("tags", []) + ["known_miss"]
            r["source"] = "real-known-miss"
        elif r["extra"].get("run", "").startswith("2026-12-13"):
            r["source"] = "real-cycle"
    lab.write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = json.loads((pathlib.Path(dst) / "meta.json").read_text())
    m["name"] = "pt5-real-approach1"
    m["notes"].append("P.T5: + cam2/cam1 approach1 stills of 2026-12-13 batch-pull-0017, cycle-pull-0020, cycle-pull-0022 (offset assumed 0); "
                      "source real-known-miss = cycle-pull-0022 r3 (plug tilted in its holder)")
    (pathlib.Path(dst) / "meta.json").write_text(json.dumps(m, indent=1) + "\n")
    print(f"{dst}: {len(rows)} samples ({len(d.samples)} built)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"split": lambda: make_split(sys.argv[2]), "synth": lambda: synth(sys.argv[2], sys.argv[3]), "real": lambda: real(sys.argv[2])}[cmd]()
