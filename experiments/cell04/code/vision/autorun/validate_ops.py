#!/usr/bin/env python3
"""Offline validation of op_check.py on the real frames of the finished pull-out rounds (KIT-ADR-008 am.5).

    ~/venvs/cell/bin/python code/vision/autorun/validate_ops.py --out <scratch dir> [--no-cosmos]

Ground truth = LABELS below, set by eye on both cameras on 2026-12-13 (NOT "every round succeeded": the put-back left the plug leaning
or lying in every observed round, and several stills are stale stream frames that show the previous pose). Each frame label says what
the FRAME shows; "stale" marks frames whose content is older than the pose they are named after. The checks are scored against
the frame content; ops.jsonl goes to --out, never into the run folders.
References used by the checks and therefore not scored for that check: refs/holder_column_bg.png = 2234 r1_1_lift_up (column test),
refs/fingers_empty.jpg = 0022 r3_1_approach1 (Cosmos fingers question; fingers_full.jpg is the run 5 goal, not a scored frame).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import op_check as oc  # noqa: E402

RUNS = oc.TASK_REALIZATION / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"
SETS = {"2234": "2026-12-12-repeat-pull-2234", "2239": "2026-12-12-repeat-pull-2239", "0016": "2026-12-13-batch-pull-0016",
        "0017": "2026-12-13-batch-pull-0017", "0020": "2026-12-13-cycle-pull-0020", "0022": "2026-12-13-cycle-pull-0022",
        "0032": "2026-12-13-cycle-pull-0032", "0033": "2026-12-13-cycle-pull-0033", "0037": "2026-12-13-cycle-pull-0037"}

# cam1 holder content: UPRIGHT (plug standing in the right holder), NOT_UPRIGHT (leaning or lying out of it), EMPTY (no plug at the holder);
# arm = the gripper is in the column above the holder.  cam2 at approach1: plug between the fingers (True/False), fresh = the frame was
# taken at the approach pose (False: during the descent).
U, N, E = "UPRIGHT", "NOT_UPRIGHT", "EMPTY"
CAM1 = {
    "2234/r1_0_start": (U, False), "2234/r1_0b_approach1": (U, True), "2234/r1_1_lift_up": (E, False), "2234/r1_2_put_back": (N, True),
    "2239/r1_0_start": (N, False), "2239/r1_0b_approach1": (U, True), "2239/r1_1_lift_up": (E, False), "2239/r1_2_put_back": (N, True),
    "2239/r2_0_start": (U, False), "2239/r2_0b_approach1": (U, True), "2239/r2_1_lift_up": (E, False), "2239/r2_2_put_back": (N, True),
    "0016/r1_0_home": (U, False),
    "0017/r1_0_home": (U, False), "0017/r1_1_approach1": (U, True), "0017/r1_2_lift_up": (E, False), "0017/r1_3_put_back": (N, True),
    "0017/r2_0_home": (N, False),
    "0020/r1_0_hover": (U, False), "0020/r1_1_approach1": (U, True), "0020/r1_2_lift_up": (E, True),
    "0022/r1_0_hover": (U, False), "0022/r1_1_approach1": (U, True), "0022/r1_2_lift_up": (U, True),   # stale: shows the approach
    "0022/r1_3_put_back": (N, True), "0022/r2_0_hover": (N, False), "0022/r2_1_approach1": (U, True), "0022/r2_2_lift_up": (E, True),
    "0022/r2_3_put_back": (U, True),   # stale: frame from the insertion, cam2 shows the plug lying on the table afterwards
    "0022/r3_0_hover": (N, False), "0022/r3_1_approach1": (N, False),  # stale: no gripper in the frame
    "0032/r1_0_hover": (U, False),
    "0033/r1_0_hover": (U, False), "0033/r1_1_approach1": (U, True), "0033/r1_2_lift_up": (E, False), "0033/r1_3_put_back": (N, True),
    "0033/r2_0_hover": (N, True),      # a hand at the holder
    "0033/r2_1_approach1": (U, False),
    "0037/r1_0_hover": (E, False),
}
STALE = {"0022/r1_2_lift_up", "0022/r2_3_put_back", "0022/r3_1_approach1"}
CAM2_APPROACH = {  # key: (plug between the fingers, fresh at the approach pose)
    "2234/r1_0b_approach1": (True, True), "2239/r1_0b_approach1": (True, True), "2239/r2_0b_approach1": (True, True),
    "0017/r1_1_approach1": (True, True), "0020/r1_1_approach1": (True, False), "0022/r1_1_approach1": (True, True),
    "0022/r2_1_approach1": (True, False), "0022/r3_1_approach1": (False, True),
}
# taken before stills_stream waited for fresh frames (no "frames" in stills.jsonl); ORB scale 0.81 / 0.92 says during the descent,
# but there is no independent proof: reported, not scored
CAM2_UNSCORED = ["0033/r1_1_approach1", "0033/r2_1_approach1"]
KNOWN_BAD = "0017/r2_0_home"


def frame(key, cam):
    s, tag = key.split("/")
    return RUNS / SETS[s] / cam / f"{tag}.jpg"


def stills_gripper(key):
    s, tag = key.split("/")
    p = RUNS / SETS[s] / "stills.jsonl"
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["tag"] == tag:
            return r.get("gripper") or {}
    return None


def round_no(name):
    """r3-pull -> 3, run-2-pull -> 2"""
    import re
    return int(re.search(r"(\d+)", name).group(1))


def score(rows):
    n = len(rows)
    k = sum(1 for r in rows if r["correct"])
    return f"{k}/{n}" + (f" ({100.0 * k / n:.0f} %)" if n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="scratch folder for ops.jsonl and rounds.md")
    ap.add_argument("--no-cosmos", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ops.jsonl").unlink(missing_ok=True)
    holder = None if a.no_cosmos else (lambda im: oc.cosmos_holder_state(im, log_path=str(out / "supervisor.jsonl")))
    fingers = None if a.no_cosmos else oc.cosmos_fingers
    res = collections.defaultdict(list)
    times = collections.defaultdict(list)

    def keep(name, key, expect, got, correct, ms, note=""):
        res[name].append({"key": key, "expect": expect, "got": got, "correct": correct, "note": note})
        times[name].append(ms)

    present = [k for k in CAM1 if frame(k, "cam1").exists()]
    # 1. after_put_back / before_round: proceed iff the frame shows the plug UPRIGHT with the column free of the arm
    for key in present:
        lab, arm = CAM1[key]
        im = oc.read_bgr(frame(key, "cam1"))
        t0 = time.monotonic()
        r = oc.holder_upright("after_put_back", im, holder=None, evidence=[frame(key, "cam1")], round=key, label="validate")
        ms = int((time.monotonic() - t0) * 1000)
        oc.record(out, r)
        col = r["checks"][0]
        if arm:   # arm in the column: the test must not say proceed unless the plug really stands (it reports OCCLUDED -> retry)
            keep("after_put_back column (arm in view)", key, "not proceed" if lab != U else "proceed or retry", r["decision"],
                 r["decision"] != "proceed" if lab != U else True, ms, col["value"])
        else:
            want = "proceed" if lab == U else "not proceed"
            keep("after_put_back column (arm-free)", key, want, r["decision"], (r["decision"] == "proceed") == (lab == U), ms, col["value"])
        if holder and not arm:
            t0 = time.monotonic()
            h = holder(im)
            ms = int((time.monotonic() - t0) * 1000)
            keep("cosmos holder_state FULL iff upright (arm-free)", key, "FULL" if lab == U else "not FULL", h and h["state"],
                 bool(h) and ((h["state"] == "FULL") == (lab == U)), ms, h and h["votes"])
    # 2. after_grasp_pull: lift_up frames with the recorded gripper -> proceed when the frame shows the holder EMPTY;
    #    approach frames (plug still in the holder) with a fake holding gripper -> abort
    for key in present:
        lab, arm = CAM1[key]
        tag = key.split("/")[1]
        if "lift_up" in tag:
            g = stills_gripper(key)
            want = "proceed" if lab == E else "abort"
        elif "approach1" in tag and lab == U:
            g = {"width": 0.0125, "grip_detected": True}
            want = "abort"
        else:
            continue
        im = oc.read_bgr(frame(key, "cam1"))
        if holder is None:
            continue
        t0 = time.monotonic()
        r = oc.after_grasp_pull(g or {}, im, holder=holder, evidence=[frame(key, "cam1")], round=key, label="validate")
        ms = int((time.monotonic() - t0) * 1000)
        oc.record(out, r)
        keep("after_grasp_pull (grip + cosmos EMPTY)", key, want, r["decision"], r["decision"] == want, ms,
             [(c["name"], c["value"]) for c in r["checks"]])
    # 3. after_approach on the approach1 cam2 frames
    import goals
    goal, _ = goals.load_goal("pullplace-reference", "grasp")
    for key, (plug, fresh) in CAM2_APPROACH.items():
        if not frame(key, "cam2").exists():
            continue
        im = oc.read_bgr(frame(key, "cam2"))
        r = oc.after_approach(im, goal, fingers=None, evidence=[frame(key, "cam2")], round=key, label="validate")
        oc.record(out, r)
        want = "proceed" if (plug and fresh) else "not proceed"
        off, sc_, ncc = r["checks"][0], r["checks"][1], r["checks"][2]
        keep("after_approach decision", key, want, r["decision"], (r["decision"] == "proceed") == (plug and fresh), r["ms"],
             f"offset {off['value']} mm ({off['dx_px']}, {off['dy_px']}) px, scale {sc_['value']}, ncc {ncc['value']}")
        keep("plug_between_fingers ncc", key, plug, ncc["ok"], ncc["ok"] == plug or not fresh, r["ms"], ncc["value"])
        if fingers and key != "0022/r3_1_approach1":   # that frame is the EMPTY reference
            t0 = time.monotonic()
            f = fingers(im)
            ms = int((time.monotonic() - t0) * 1000)
            keep("cosmos plug_between_fingers", key, "FULL" if plug else "EMPTY", f and f["state"],
                 bool(f) and f["state"] == ("FULL" if plug else "EMPTY"), ms, f and f["votes"])
    for key in CAM2_UNSCORED:
        if frame(key, "cam2").exists():
            r = oc.after_approach(oc.read_bgr(frame(key, "cam2")), goal, fingers=None, round=key, label="validate (unscored)")
            print(f"unscored {key}: {r['decision']} {oc.key_numbers(r)}")
    # 4. after_move on every replay summary of the sets (all moves reached their target)
    for s, d in SETS.items():
        runs = sorted((RUNS / d).glob("r[0-9]*-pull/summary.json")) + sorted((RUNS / d).glob("run-*-pull/summary.json"))
        for sj in runs:
            summ = json.loads(sj.read_text())
            rnd = round_no(sj.parent.name)
            hist = collections.defaultdict(list)
            for other in runs:
                if round_no(other.parent.name) < rnd:
                    for st in oc.steps_from_summary(json.loads(other.read_text())):
                        if st["force_n"] is not None:
                            hist[st["step"]].append(st["force_n"])
            r = oc.after_move(oc.steps_from_summary(summ), hist, evidence=[sj], round=f"{s}/{sj.parent.name}", label="validate", source="replay")
            oc.record(out, r)
            warns = [c["name"] for c in r["checks"] if c["severity"] == oc.WARN and c["ok"] is False]
            keep("after_move (replay summaries)", f"{s}/{sj.parent.name}", "proceed", r["decision"], r["decision"] == "proceed", r["ms"],
                 f"warnings {warns}" if warns else "")
    # 5. the known-bad frame
    im = oc.read_bgr(frame(KNOWN_BAD, "cam1"))
    r = oc.holder_upright("before_round", im, holder=holder, evidence=[frame(KNOWN_BAD, "cam1")], round=KNOWN_BAD, label="known bad")
    oc.record(out, r)
    oc.write_rounds_md(out)

    print("# op_check offline validation\n")
    for name, rows in res.items():
        ms = sorted(times[name])
        print(f"## {name}: {score(rows)} correct, median {ms[len(ms) // 2]} ms, max {ms[-1]} ms")
        for x in rows:
            print(f"  {'ok ' if x['correct'] else 'BAD'} {x['key']:<26} expect {str(x['expect']):<22} got {str(x['got']):<12} "
                  f"{'(stale) ' if x['key'] in STALE else ''}{x['note']}")
        print()
    print(f"## known-bad frame {KNOWN_BAD}: decision {r['decision']}, checks {[(c['name'], c['value'], c['ok']) for c in r['checks']]}")
    json.dump({k: v for k, v in res.items()}, open(out / "validation.json", "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
