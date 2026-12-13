#!/usr/bin/env python3
"""Build the seated load profile (autorun/refs/<backend>/seat_profile_<backend>.json) from a CLEAN insert of the insert stage.

    seat_profile.py <rounds.jsonl> [--try N] [--source TEXT] [--out FILE] [--check-only]

Per insert step of the try (keyed by its planned remaining depth, as jam_check uses it): delta[j] = max(load_abs_peak[j], load_end[j]) - e_ins0[j],
with e_ins0 = load_end - load_rise of the same step (both logged by insert_stage.run_steps since fe4a7c3). The step PEAK is used, not the end
value: the in-window rule compares every 0.1 s reading with the profile, so an end-value profile would sit under the mid-step peaks.
Before writing, the try's own steps are replayed through insert_stage.jam_check with the new profile (peak readings, previous step end as
e_prev): a clean insert must not stop. Exit 0 written (or check passed), 2 a step of the clean try stops under its own profile, 3 no data.
Only for the sim or a reviewed clean cell run; the numbers stay PROVISIONAL (KIT-ADR-008 am.14, coordinator 2026-12-13)."""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import insert_stage as IS  # noqa: E402


def insert_steps(rec, k=None):
    tries = (rec.get("insert") or {}).get("tries") or []
    if not tries:
        return []
    t = tries[k - 1] if k else tries[-1]
    return [s for s in t.get("steps", []) if s["step"].startswith("insert ") and s.get("load_rise") and s.get("load_end")
            and s.get("remaining_mm") is not None]


def build(steps):
    pts = []
    for s in steps:
        e0 = [a - b for a, b in zip(s["load_end"], s["load_rise"])]
        top = [max(p, e) for p, e in zip(s.get("load_abs_peak") or s["load_end"], s["load_end"])]
        pts.append({"remaining_mm": round(float(s["remaining_mm"]), 3), "delta": [round(a - b, 3) for a, b in zip(top, e0)]})
    return pts


def replay(steps, pts):
    prof = sorted(((p["remaining_mm"], p["delta"]) for p in pts), key=lambda t: t[0])
    e_ins0 = [a - b for a, b in zip(steps[0]["load_end"], steps[0]["load_rise"])]
    prev = e_ins0
    for s in steps:
        for e in (s.get("load_abs_peak") or s["load_end"], s["load_end"]):
            why = IS.jam_check(e, prev, e_ins0, s["remaining_mm"], prof)
            if why:
                return s["step"], why
        prev = s["load_end"]
    return None, None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds")
    ap.add_argument("--try", dest="k", type=int, default=None)
    ap.add_argument("--source", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    rec = [json.loads(x) for x in open(a.rounds) if x.strip()][-1]
    steps = insert_steps(rec, a.k)
    if not steps:
        print("NO DATA: no insert step with load_end / load_rise in that try"); return 3
    pts = build(steps)
    bad, why = replay(steps, pts)
    print(f"{len(pts)} points, remaining {pts[0]['remaining_mm']} .. {pts[-1]['remaining_mm']} mm; max delta "
          f"{[round(max(abs(p['delta'][j]) for p in pts), 3) for j in range(6)]}")
    if bad:
        print(f"REPLAY STOPS the clean try at {bad}: {why}"); return 2
    print("replay: the clean try passes its own profile")
    if a.check_only:
        return 0
    out = pathlib.Path(a.out) if a.out else IS.seat_profile_file()
    out.write_text(json.dumps({"source": a.source or f"{a.rounds} ({rec.get('round_id')})", "built_by": "adaptive/seat_profile.py",
                               "points": pts}, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
