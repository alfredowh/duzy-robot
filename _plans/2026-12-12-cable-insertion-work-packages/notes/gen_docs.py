"""Regenerate plan.md, status.md and subtasks/ from wps.json (the single source of truth).

Run from anywhere: python3 _plans/2026-12-12-cable-insertion-work-packages/notes/gen_docs.py
Edit wps.json, never the generated files' work-package sections by hand.
"""
import json
import re
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
D = json.loads((PKG / "wps.json").read_text(encoding="utf-8"))
WP = {w["id"]: w for w in D["wps"]}
SLOT = {s["id"]: s for s in D["slots"]}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40].strip("-")


def sub_name(i, w):
    return f"{i:02d}-{w['id'].lower()}-{slug(w['name'])}.md"


# ---------- plan.md ----------
L = []
L.append("# Cable insertion: modular work packages and tracks\n")
L.append("Status: PROPOSED (team, not BB). Date: 2026-12-12. Source of truth: `wps.json` (regenerate with `notes/gen_docs.py`).")
L.append("Reference spec: `spec.md` -> `_analysis/2026-12-12-cable-insertion-brainstorm/design.md`. Deck: `docs/deck/cable-insertion-reach-and-click.pptx`.\n")
L.append("## Goal\n")
L.append("Split the cable insertion work so that five people can build in parallel, and so that the concept stays modular:")
L.append("every work package fills a **slot** with a fixed signature, and a **track** is only a choice of which package fills")
L.append("which slot (`configs/tracks/<track>.yaml`). Swapping the scripted reach for GR00T, or the scripted insert for RL, is a")
L.append("one-line config change, and the A/B between them runs on the same start poses.\n")
L.append("Facts this rests on (NOTES.md, 2026-12-12 11:12): board fixed; connector tolerance ~1 mm; Day 1 = plug at a fixed start")
L.append("pose, stretch = plug moved; wrist + context camera; no F/T sensor on our cell (WSG 50-110 has none); cell_api gives the controller's estimated joint torques and TCP wrench.\n")
L.append("## Given: what we have to work with\n")
L.append(D["given_note"] + "\n")
L.append("| Area | Item | Detail | Status | Used by |")
L.append("|---|---|---|---|---|")
for g in D["given"]:
    L.append(f"| {g['cat']} | {g['item']} | {g['detail']} | {g['status']} | {', '.join(g['used'])} |")
L.append("\nForce / torque by robot at the event (organisers' gateway source, `code/cell/forgisx-december-docs/ros2_ws/src/robot/robot_sdk/`):\n")
L.append("| Robot | Sensor | What cell_api gives |")
L.append("|---|---|---|")
for r in D["robots_ft"]:
    L.append(f"| {r['robot']} | {r['ft']} | {r['api']} |")
L.append("")
L.append("## Architecture: slots (the interfaces)\n")
L.append("| Slot | Required | Signature | Why |")
L.append("|---|---|---|---|")
for s in D["slots"]:
    L.append(f"| {s['name']} (`{s['id']}`) | {'yes' if s['required'] else 'no'} | `{s['sig']}` | {s['why']} |")
L.append("\nA track is runnable when every required slot is filled. The orchestrator (P11) refuses to start otherwise.\n")
L.append("## Pipeline: policy development and roll-out\n")
L.append("Diagram: the work-packages page (artifact) or `notes/page/index.html`. Dashed / stretch steps are optional.\n")
L.append("| Phase | Step | What | Tools | Output | WPs | Tier |")
L.append("|---|---|---|---|---|---|---|")
for st in D["pipeline"]:
    L.append(f"| {st['phase']} | {st['step']} | {st['what']} | {st['tool']} | {st['out']} | {', '.join(st['wps'])} | {st['tier']} |")
L.append("\n## Two routes: Real2Sim agent (fallback) or VLA + RL (main)\n")
R = D["routes"]
L.append("| | " + R["A"]["name"] + " | " + R["B"]["name"] + " |")
L.append("|---|---|---|")
for k in ("trains", "strong", "weak"):
    L.append(f"| {k} | {R['A'][k]} | {R['B'][k]} |")
L.append(f"| packages | {', '.join(R['A']['wps'])} | {', '.join(R['B']['wps'])} |")
L.append(f"\nShared: {R['shared']}. {R['rule']} Route A follows ANTS (`~/alfredo/workspace/ANTS`): synthesizer, adversary, regression gate; no weights trained.")
L.append("\n## How we control the robot\n")
L.append("Control loop of the learned reach (top to bottom):\n")
for c in D["control"]["loop"]:
    L.append(f"1. **{c['name']}**: {c['detail']} ({c['rate']})")
L.append("\n| Mode | Owner | How | When |")
L.append("|---|---|---|---|")
for m in D["control"]["modes"]:
    L.append(f"| {m['mode']} | {m['who']} | {m['how']} | {m['when']} |")
L.append("")
for r in D["control"]["rules"]:
    L.append(f"- {r}")
L.append("")
L.append("## Work packages\n")
L.append("| WP | Name | Fills slot | Depends on | Hours | Risk | Needs |")
L.append("|---|---|---|---|---|---|---|")
for w in D["wps"]:
    L.append(f"| {w['id']} | {w['name']} | {', '.join(w['slots'])} | {', '.join(w['deps']) or '-'} | {w['hours']} | {w['risk']} | {w['needs']} |")
L.append("\nDetail per package (goal, output, Day 1 / Day 2 done, verification): `subtasks/`.\n")
L.append("## Tracks: combinations of work packages\n")
L.append("| Track | Packages | People | Risk | Pipeline score | reach / insert / verify / explain |")
L.append("|---|---|---|---|---|---|")
for t in D["tracks"]:
    c = t["config"]
    L.append(f"| **{t['id']} {t['name']}** | {' '.join(t['wps'])} | {t['people']} | {t['risk']} | {t['pipeline']} | {c['reach']} / {c['insert']} / {c['verify']} / {c['explain']} |")
L.append("")
for t in D["tracks"]:
    L.append(f"- **{t['id']}**: {t['pitch']}")
L.append("\nRecommendation: build **T0 first** (it is every track's fallback), aim for **T1**, and run P8/P9 (T2) only if a sixth")
L.append("pair of hands or spare time exists. T3 and T4 are pitch material unless T1 is green by Sunday 10:00.\n")
L.append("## Gates\n")
for g in D["gates"]:
    L.append(f"- **{g['when']}**: {g['what']}")
L.append("\n## Rules\n")
L.append("- Robot access only through P0's `cell_io` (wraps `cell_api`); someone at the e-stop for every new motion; STOP never gated.")
L.append("- Every attempt is logged with the same schema, whatever track ran it; that log is the A/B, the training data and the evidence.")
L.append("- Runs go to `_tasks/2026-12-12-c03-kitting/<topic>/part-N/runs/<run id>/` + `runs/RUNS.md` until a cable task folder exists.")
L.append("- Big files (datasets, checkpoints, videos) in `local-only/`.\n")
L.append("## Self-review\n")
L.append("- Open: who owns which package (names at the team meeting); whether the organisers' dataset has the wrist + context views GR00T needs;")
L.append("  whether a wrist camera must be mounted on cell 04 (config lists cam1 only).")
L.append("- Risk concentration: P3 (can the current residual see a latch?) and P6 (training time) decide T1; both start first.")
(PKG / "plan.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# ---------- subtasks ----------
sd = PKG / "subtasks"
sd.mkdir(exist_ok=True)
for f in sd.glob("*.md"):
    f.unlink()
for i, w in enumerate(D["wps"]):
    tr = [t["id"] for t in D["tracks"] if w["id"] in t["wps"]]
    S = [f"# {w['id']}: {w['name']}\n",
         f"Group: {w['group']}. Fills slot: {', '.join(SLOT[s]['name'] + ' (`' + s + '`)' for s in w['slots'])}. In tracks: {', '.join(tr)}.",
         f"Owner: _(name)_. Effort (hours): {w['hours']}. Risk: {w['risk']}. Plan: `../plan.md`, work package {w['id']}.\n",
         "## Goal\n", w["goal"] + "\n",
         "## Interface it must honour\n"]
    for s in w["slots"]:
        S.append(f"- `{SLOT[s]['sig']}`")
    S += ["\n## Scope\n", f"- Output: {w['out']}", f"- Needs: {w['needs']}",
          f"- Depends on: {', '.join(d + ' ' + WP[d]['name'] for d in w['deps']) or 'nothing: can start now'}",
          "\n## Out of scope\n",
          "- Any other slot's logic: call it through its signature or a stub.",
          "- Direct `cell_api` calls outside P0's wrapper.",
          "\n## Verification\n",
          f"- Day 1 (Sat 18:00): {w['day1']}",
          f"- Day 2 (Sun 12:00): {w['day2']}",
          "- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.\n"]
    (sd / sub_name(i, w)).write_text("\n".join(S), encoding="utf-8")

# ---------- status.md ----------
St = ["---", "state: open", "title: Cable insertion modular work packages and tracks", "started: 2026-12-12", "last_report: none", "---", "",
      "# Status", "", "- [ ] **T0** Team picks a track and names an owner per work package (meeting)",
      "- [ ] **T1** Interfaces frozen: slot signatures, AttemptLog schema, track.yaml format (Sat 14:00)"]
for i, w in enumerate(D["wps"]):
    St.append(f"- [ ] **{w['id']}** {w['name']}: {w['day1']} (`subtasks/{sub_name(i, w)}`)")
(PKG / "status.md").write_text("\n".join(St) + "\n", encoding="utf-8")
print("generated", len(D["wps"]), "subtasks")
