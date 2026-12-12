# v3 one-pager and twin console mock-up: review loop

Scope: `docs/pitch/v3-twin-onepager.html` (WP 9 pitch one-pager; its hero is a mock-up of the WP 8 / P15 demo UI).
Published: https://claude.ai/artifact/NMTwshqeAptE1M9uK3cNBD (private to alfredo until shared).
Method: 4 review rounds. Each round, 4 independent reviewers saw only the page and screenshots at 1440 / 720 / 400 px:
UI/UX, art director, robot engineer (checked against design.md, KIT-ADR-005/006), cell operator (traced the STOP code).
Written 2026-12-12 by Claude for alfredo.

## Scores (1-10)

| Round | UI/UX | Art | Robot engineer | Operator | Mean |
|---|---|---|---|---|---|
| 1 | 6 | 6 | 6.5 | 5 | 5.9 |
| 2 | 7.5 | 6.5 | 7 | 7 | 7.0 |
| 3 | 8 | 7 | 8 | 8 | 7.75 |
| 4 | 8.4 | 7.5 | 9 | 8 | 8.2 |

Stopped after round 4: the gain per round dropped below 0.5 points, and the last findings were defects, not taste.
They are fixed (doubled timeline label, the twin drew a cable that is not simulated, the MegaPose depth claim, STOP on
pointer press instead of release, Space handling after resume).

## What changed, and why

- The console mock-up is the hero picture: real view, twin view, plan timeline, prims table, sync state, L0 / L1, events.
- **STOP** (rule 01): first in the rail and sticky on desktop, docked to the bottom of the console on narrow screens,
  fires on press; Esc always stops and Space stops unless a text field or the cell-clear checkbox has focus. A second
  STOP aborts a resume hold or countdown.
- **Resume is the guarded action**: "cell clear, someone at the e-stop" checkbox + 1.5 s hold, then RESYNCING
  (sync, re-rehearse from the real pose, 3-2-1) before the arm moves.
- **cam1 is drawn as the fixed top view** (KIT-ADR-005), with the twin's silhouette at the lag-shifted rehearsal pose:
  a picture of the L1 render-and-compare check. The side view is the Isaac Sim render: blue plan + white ghost of the
  measured joints (the L0 check). Lag drawn x5 and labelled so.
- **Numbers kept inside cam1's resolution** (~0.7 mm/px): taskboard delta in px, edge distance in px, pose residual
  <= 2 mm, resync offset 2.0 mm. All marked as sample data; bands are starting guesses until the null run.
- **Jam demo** follows design.md: the TCP stalls while the plan moves on, joint error / effort rise, and L0 stops.
- **L0 placement**: the page puts L0 on the Jetson, following the null-run fact in NOTES (2026-12-12 20:05: laptop-side
  state() p50 75 ms, a stop check reaches only 5-13 Hz).

## Follow-ups

- KIT-ADR-006 point 8 still says "L0 on the Jetson only if the null run shows it matters". The null run now says it
  does. Updating the ADR is alfredo's / the team's call.
- Replace the sample numbers with the null-run values (lag, noise bands) once they are fitted.
- Verdict: GO for the pitch as a concept page; the console is a mock-up, not the P15 UI itself.
