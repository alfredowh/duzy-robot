# P16: v3 real2sim twin and disagreement monitor

Group: Sim. Owner: alfredo (twin + monitor, 2026-12-12), Michael (sim setup). Effort (hours): 8-12.
Risk: High. Decision: KIT-ADR-006 (PROPOSED). Design: `_analysis/2026-12-12-real2sim-v3-brainstorm/design.md`.

## Goal

Pitch + partial prototype: an Isaac Sim twin of cell 04 kept in sync (every object as a prim), each motion rehearsed
in sim and replayed on the real arm with the same servo batches, a monitor that stops or resyncs on disagreement.
v2 stays the demo that must work.

## Steps (order = priority)

1. Open `scene.usda` in Isaac Sim 6.0.0; Play; the arm holds still.
2. Null run at the cell (someone at the e-stop): 60 s static + the planned free-space path 3x. Fit lag; noise; calib bias.
3. SimCell: fork `tools/check_api/fake.py`'s FakeCell, Isaac Sim UF850 arm, sim clock (~3-5 h).
4. Prim-update benchmark (1/5/10/20 prims per tick, batched pose writes, deadbands) -> the per-object updater.
5. L0 monitor + ghost arm; then L1 render-and-compare.
   L0 moves to the cell's Jetson (small plain-Python watchdog, organisers allow it) only if the null run shows Wi-Fi
   RTT p99 > ~50 ms or a dropout > ~200 ms.
6. `PoseEstimate` interface agreed with Kosma (v2) -> v4.
7. Physics calibration after the first sim -> real run, only for the gaps the run shows: arm tracking fit, static-pose
   effort fit (someone at the e-stop), object mass / size / friction by hand (scale, calipers, tilt test), pull-out force;
   design section 12. Automatic fit (CMA-ES, later Newton) after the pitch.

## Out of scope

- Simulating the cable. Lockstep and sim-runs-ahead mirror modes (roadmap). Anything heavy on the cell's Jetson.

## Verification

- A rehearsed free-space move replays on the real arm; the ghost tracks the plan within the null-run band.
- A moved object (by hand, arm stopped) is seen and its prim updated; a forced disagreement stops the arm.
