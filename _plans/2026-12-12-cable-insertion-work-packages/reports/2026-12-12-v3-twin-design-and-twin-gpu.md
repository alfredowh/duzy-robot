# Report 2026-12-12: v3 real2sim twin design, pitch one-pager, twin-gpu

## Done

- Research (3 agents) and design: `_analysis/2026-12-12-real2sim-v3-brainstorm/`; KIT-ADR-006 (PROPOSED, alfredo agreed
  each point); docs/PLAN.md v2 + v3 (proposed); P15 (demo UI), P16 (twin + monitor, incl. physics calibration step),
  P17 (on-demand GPU); the day-2 plan with fallbacks (plan.md, last section).
- Pitch one-pager: `docs/pitch/v3-twin-onepager.html`, published as a private artifact.
- `code/twin_gpu/` (P17): live test on Brev 19:03-19:15, ~USD 0.30. `up` 43 s, `down` < 1 min. Fixed: watchdog never
  started (pgrep self-match), Brev's shared SSH master kept forwards alive. Found: an OS shutdown leaves the instance
  UNHEALTHY in Brev (likely still billing) -> the watchdog now only warns; `down` and the budget cap are the guards.

## Open

- Nothing of the twin runs yet: `scene.usda` never opened in Isaac Sim; SimCell, monitor, UI not started.
- What an UNHEALTHY Brev instance bills: check once in the Brev console.
- The team confirms v2/v3 (KIT-ADR-006 stays PROPOSED until then).
