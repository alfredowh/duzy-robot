# C02 vision servo: stack and status (concept)

One-page overview of the Challenge C02 system on cell 04, for the team and the judges.

- Page: `docs/c02-stack/index.html` (open locally in a browser)
- Shared view: https://claude.ai/artifact/SjPSf6x1PPntReNtqazUH6 (private to the owner until shared)

## Concept
A UFactory 850 pulls an SFP plug from its holder and inserts it into Port A. One adaptive vision loop
(look on the holder / port region of interest, analytic camera-to-robot Jacobian, correct, decide per
operation, learn the offset) drives either the real cell (cell_api gateway on the Jetson) or the
NVIDIA Isaac Sim twin on Brev (same code, `VISION_BACKEND=sim`). Cosmos Reason gives a second opinion
at checkpoints; Replicator and Cosmos Transfer make training data; GR00T N1.6 is prepared for a
learned policy. Safety fails closed before contact: workspace guard, swept-path check, board-reference
gate, jam watch on joint currents, pedal STOP.

## Status (2026-12-13)
- Real arm: camera-corrected grasp 0.03-0.37 mm; straight put-back upright 4 of 6.
- Isaac Sim (today's layout): full motion clean - holder look 0.01 mm, port aim 0.03 mm, insert 22.0 / 21.8 mm, plug left in the port.
- Next: first real-arm run on the new layout (owner at the pedal), Port A insert on the arm.
