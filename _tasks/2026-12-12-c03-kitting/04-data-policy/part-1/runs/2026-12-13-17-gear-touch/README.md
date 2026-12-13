# 2026-12-13-17-gear-touch

Goal: find why the fingertips stood >= 10 mm higher than modelled at G3 stage B (run 16), with NO motion: ruler
readings at the gripper (pointing straight down), the gear as a height gauge, and the new cam1 calibration + a ChArUco
on the table. Cell: UFactory_850_3, 2026-12-13 07:20-07:45 CET, arm ready and still (after two accidental e-stops
and recover(): it settled to TCP (0.5615, -0.1669, -0.0140), tool tilt 1.4 deg). An 8 mm touch step was dry-run and
REFUSED by the driver: the twin's jaws (ForceSensor finger parts) reach 5.7 mm below the 172 mm TCP and hit its table.

| reading (user, ruler on the white table) | real | model (TCP 0.172, table -24) | real - model |
|---|---|---|---|
| g, lowest fingertip | 30 mm | 10.0 | +20 |
| H, "flange face" (hard to see) | 196 mm | 182.0 | +14 |
| B, grey gripper body's flat underside | 103.5 mm | 95.5 | +8 |
| fingers below the body, B - g (same ruler: zero offset cancels) | 73.5 mm | 85.5 | -12 |
Gear check: the fingertip ends are CLEARLY ABOVE the gear's top face (15 mm, caliper); model: 5 mm below. => g is right.
Table: new cam1 calibration (~/Downloads/overhead_camera_calibration.json, 05:39) + the paper ChArUco (5x7, printed at
94.2 %: 141 / 198 mm -> 28.25 mm squares) flat on the white table: board face z -21.2 mm (-17.7..-23.7 for +-0.5 mm on
the spans, +-4 mm calibration) vs the ruler's -24: table height CONFIRMED.

Result: the fingertip ends are ~160 mm from the flange (86.5 mm flange->body, ruler 2026-12-12, + 73.5 mm), not the
172 mm of cells/UFactory_850_3/tool.yaml ("2026-12-11: TCP z by ruler, flange face to the fingertips' ends, closed").
That is 12 of the 20 mm. The other +8 mm (arm higher than modelled, B) is not settled: the wrist camera (rigid to the
flange) saw the table at the model height within +-3 mm (runs 15/16), cam1 puts the table ~3 mm higher than the ruler.
Consequences (PROPOSED, team decision): TCP 0.160 m in the planner/twin; the hand-eye T_tcp_cam (BB) and cam1's
tool_from_board are expressed with the 172 mm TCP: re-express them (camera fixed to the flange: shift by 12 mm along
tool z), do not just change the number. At the SC 45 deg approach a 12 mm shorter TCP leaves the jaws 12 mm short of
the grip line along the axis. Ask the organisers whether the fingers changed since 2026-12-11.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-17-gear-touch/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
