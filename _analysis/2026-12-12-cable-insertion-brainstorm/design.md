# Cable insertion: idea brainstorm (round 2)

Date: 2026-12-12. Status: brainstorm, nothing decided. Builds on the deck `docs/deck/cable-insertion-reach-and-click.pptx`
(source `docs/deck/build_cable_deck.js`), whose core concept stands: **learn the reach, engineer the click**.

This round adds ideas the deck does not have, and checks every idea against the hardware we actually have on
cell 04 (UFactory_850_3, `configs/cell.yaml`): **no F/T sensor**, joint current at 125 Hz, joint servo only
(0.5 rad/s cap, ~0.1 s lag, own IK), WSG 50 gripper (width only, its force reading is not grip force),
one top-view RGB camera at ~15 fps, no wrist camera, no depth.

Tag per idea: **[04]** works on our cell as is · **[FT]** needs an F/T sensor or impedance mode · **[ask]** needs the organisers' OK.

## 0. Facts added 2026-12-12 11:12 (user), they override what follows

- **Board fixed.** Teach the socket pose once by jogging; the UFactory 850 repeats to ±0.02 mm. No socket
  localisation on Day 1; the board fiducial is not needed.
- **Connector tolerance ~1 mm.** Generous: a taught pose + compliant fingertips + straight push is the Day 1
  try; spiral search is the fallback. Camera + hand-eye error (~1 mm) is as big as the whole tolerance, so the
  socket pose is taught, never measured.
- **Day 1: plug at a fixed start pose. Stretch: the plug is moved.** The only error left on Day 1 is how the
  plug sits in the fingers, so **grasp repeatability is the main risk**: cradle regrasp and a wrist-camera grasp
  check. Plug localisation (context camera) is the stretch.
- **Two cameras: wrist + context.** Wrist-camera grasp check and relative alignment come back; the mirror idea
  (section 2) is dropped. Cell 04's config still lists only cam1 (top view): a wrist camera has to be mounted.
- **No F/T sensor, but an estimated wrench.** The WSG 50-110 has no F/T (only the DV finger option measures grip
  force). Correction 11:20: cell_api's state() does give the 850 controller's **estimated joint torques** (`effort`)
  and an **estimated TCP wrench** (`extras.estimated_tcp_wrench_0..5`), both from motor currents (organisers' gateway
  source, `robot_sdk/ufactory/report.py`); `wrench` itself is NaN and the estimate's frame is not documented yet. Use
  the estimate, not a raw current residual, as the first contact signal (section 4); test 1 checks its noise on a scale.
  UR5e / UR12e cells stream a *measured* wrench from the wrist F/T.
- Test 4 in section 8 becomes: **grasp repeatability** over 20 grasps, measured with the wrist camera.

## 1. Where the deck's concept breaks on our cell

| Deck assumes | Cell 04 | Consequence |
|---|---|---|
| Wrist F/T: the click is a force peak then a drop | Joint currents only | Contact and click have to be inferred from current residuals, or from a sensor we add (sections 4, 5) |
| Impedance mode or guarded steps | Laggy joint servo | Compliance must be **passive** (section 3) |
| Wrist camera aligns to < 0.5 mm | Top camera only | Alignment must be **relative** or **mechanical** (sections 2, 3) |

## 2. Alignment: getting within the chamfer without a wrist camera

- **Relative visual alignment [04].** Detect the plug tip *and* the socket in the same top-camera image at a
  hover pose and close the loop on their pixel difference. Errors that both share (hand-eye calibration, robot
  absolute accuracy) cancel out; only the relative error is left. This is the biggest single gain available to us.
- **A mirror for a side view [04].** A small mirror at 45° beside the socket gives cam1 a side view of the
  plug-to-socket height and tilt in the same frame. Costs a few francs and is easy to explain to a judge.
- **In-hand pose normalisation station [04].** Drop the connector into a printed cradle (V-shaped and
  chamfered), then regrasp: the connector's pose in the hand becomes known and repeatable, without a wrist camera.
  Alternatively, push the held connector against a fixed corner to square it in the fingers.
- **Tilted approach [04].** Lead in at 10–15°, catch the socket's edge with the plug's leading edge, then rotate
  upright. Tolerates more lateral error than a straight descent; the standard trick for tight fits.

## 3. Compliance without impedance mode

- **Printed remote-centre-compliance (RCC) fingertips [04].** Make the deck's "flexure" concrete: a printed
  compliant stage whose centre of compliance sits at the plug face, so a lateral contact force turns into a
  lateral correction rather than jamming at an angle. Print 2–3 stiffnesses and pick one by test.
- **Floating socket fixture [ask].** If we may mount the board, put the socket on a spring-centred float plate.
  The compliance then sits in the fixture, not the robot. Common in industry, but may count as changing the task.
- **Low grip force as a fuse [04].** Hold the connector at the WSG 50's minimum useful force (~10 N) so that a
  jam makes it slip in the fingers before the pins bend. Width before and after tells us it slipped.
- **Wiggle instead of spiral [04].** A small oscillation of the last wrist joint (±2–3°) is a single-joint
  servo command, which suits our joint-only, laggy servo better than a Cartesian spiral.

## 4. Sensing contact and force on a cell without F/T

- **Joint-current residual [04].** Record currents in free air on the same insertion path and speed; during the
  insert, residual = measured − free-air reference. Without a full dynamics model this is a usable contact
  signal. Expect noise; the latch click may sit below it. **Test this first** (section 8).
- **A kitchen scale as force ground truth [04].** Put a cheap digital scale under the board (or under a test
  block) and press with the robot at known steps: this calibrates current residual into newtons and sets our force cap.
- **Vision-measured flexure deflection [04].** An ArUco tag on the compliant fingertip stage: cam1 sees how
  far it deflects, and that times the printed stiffness gives force. A cheap force sensor at 15 Hz, good enough
  for slow, quasi-static insertion.
- **Step, settle, read [04].** Because the servo lags ~0.1 s, move in 0.3–0.5 mm steps and read the residual
  after each step settles, instead of trying to react mid-motion.

## 5. Knowing it is in (success detection)

- **Listen for the click [04].** A USB or contact microphone near the socket: latching connectors make a sharp,
  audible click. An onset detector on audio needs no robot sensing at all, and judges can hear it too.
- **Coloured insertion band [04].** A ring of coloured tape on the plug at the exact full-insertion depth: if any
  colour is still visible to cam1 (or in the mirror), the plug is not seated. Simple, visual and explainable.
- **Electrical continuity [ask].** If the connector is a real electrical one, a continuity LED or a GPIO on the
  board gives ground-truth success. This is also a free label for every attempt (section 6).
- **Pull test [04].** Kept from the deck: retract 1 mm with the gripper closed. If the plug comes along
  (cam1, or the current residual rises), it is not latched.
- **Depth check [04].** Kept from the deck: tool Z within ±0.5 mm of the nominal seated depth.

## 6. Data and learning (the NVIDIA part)

- **Self-resetting data loop [04].** Insertion is reversible: insert, verify, unplug, re-randomise the start
  offset, repeat. The robot collects its own labelled attempts without a teleoperator. This is the enabler for
  every learned piece below. Safety: someone at the e-stop for the first cycles of each new motion pattern
  (rule 01); after that only parameter changes, still with someone at the e-stop.
- **Auto-labels [04].** Each attempt is labelled by audio click + band + pull test (+ continuity if allowed).
  No human labelling.
- **Success/jam classifier on current traces [04].** Small 1D-CNN or gradient-boosted model on the residual
  window: "seated / jammed / still searching". This replaces hand-tuned thresholds once there are ~100 attempts.
- **Learned offset from the hover image [04].** Regress the remaining (dx, dy, dyaw) from the top camera
  (+ mirror) image at hover; trained on the loop's logs, where the offset that finally succeeded is known.
- **GR00T for the reach, scripted contact [04/FT].** As in the deck: GR00T N1.7 fine-tuned on the organisers'
  dataset up to 5 mm above, our insert primitive from there.
- **Isaac Lab Factory/FORGE to tune the RCC [04].** Use sim to sweep fingertip stiffness and search
  parameters before printing, not to train an end-to-end policy.
- **Residual RL on the search [FT, stretch].** HIL-SERL-style correction on top of the wiggle or spiral, trained
  on the self-resetting loop. Realistic only with a usable force signal.

## 7. Demo and pitch ideas

- **Show the sensing as it happens.** The UI plots current residual, audio waveform and band visibility, and
  marks contact, search and click as they happen. Judges see *why* it decided "done".
- **"No F/T sensor, still force-aware."** A strong pitch line for us: a sub-millimetre insert on a cell with
  only joint currents, a top camera, printed compliance and a microphone. Cheap and transferable to any cell.
- **Judge disturbance.** The judge moves the board; relative visual alignment re-locates without recalibration.
- **A/B on the same start offsets.** Straight push vs RCC fingertips vs RCC + search, measured success rate.

## 8. Cheapest-first actions (all on cell 04, no new motion types beyond slow descents)

1. **Current-residual test (1 h).** Slow descent onto a block on a kitchen scale at 3–4 force levels; log
   `/robot/state` currents. Answers: can we see 5 N? 10 N? This decides sections 4 and 6.
2. **Microphone click test (15 min, no robot).** Plug a real connector by hand next to a laptop microphone.
3. **Print RCC fingertips for the WSG 50 (print time ~2 h, in parallel).**
4. **Relative-alignment accuracy (1 h).** Plug and socket both in view of cam1 at hover; measure the pixel → mm
   residual vs a ruler.
5. Only then: the self-resetting loop.

## 9. Open questions

- Is the cable insertion work for our cell 04 (stretch on top of C03), or for a real C02 cable cell
  (then the [FT] ideas reopen and section 1 does not apply)?
- Which connector? Its type, tolerance and latch force decide whether current residual is enough.
- May we mount things on the board or table (mirror, scale, float plate, continuity wire)?
- Does the organisers' dataset include audio or only F/T + images?
