# synth - synthetic training data for cell 04 from Isaac Sim Replicator (KIT-ADR-008 amendment 2)

Labelled images of the plug, the ports and the board for the C2 detector (YOLOX / RT-DETR, Apache-2.0 / MIT code, not Ultralytics) and
cam2 crops with offset labels for the C1 regressor. The generator runs on a Brev GPU instance inside the Isaac Sim container; everything
that does not need Isaac Sim (config, camera math, planning, label conversion) is pure Python and tested here.

| File | What |
|---|---|
| `scene_config.yaml` | objects (asset, dimensions, guessed or CAD, keypoints), cameras, look poses, randomisation ranges |
| `synth_core.py` | pure python: config, intrinsics scaling, rational-distortion projection, frame planning, C1 labels, distractors, cable |
| `replicator_cell04.py` | the Isaac Sim script (`--dry-run` prints the plan without omni) |
| `to_coco.py` | `coco` (detection + keypoints json), `c1` (labels.jsonl dataset), `merge` (synthetic + real) |
| `overlay_check.py` | draws the world model over a REAL still (offline, usd-core + cv2): measures the label error against the real cell |
| `test_synth.py` | 27 tests, no Isaac Sim needed |

## What the scene is

Base = Michal's `cable_cell.usda` (`local-only/team-repo/cable-sim`, the same file `code/sim/world/write_usd_layer.py` sublayers): board, NIC card
with the SFP cage, blue SC adapter, both cable-end holders, both plugs, table, UF850 and WSG50. On top of it the generator:

- moves the SFP holder and the parked plug from Michal's position to the REAL one (`holder_sfp`, `sfp_grip_parked` of `cell04_world.yaml`; 16 mm and 43 mm);
- hides his static cable (routed for his holder position) and draws its own orange cable from the plug's rear end;
- per frame: board shift +-30 mm / +-10 deg (probability 0.7; the whole board with holders, ports and the parked plugs moves), plug in the holder or held in the
  gripper (the held pose is the `grasp1` grasp: `inv(T_board_tcp_grasp1) * parked plug`; at `lin_at_port2` the tip then stands 21 mm in front of the port A mouth, a
  test checks 10..40 mm), light (dome, key, a warm rect light above the cell, colour temperature), table colour / roughness, board plate, 2..6 tape strips,
  1..4 distractors (laptop box, tape roll, cardboard, paper) kept off the shifted board and on the table, cam1 white-balance gain (the yellow cast of the real cam1);
- cam1 is fixed (calibrated pose, nominal intrinsics, 4 mm / 0.4 deg jitter because it was moved), cam2 sits on the TCP through the hand-eye
  (`T_tcp_cam = inv(tcp_offset 0.174 m) * T_flange_cam`, 1.5 mm / 0.3 deg jitter). TCP = the taught `tcp_pose` (approach1, lin_at_port2) displaced by +-10 mm in
  x, y, z, +-8 deg yaw and (for half of the frames) +-2 deg tilt, in the tool frame, from the board-relative taught pose;
- the arm and the WSG50 follow: link6 meets the exact flange, the upper arm uses the joints of the look pose (no IK).

Poses are not typed anywhere: they come from `cell04_world.yaml`, `configs/calibration/cell04_cameras.yaml` and `programs/pullplace-reference/key_poses.json`.

## What is written (`--out DIR`)

```
DIR/meta.json                  categories + keypoint names, camera K / D / valid radius, seed, the list of unverified API calls
DIR/frames/NNNNNN.json         one file per frame: spec, meta, cameras.<cam>.annotations
DIR/cam1/NNNNNN.png            960x600  (cam1 white-balance gain applied; the REAL cam1 frames are 1920x1200: set render.cam1.size to [1920, 1200] to match, at about twice the cam1 render cost)
DIR/cam2/NNNNNN.png            1024x768
DIR/cam1_inst/, cam2_inst/     instance segmentation, uint16 png (ids -> categories in the annotator info; the frame json holds the final labels)
```
`frames/NNNNNN.json`: `meta.tcp_pose` (sampled TCP, base frame), `meta.taught_nominal_tcp`, `meta.taught_retargeted_tcp` (taught pose moved with the shifted board),
`meta.offset_cmd` (what was applied), `meta.label` = `{dx_mm, dy_mm, dz_mm, dyaw_deg}` the C1 regression label, `meta.joints_look_pose_nominal` (joints of the LOOK POSE, used only to pose the upper arm; they are NOT the joints of the sampled TCP and must not be used as a label for ACT / GR00T), `meta.gripper_width_m` (0.012 m while the plug is held),
`meta.T_board_cam1`, `meta.T_board_cam2`, `meta.board_shift`, and per camera `annotations`: category, `bbox_xyxy`, `bbox_source` (`replicator` = tight box from the renderer,
`analytic` = projected 3D box), `occlusion`, `keypoints` (x, y, v: 2 visible, 1 occluded by the robot / plug / holder, 0 outside), `outside_valid_lens`.

Sign convention of the C1 label = `code/vision/c1/geometry.py`: `label = correction(cur, taught')`, the tool-frame move that brings the arm BACK; `displace(cur, label) == taught'`
(tested). With a board shift the taught pose follows the board (`taught'`), because that is what a detected board would retarget; `meta.label_vs_nominal_taught` keeps the
label against the unshifted pose.

Categories and keypoints (COCO ids in this order): `sfp_plug` (tip, tab_end), `sc_plug` (tip), `plug_holder`, `port_a` (4 mouth corners), `port_b` (4 mouth corners), `board` (4 top corners).

## Objects, dimensions, what is guessed

CAD exists in the team repo (`cable-sim/Challenge_2_Cable_insertion/`, STL + GLB, listed in `scene_config.yaml`) and is used; nothing in `code/cad/` is a plug or a port
(only gripper finger pads). Mismatch with the brief: the board is **212.5 x 250 x 12 mm** in the CAD, in the cam1 PnP fit and in the images, not 300 x 400 mm; the SFP module
is 14.8 x 56.4 x 12.2 mm as a CAD bounding box (with the pull tab), 56 x 13.4 x 8.5 mm is the module body.

| Guessed (marked `guessed` in the yaml) | Value |
|---|---|
| Port A cage opening, depth | 13.4 x 8.5 mm (standard SFP module size), 15 mm depth; which side is the long one |
| Port A and B mouth-corner keypoints | from the above; port B from Michal's collision walls (22.1 x 9.25 mm) |
| SFP `tab_end` keypoint | 32.5 mm from the centre, from Michal's latch proxy |
| Distractors | laptop box 300-360 x 200-260 x 15-28, tape roll, cardboard, paper: sizes and colours |
| Cable radius, length | 1.2-1.6 mm, 160-320 mm |
| Light intensities | matched to the real cam1 frames 2026-12-12 (section "Light, measured"); randomised +-30 % around the matched values |

## Cameras and what is approximated

- cam2 intrinsics are the calibrated 2048x1536 set scaled by 0.5 to 1024x768 with `c' = (c + 0.5) s - 0.5`; this reproduces the 1024x768 set in `cell04_world.yaml` to 0.0005 px
  (tested). The aspect ratio is asserted. cam1: 1920x1200 -> 960x600 (nominal 8 mm lens, no distortion).
- cam2 lens: the renderer's native **OpenCV pinhole model** (`OmniLensDistortionOpenCvPinholeAPI`) with the calibrated 14-term rational coefficients (k1 k2 p1 p2 k3 k4 k5 k6, s=0). It is
  not a true fisheye. The calibration also solved an OpenCV FISHEYE model with the same quality (rms 0.8874 px against 0.8866 px for rational) but stored only its rms,
  not its coefficients (`other_model.fisheye`); the renderer supports `OmniLensDistortionOpenCvFisheyeAPI` natively and that model has no fold, so re-running `solve.py` with the
  fisheye result saved is the fix for the corner problem below. Not done here.
  `--allow-pinhole-fallback` renders an undistorted cam2 if the schema cannot be applied (labels then use D = 0, recorded as `lens_rendered`).
- **The rational model folds at a half-angle of 75 deg = radius 529 px of 768.** Image corners (640 px) are outside the calibrated domain: they are not rendered correctly, and the real
  corners (fisheye vignette) differ. Objects whose centre is beyond 529 px get `outside_valid_lens` and `to_coco.py` drops them (`--keep-outside-valid` keeps them). Plugs and ports sit near the
  centre at both look poses.
- Labels: keypoints are projected by `synth_core.project` (identical to `cv2.projectPoints`, tested); boxes of plugs, holders and port B come from the renderer; port A and the board have
  no part-level mesh to label and use the projected 3D box. Whether the renderer's boxes and masks follow the lens distortion is not verified.
- The gripper and the arm are the NVIDIA / Michal model, not the real Schunk plate seen in the lower half of cam2 (C1 masks that half). The held plug is drawn without the fingers' squeeze.

## Dry run (no Isaac Sim, no GPU)

```
python3 replicator_cell04.py --dry-run --config scene_config.yaml --frames 1000      # needs numpy, scipy, pyyaml
```
Output of 2026-12-12 (paths shortened):

```
== cell04 synthetic data: DRY RUN (no Isaac Sim imported) ==
config      : <TASK-realization>/code/vision/synth/scene_config.yaml
world model : <TASK-realization>/code/sim/world/cell04_world.yaml
calibration : <TASK-realization>/configs/calibration/cell04_cameras.yaml (solved 2026-12-12T20:44:17)
cable-sim   : <main>/TASK-realization/local-only/team-repo/cable-sim

-- objects (dims in mm; GUESSED = an assumption, not a measurement)
  sfp_plug    cat=sfp_plug    dims=[14.8, 56.4, 12.2] CAD  bbox=replicator keypoints=['tip', 'tab_end'] guessed_kp=['tab_end'] cad=present  prim=/World/Station/Baseplate/ParkedSFP/Geometry/SFP_module_connector
  sc_plug     cat=sc_plug     dims=[57.4, 25.0, 10.1] CAD  bbox=replicator keypoints=['tip'] guessed_kp=[] cad=present  prim=/World/Station/Baseplate/ParkedSC/Geometry/SC_plug_connector
  plug_holder cat=plug_holder dims=[51.0, 30.0, 33.0] CAD  bbox=replicator keypoints=[] guessed_kp=[] cad=present  prim=/World/Station/Baseplate/SFPPark
  port_a      cat=port_a      dims=[13.4, 8.5, 15.0] GUESSED  bbox=analytic   keypoints=['mouth_tl', 'mouth_tr', 'mouth_br', 'mouth_bl'] guessed_kp=['mouth_tl', 'mouth_tr', 'mouth_br', 'mouth_bl'] cad=present  prim=/World/Station/Baseplate/PortA_NIC/SFPSocketMouth
  port_b      cat=port_b      dims=[46.5, 27.4, 14.5] CAD  bbox=replicator keypoints=['mouth_tl', 'mouth_tr', 'mouth_br', 'mouth_bl'] guessed_kp=['mouth_tl', 'mouth_tr', 'mouth_br', 'mouth_bl'] cad=present  prim=/World/Station/Baseplate/PortB_SC/SC_port
  board       cat=board       dims=[212.5, 250.0, 12.0] CAD  bbox=analytic   keypoints=['corner_0', 'corner_1', 'corner_2', 'corner_3'] guessed_kp=[] cad=present  prim=/World/Station/Baseplate/taskboard_3_rail_version

-- cameras (intrinsics scaled to the render size; aspect ratio asserted)
  cam1: source 1920x1200 -> render 960x600 (aspect 1.6000 = 1.6000, ok)  model=pinhole
     fx=682.594 fy=682.594 cx=479.750 cy=299.750   D[:8]=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  cam2: source 2048x1536 -> render 1024x768 (aspect 1.3333 = 1.3333, ok)  model=rational
     fx=427.099 fy=426.716 cx=511.830 cy=382.205   D[:8]=[2.66162, 0.52974, -0.00082, 0.0002, -0.00282, 3.00865, 1.31256, 0.03842]
     cam2 vs the 1024x768 set in cell04_world.yaml: max abs diff 0.0005 px
     cam2 rational model: folds at half-angle 75.0 deg; valid radius 529 px (image corner at 640 px) -> corners covered: False; horizontal edge half-angle 70.2 deg

-- plan: 1000 frames, seed 1; first 5 cam2 poses (board frame, mm) and distance to the board
  #0 lin_at_port2 pre_insert plug=gripper cam2 xyz=( +109.9,   -9.1, +258.6)  dist_to_board_centre= 269.5  height_above_table= 258.6
       offset dxyz=(+9.0,-3.8,-1.5) mm yaw +5.2 roll +0.0 pitch +0.0 deg  | C1 label (dx,dy,dz,dyaw)=(-8.6,+4.6,+1.5,-5.2) tilt 0.00  | board shift (+3,-28) mm +5.1 deg  distractors=2 tape=3
  #1 approach1    grasp      plug=holder  cam2 xyz=(  -25.6,  -57.4, +208.1)  dist_to_board_centre= 206.0  height_above_table= 208.1
       offset dxyz=(-6.9,+6.1,-9.6) mm yaw -6.8 roll -0.3 pitch +1.8 deg  | C1 label (dx,dy,dz,dyaw)=(+7.2,-5.3,+9.8,+6.8) tilt 1.83  | board shift (+0,+0) mm +0.0 deg  distractors=4 tape=4
  #2 approach1    grasp      plug=holder  cam2 xyz=(  -30.7,  -58.4, +207.0)  dist_to_board_centre= 205.9  height_above_table= 207.0
       offset dxyz=(-4.5,+6.4,-9.0) mm yaw -6.5 roll +0.0 pitch +0.0 deg  | C1 label (dx,dy,dz,dyaw)=(+5.2,-5.9,+9.0,+6.5) tilt 0.00  | board shift (+0,+0) mm +0.0 deg  distractors=2 tape=2
  #3 approach1    grasp      plug=holder  cam2 xyz=(  -20.6,  -77.6, +206.8)  dist_to_board_centre= 205.8  height_above_table= 206.8
       offset dxyz=(+8.2,+6.7,-8.1) mm yaw +0.0 roll +0.0 pitch +0.0 deg  | C1 label (dx,dy,dz,dyaw)=(-8.2,-6.7,+8.1,-0.0) tilt 0.00  | board shift (+6,-17) mm +5.9 deg  distractors=3 tape=4
  #4 approach1    grasp      plug=gripper cam2 xyz=(  -47.0,  -48.7, +189.3)  dist_to_board_centre= 188.9  height_above_table= 189.3
       offset dxyz=(+0.4,+6.7,+9.8) mm yaw -5.9 roll +0.0 pitch -2.0 deg  | C1 label (dx,dy,dz,dyaw)=(-0.1,-6.7,-9.8,+5.9) tilt 2.00  | board shift (-13,+7) mm +4.6 deg  distractors=3 tape=6

-- plan mix over 1000 frames: look poses {'lin_at_port2': 479, 'approach1': 521}, plug state {'gripper': 504, 'holder': 496}, board shifted 678, tilted 471
```

## Brev: run it

Needs a GPU with RT cores (L40S, A10G, RTX 6000 Ada, 4090); A100 / H100 have none and cannot render Isaac Sim. Disk 100 GB, Isaac Sim image about 20 GB. The person logs in
(`brev login`), nothing is stored here. The NGC API key (for `docker login nvcr.io`) is typed by the person, never written to a file. Brev command flags below are from the
existing C1 README (`brev ls`, `brev copy`, `brev shell`); instance creation is easiest in the Brev console (choose "L40S", a VM with Docker + NVIDIA container toolkit).

**Driver (measured 2026-12-12): use the 580 branch, NOT 595.** On the L40S instance with driver 595.91.07 Isaac Sim 5.1.0 reaches "app ready" and then segfaults at once in
`librtx.scenedb.plugin.so` (RTX renderer start) - the stock `hello_world.py` / a bare `SimulationApp` crash the same way, so it is the platform, not this script; kit flags
(`--/renderer/multiGpu/enabled=false`, material-db and eco-mode switches) did not help. The Isaac Sim 5.1 requirements page lists 580.65.06 as the tested Linux driver. Fix that worked, on the instance:
`sudo apt-get install -y --allow-downgrades nvidia-driver-580-server-open libnvidia-gl-580-server nvidia-utils-580-server nvidia-kernel-source-580-server-open nvidia-kernel-common-580-server`
(DKMS builds the module; then `sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia; sudo modprobe nvidia nvidia_uvm nvidia_drm` and
`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`; no reboot needed). Check with `nvidia-smi` (580.196.07) and
`docker run --rm --gpus all --entrypoint nvidia-smi nvcr.io/nvidia/isaac-sim:5.1.0 -L`. The first start after a driver change recompiles shaders (about 2 min with 9 busy cores).

```bash
# 0. the pack below is made from the MAIN checkout: do it after autosync has merged the commit that holds code/vision/synth (git log in the main checkout).
#    scene_config.yaml lists one absolute path of the main checkout in paths.cable_sim_candidates; on Brev the environment variable CABLE_SIM_DIR (set below) wins.
# 1. laptop: pack what the generator reads, keeping the TASK-realization layout (the paths in scene_config.yaml are relative to it)
cd <main checkout>/TASK-realization
tar czf /tmp/synth-in.tgz code/vision/synth code/vision/c1/geometry.py code/sim/world/world.py code/sim/world/write_usd_layer.py \
    code/sim/world/cell04_world.yaml configs/calibration/cell04_cameras.yaml programs/pullplace-reference/key_poses.json \
    local-only/team-repo/cable-sim                      # cable-sim is about 155 MB
brev ls                                                  # instance name
brev copy /tmp/synth-in.tgz <instance>:~/synth/

# 2. instance (brev shell <instance>)
cd ~/synth && tar xzf synth-in.tgz
docker login nvcr.io                                     # user $oauthtoken, password = NGC API key (typed by the person)
docker pull nvcr.io/nvidia/isaac-sim:5.1.0               # 5.1.0 is a tag that exists in the docs; the script assumes the 5.x API
mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,cache/kit,logs,config,data,pkg} ~/synth/out
sudo chown -R 1234:1234 ~/docker/isaac-sim ~/synth/out   # the container runs as uid 1234
docker run --rm --gpus all --network=host -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -u 1234:1234 \
    -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
    -v ~/synth:/work:rw -e CABLE_SIM_DIR=/work/local-only/team-repo/cable-sim \
    --entrypoint bash nvcr.io/nvidia/isaac-sim:5.1.0 -c \
    "/isaac-sim/python.sh -m pip install --user pyyaml scipy && \
     /isaac-sim/python.sh /work/code/vision/synth/replicator_cell04.py --config /work/code/vision/synth/scene_config.yaml \
        --frames 1000 --seed 1 --out /work/out/synth-v1 --resume 2>&1 | tee /work/out/synth-v1.log"
# first run: 5-10 min of shader compilation (cached in the mounted cache folders), then the frame lines "frame N (k/1000) x frames/s"
# stop with Ctrl-C; --resume continues, a frame is reproducible from (seed, index)
# 20-frame smoke test (this exact command, `~/synth/run_synth20.sh` on the instance): --frames 20 --seed 1 --out /work/out/synth-test20
#   measured 2026-12-12 (L40S, driver 580.196.07, shader cache warm): 20 frames, 2 cameras, rgb + bbox + instance mask + keypoints in 7.3 s = 2.7 frames/s
#   (cam1 960x600 + cam2 1024x768 per frame); the script ran unchanged, no code fix was needed.

# 3. copy back (laptop)
brev copy <instance>:~/synth/out/synth-v1 <main checkout>/TASK-realization/local-only/datasets/synth-v1
```
Run it detached under tmux on the instance (rule: long runs) and watch the log for `DONE-synth frames=`. Do a 20-frame run first (`--frames 20`), then look at
`cam2/*.png` with the boxes drawn (see "Look before you train").

Pip inside the container is an assumption: if `pip install --user` is refused, bake `pyyaml scipy` into a derived image (`FROM nvcr.io/nvidia/isaac-sim:5.1.0` + `RUN /isaac-sim/python.sh -m pip install pyyaml scipy`).
If Isaac Sim's python already has them, drop the pip step.

**Expected time per 1000 frames (ESTIMATE, not measured):** two render products (960x600 and 1024x768), 8 sub-frames, about 25 prim edits per frame and two PNG writes:
roughly 1.5 to 4 frames/s on an L40S, so 4 to 11 minutes per 1000 frames after the first-run shader compile; 5000 frames about 20 to 55 minutes. Disk about 1.5 MB per frame
(PNG, both cameras, instance masks) = 1.5 GB per 1000. Measure with the 20-frame run (the log prints frames/s) before planning more.

## Convert and mix

```bash
python3 to_coco.py coco --src out/synth-v1 --dst out/synth-v1/coco --camera cam2        # cam2_train.json, cam2_val.json (detection + keypoints)
python3 to_coco.py c1   --src out/synth-v1 --dst local-only/datasets --max-tilt 0.1     # c1-approach1-synth/, c1-lin_at_port2-synth/
```
- **C2 detector.** Train on synthetic + real: label the real cam2 / cam1 frames (the 2239 run frames are a start) in the same six categories, export COCO, then
  `to_coco.py merge real.json cam2_train.json --prefix a=real/ --prefix b=synth-v1/ --out mix.json` (set `file_name` roots accordingly). Plan: pre-train on synthetic only, fine-tune on the real
  frames with synthetic kept at about 3 : 1 to 1 : 1 by sampling, and judge only on REAL held-out frames. Keypoint names differ per category; set the keypoint head per category
  (YOLOX / RT-DETR need a keypoint head added or the keypoints dropped with `--no-keypoints` and `bbox` only).
- **C1.** The `c1-*-synth` folders have the format of `collect_c1.py` (`images/NNNN_cam2.jpg`, `labels.jsonl`, `meta.json`), so
  `train_c1.py --data c1-approach1-* c1-lin_at_port2-*` pools real and synthetic folders; only yaw-only frames are exported (the model predicts dx dy dz dyaw) and only the plug state the real
  collection has at that stage (grasp: plug in the holder, pre_insert: plug in the gripper; `--all-plug-states` keeps the rest). The `NNNN_cam1.jpg` files are at the render size of cam1 (see above). Note `meta.json` bounds
  are 10 mm / 8 deg for the synthetic folders (real: 6 / 3 / 5), and `scales_from` takes the maximum over the pooled folders, which widens the label normalisation. A model must still beat the
  "do nothing" baseline on REAL held-out frames before it is deployed.
- Every target from these models still passes `guard.py` (KIT-ADR-012).

## Light, measured (cam1 fix, 2026-12-12)

Why the first cam1 frames (`synth-test20`) were black with a yellow wedge: NOT the light. The upper arm is placed from the joints of the look
pose without IK, so link4 and link5 pass through the cam1 lens (their boxes contain its position at `lin_at_port2`): 82 % of the pixels were
arm surface 2 cm from the lens (instance segmentation: 475,331 of 576,000 pixels `/World/Cell/UF850`, `distance_to_camera` median 0.022 m).
The yellow wedge was the corner of Michal's table (it ends 155 mm past the board in +y, inside the cam1 view; beyond it nothing lit). Further
causes found on the way:
- fixed exposure (`/rtx/post/histogram/enabled` false, tonemap op 6, ISO 100): the tone mapper is not the problem and stays fixed, so
  intensities map 1:1 to pixel values between runs. The dome (`/World/Fill`, 320) and the key (`/World/Key`, 1800) of Michal's scene already
  light the table to about 225; the top rect light adds only about 15 % (the old 20000..90000 range barely mattered).
- Michal's `/World/Looks/Plate` reflects the lamps far too strongly (specular inputs cannot be lowered): a 0.05 albedo board rendered at pixel
  128..170 and, with independent per-channel albedo draws, mauve. Now an own specular-workflow material (`Scene._make_plate_material`) with
  `specularColor` 0..0.01 (0.06 already lifts the plate from 64 to 113) and one grey level per frame.
- no vignette: the real cam1 corners fall off to black. `cam1_vignette` multiplies the frame (smoothstep from r0 0.72, corner gain 0.08).

Fixes (all in `scene_config.yaml`, code in `replicator_cell04.py`):
- `robot.cam1_clearance_m: 0.15`: arm links 1..5 whose box is closer than that to the cam1 centre are hidden for the frame (link6, flange and gripper are exact and
  stay). Link 4 and 5 hidden at `lin_at_port2`; side effect: cam2 never sees those two links when they are hidden (cam2 looks down at the board, they are behind it).
- `table_extension_mm`: a slab flush with the table top covers the whole cam1 view (same material, so colour randomisation applies).
- lights randomised around the matched values: dome 320 +-30 %, key 1800 +-30 % with +-8 deg direction jitter, top light 40000 +-30 % at 1.15 +-0.1 m,
  colour temperature 6000 +-500 K (near white), cam1 post gain R 0.985 +-0.015, G 0.95 +-0.04, B 0.54 +-0.07 (the yellow cast of the real camera).

Check with `compare_real_synth.py` (numpy + Pillow; in the Isaac container `/isaac-sim/python.sh`):

```
python3 compare_real_synth.py --cam cam1 --real <real cam1 jpgs> --synth out/cam1/*.png --frames-dir out/frames --out side_by_side.png
```

Measured 2026-12-12 on 8 synthetic frames (seed 2, 960x600) against 2 real frames (repeat-pull-2234 / 2239 `r1_0_start` and `r2_0_start`, 1920x1200); medians over frames,
ROIs as fractions of the image (table: x 0.05..0.38, y 0.05..0.40; board: board bbox shrunk by 25 %):

| ROI | source | R | G | B | Y (Rec.601) | R/B |
|---|---|---|---|---|---|---|
| table | real | 229.6 | 221.9 | 133.0 | 214.1 | 1.74 |
| table | synthetic | 233.3 | 217.6 | 122.8 | 213.6 | 1.92 |
| board (Y p25 = plate level) | real | - | - | - | 49.3 | 2.02 |
| board (Y p25 = plate level) | synthetic | - | - | - | 54.3 | 1.84 |

Table luminance synthetic/real - 1 = -0.2 % (seed 1, 8 frames: +0.5 %; target +-15 %); the cast R/B follows the random B gain (seed 1: 1.73, seed 2: 1.92, real 1.74..1.88).
Board: black with visible holders, plugs and ports. cam2 (neutral, unchanged lights model): frame Y 142 synthetic against 124 real; the content differs (the real
cam2 sees more clipped table), R/B 1.02 both.

Not fixed here, seen in the side-by-side images: (1) `tape` strips render as opaque white (the `displayOpacity` is not honoured by the renderer, a material with
opacity is needed); (2) at `lin_at_port2` link6 / the gripper housing (exact poses) can fill a quarter of the cam1 view as a big pale dome: the real
cam1 sees a dark grey gripper from above, the UF850 shell material is white and clips; (3) the analytic `board` box in the cam1 overlay looks wider than the rendered board.
Images: `local-only/datasets/synth-light/` (not in git).

## Check against real frames (measured 2026-12-12, `overlay_check.py`)

The keypoints of the model were projected into the real stills of `runs/2026-12-12-repeat-pull-2239` with the recorded `tcp_pose` (plug in the holder at `r1_0b_approach1`, held at `r1_1_lift_up`).
Looked at, not computed, so read the numbers as about +-8 px:

| View | Result |
|---|---|
| cam2 at approach1, board outline | edges within about 8 px of the real board edges (about 4 mm) |
| cam2 at approach1, holders | both holder discs 20-35 px up-left of the real ones (10-17 mm at about 200 mm distance) |
| cam2 at approach1, plug | same length and orientation as the real plug (tip to boot end about 185 px in both), but shifted about 35 px left and 55 px up: about 25 mm along its own axis (the plug depth in the holder is the sum fitted from two contacts, see `code/sim/world/README.md`) |
| cam1 at start, board outline | the model board is rotated by roughly 5-9 deg against the real one and 8-16 mm off in the image plane; port A mouth corners land beside the cage, port B within about 10 px |
| cam2 at lift_up, held plug | the plug is drawn in the grip, on the right axis; its position is only as good as the grasp1 fit |

So the labels carry an error of about 1 to 2 cm against the real cell: the world model (KIT-ADR-009, 1-sigma 5 mm / 3 deg from the contact fit) and the hand-eye (2 mm, methods disagree by 11 mm) are the limit, not the generator.
What the generator does about it: the board shift (+-30 mm / +-10 deg), `plug_slide_mm` (+-10 mm along the plug axis), the hand-eye jitter and the cam1 jitter widen the data over this
error, and `randomization.board_correction` (default 0) can apply a constant correction of the board pose after a re-fit of the world model from cam1 / cam2 board-corner pixels. `cell04_world.yaml` is not
changed here. The synthetic images are therefore good for "what a plug, a port and the board look like from this viewpoint with this lens", and for C1 as an extra, but the absolute pixel
positions must not be trusted below about 15 px; fine-tune on real labelled frames.

## Look before you train

Draw `bbox_xyxy` and `keypoints` of a few frames on the PNGs and compare with real frames (`runs/2026-12-12-repeat-pull-2239/cam2/*.jpg`): the plug at approach1 must stand where
the real one does (the offline projection puts the tip above the tab end, as in the real photo), the boxes must follow the distorted image (the open question), light and
table must look plausible (`compare_real_synth.py` prints the numbers, see "Light, measured"). Tune the ranges in `scene_config.yaml`.

## Verified and only written

Verified here (27 tests, `~/venvs/sim/bin/python -m pytest -q test_synth.py`, 2 s):
config / intrinsics scaling (equals the 1024 set of the world yaml), aspect assertion, rational projection equals `cv2.projectPoints` to 1e-6, fold / valid radius of the cam2 model,
plan reproducibility and bounds, C1 label sign convention (`displace(cur, label) == taught'`), board-shift retargeting, distractor placement, cable points, to_coco (keypoints, split,
drop outside lens, merge, C1 export readable by `train_c1.load_rows`), the dry run, and, offline against Michal's real `cable_cell.usda` with usd-core: the SFP holder / plug move to the real
position, the held plug stands 21 mm in front of port A at `lin_at_port2`, a board shift moves ports and plug by exactly the shift, `build_annotations` on fake annotator output.

RUN on Isaac Sim 5.1.0 (L40S, driver 580.196.07, 2026-12-12, 20 frames, overlays of frames 0 / 7 / 15 looked at): the stage opens through `ctx.open_stage`, `from isaacsim import SimulationApp` works,
semantics through `rep.functional.modify.semantics` work, the lens schema applies without error and cam2 comes out distorted with boxes / keypoints matching the distorted image,
`bounding_box_2d_tight` (fields semanticId, x_min.. occlusionRatio, info.idToLabels) and `instance_segmentation` parse in `build_annotations`, images and json are written.
Still unchecked: the exact lens fit against a real cam2 still, `occlusion` values.

Written before that run and NOT separately exercised (the arm placement and light edits ran, but only looked at in the overlays):
`Scene.__init__` opening the stage through omni, semantic labels, `Scene._make_cameras` lens schema, light and material edits through `UsdLux` / `UsdShade` on the live stage, the arm placement
(`_place_robot`, uses `write_usd_layer` helpers), `rep.create.render_product` / annotators / `rep.orchestrator.step`, the shape of the annotator outputs, image writing, the Brev commands. The list of API calls
that could not be checked is `API_UNVERIFIED` in `replicator_cell04.py` (printed at every start); Context7 (Isaac Sim 5.1 docs) confirmed: the `omni:lensdistortion:opencvPinhole:*` attribute names, the
annotator names, `rep.functional.modify.semantics`, `rep.orchestrator.step(rt_subframes, delta_time)`, the container `docker run` flags and the `isaac-sim:<version>` image. Not confirmed: how the
schema is applied (`AddAppliedSchema`), annotator output layouts, `SimulationApp` import path in 5.x, light units.

## cam1 scale (2026-12-13): the board looked 1.35x too wide, cause: stale cam1 pose

Finding. The calibrated cam1 pose (`cell04_cameras.yaml`: base xyz 0.76 / -0.04 / 0.42 m, 0.46 m from the board) puts the board at 2.8..3.0 px/mm in a 1920x1200 frame. In the real
cam1 frames of the cell now (`goal/approach1_cam1.jpg` of `local-only/datasets/bench-pullout-taught-pose-real`) the 212.5 x 250 mm board spans 340 x 410 px = **1.60..1.64 px/mm**
(the A4 ChArUco sheet beside it gives 1.7 px/mm), i.e. the camera is about **0.85 m** from the board at the nominal 8 mm lens (f = 1365 px). The projected analytic box was therefore
too large (the "1.35x" seen in the overlays is the same effect, measured on frames with the board off-centre and tilted). The intrinsics are not the cause: with the lens at the
calibrated pose a focal length of 744 px would be needed, and then the board would not sit where it does (y 452 instead of 620 px) while the TCP projection at approach1 matches
the gripper only with the 0.85 m pose. cam1 was moved after the ChArUco solve (the yaml says "nominal intrinsics, one static board view"), so its extrinsics are stale.

Fix, provisional. `cameras.cam1.pose_override` in `scene_config.yaml` replaces the calibrated pose by a PnP (IPPE, nominal K) of the four top corners of the board, picked by hand in
that real frame (reprojection 2.6 px): cam1 0.87 m from the board origin, optical axis within about 6 deg of the board normal (that tilt is the least certain part, about +-3 deg), the
cam1 jitter is widened to 15 mm / 1.5 deg. Everything in the cam1 images and labels of the benchmark set depends on it: **cam1 results are provisional**
(`cam1_provisional` in `bench_labels.jsonl` and `bench_meta.json`). A proper fix is a new ChArUco solve of cam1 in its present place. Delete the key to get the old pose back.

## Pull-out benchmark set (plan pose-pullout-benchmark, P.T4; 2026-12-13)

One command on the Isaac Sim instance (tmux): `FRAMES=660 SEED=11 NAME=bench-pullout-v1 ~/synth/code/vision/synth/make_bench_pullout.sh`. It runs
`replicator_cell04.py --bench-pullout` (config section `bench_pullout` of `scene_config.yaml`) and then `to_coco.py bench`. Laptop copy (JPEG 90):
`local-only/datasets/bench-pullout-synth-v1/`.

| What | Value |
|---|---|
| look pose | `approach1` (grasp, taught pose of `programs/pullplace-reference/key_poses.json`), no tilt, board not shifted |
| offsets (tool frame of the taught pose) | dx, dy +-6 mm, dz +-3 mm, dyaw +-5 deg. Frames 0..80: the grid {-max, 0, +max}^4; 81..140: 60 frames at offset 0; the rest: uniform random draws |
| holder state | FULL (plug 1 in its holder, `plug_slide_mm` as before) or EMPTY (exactly 15 %): half of the EMPTY frames have no plug, half have it lying on the table beside the board (`empty_variant` `absent` / `table`, cable follows the plug) |
| cameras | cam2 1024x768 (rational model as before), cam1 **1920x1200** (the real size) |
| light, materials, tape, distractors, cable | randomised as configured (README "Light, measured") |
| label | `dx_mm dy_mm dz_mm dyaw_deg` = `meta.label` = the correction that brings the gripper back (sign convention of `code/vision/c1/geometry.py`; minus the commanded offset rotated into the displaced tool frame); `offset_cmd` is the commanded displacement |

Files of a run folder: the raw run (`meta.json`, `frames/NNNNNN.json`, `cam1/`, `cam2/`, `*_inst/` as PNG), `bench_labels.jsonl`, `bench_meta.json`, `coco/{cam1,cam2}_{train,val}.json` (detection + keypoints,
C2). `bench_labels.jsonl` row: `id, source "synth", look_pose, dx_mm, dy_mm, dz_mm, dyaw_deg, state FULL|EMPTY, cam1, cam2` (file names relative to the folder) plus `offset_cmd, tilt_deg, frame, design (grid|zero|random),
empty_variant, cam1_provisional`. The `-jpg` folder has the same labels with `.jpg` names and `frames/*.json` that point at the JPEGs, so it is a valid source for `bench/pullout/dataset.py from_synth_run`
(which maps EMPTY to state `unknown`: its state vocabulary is holder / gripper / unknown). The benchmark loader's own `labels.jsonl` is produced by it; `bench_labels.jsonl` is the generator's plain table.

Limits to keep in mind: the labels are exact for the rendered scene, but the world model is 1 to 2 cm off the real cell (section "Check against real frames"), the tape renders opaque white, the gripper
plate is the sim model, and cam1 is provisional (previous section). Measured 2026-12-13 (L40S, driver 580, seed 11): **660 frames (561 FULL, 99 EMPTY: 44 plug on the table, 55 absent; 81 grid, 60 zero, 519 random) in 531 s** (1.2 frames/s
steady with cam1 at 1920x1200, the 960x600 set ran at 2.7) plus the export; 862 MB PNG on the instance (`~/synth/out/bench-pullout-v1`), 120 MB JPEG (`bench-pullout-v1-jpg`). `dataset.py synth` reads the JPEG folder
(660 samples). The cam1 check after the refit (frame 0, offset -6/-6/-3 mm, -5 deg): the rendered board spans x 912..1245, y 600..1010 px against the real taught-pose frame 922..1262, 620..1030
(333 against 340 px wide), i.e. the scale is right and the position is about 15 px off (inside the widened cam1 jitter).
