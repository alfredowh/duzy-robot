# third_party: team estimators for the pull-out benchmark (P.T2, P.T3)

No team code is vendored. `fetch_team_code.sh` exports it read-only from the team clone (`local-only/team-repo`, git-ignored) into
`local-only/team-export/`: Michal's `cable-sim/` (branch feature/cable-insertion-sim) and Kosma's `m3t/perception/` (branch
perception/m3t_pose_estimation). The clone's checked-out branch is older than both, hence `git archive` of the remote branches.

## Michal's cam1 edge-template estimator (adapters/michal_edge.py)
- Needs: numpy, scipy, opencv (estimation); pxr + PyOpenGL + Mesa software EGL once, to render the CAD templates from `cable_station.usdc`
  (`python build_michal_templates.py`, about 1 s, writes `local-only/cache/michal_templates_*.pkl`). `pip install usd-core PyOpenGL numpy scipy
  opencv-python-headless pyyaml` in a venv is enough (tested with the pxr of ~/venvs/sim plus PyOpenGL).
- cam1 projection is built from `cell04_cameras.yaml` + `cell04_world.yaml` (board frame = Michal's /World), not from his simulated camera.
- Real stills: `python stills_michal_edge.py --mode window --gate 40 --min-support 0.3 [--overlay DIR]`.
- Tests: `~/venvs/sim/bin/python -m pytest -q ../test_adapter_michal_edge.py`.

## Kosma's M3T tracker (adapters/m3t.py)
- Library: https://github.com/DLR-RM/3DObjectTracking, licence MIT (GitHub licence API and LICENSE file, checked 2026-12-13), pinned at
  f02106186a1e756450226b3b793e309506817c58. Kosma's xfeatures2d patch applies cleanly at that commit.
- Dependencies: cmake, g++ with OpenMP, Eigen3, GLEW, GLFW3, OpenCV 4 dev (>= 4.3), Xvfb + Mesa (CPU rendering, no GPU). NONE of them is installed on
  the laptop (no cmake, no dev headers) or on the Brev host, so the build is a Docker image (`m3t/Dockerfile`, Ubuntu 22.04):
  `./build_m3t.sh docker --host vision-servo-l40s` (tmux on the host, about 2 min, image 1.8 GB, no apt on the host, no GPU used;
  `./build_m3t.sh native` if the packages are installed).
- Inputs per object: mesh (OBJ, metres, `m3t/export_plug_mesh.py` takes it from Michal's USD in the plug frame), camera intrinsics (undistorted pinhole
  image), an initial pose in the camera frame.
- Real stills: `python stills_m3t.py --ssh vision-servo-l40s`.  Synthetic smoke test of the build: `python m3t/smoke_synthetic.py --ssh vision-servo-l40s`.

## Results on the real stills (2026-12-13)
cam1 stills (plug upright in the clamp): runs repeat-pull-2239 r1/r2 and repeat-pull-2234 r1, frames 0_start, 0b_approach1, 2_put_back (9 frames).
cam2 stills at approach1: the three 0b_approach1 frames of cam2 that exist.

michal_edge (defaults: mode=window, gate_mm=40, min support 0.3; Michal's own 0.75 thresholds accept 0 of the 9 frames; the window, the gate and
the 0.3 were chosen on these same 9 frames):
- 5 of 9 answered; the other 4 are refused by the gate: in those stills (2239 r1_0_start, 2239 r1_2_put_back, 2239 r2_2_put_back, 2234 r1_2_put_back) the plug
  leans out of the clamp, so they are not "plug unmoved" frames and the fit lands on the other clamp (91-99 mm away).
- Spread over the 5 upright frames (std; range): dx 0.94 mm (-15.0 .. -12.5), dy 0.97 mm (0.0 .. 3.0), dz 1.4 mm, dyaw 2.6 deg (5.9 .. 12.2).
  The MEANS (dx -13.9, dy 1.7, dyaw 9.0) are bias of the reference chain (the CAD plug place in the clamp, holder_sfp 17 mm from the fitted clamp,
  hand-held calibration), not an offset: the taught grasp worked at this pose, so the true correction is about 0.
- 0.1 s per frame on the laptop CPU (12 cores), 0.05-0.12 s.
- Without the gate (Michal's whole-image search): 4 of 9 frames land on a decoy 100-150 mm away with edge support 0.55-0.67, so a support threshold alone
  does not separate them.

m3t: see the section below, built and verified on synthetic frames, not usable on the real stills with the initial pose from the world file.

### m3t status (2026-12-13)
- Build: OK. Docker image on vision-servo-l40s, rc 0, about 2 min, CPU only (the shared L40S is not used); `m3t_port_tracker` runs headless
  (Xvfb started by `m3t/entrypoint.sh`; `xvfb-run` hangs as PID 1 of a container).
- Synthetic check (`m3t/smoke_synthetic.py`, the SFP plug mesh, f = 427 px, 160 mm, 30 deg view, 2 mm / 2 deg initial error, 40 frames): lateral error
  std 0.2-0.4 mm, depth error mean -1.0 mm (std 1.3), rotation error mean 2.1 deg, tracker time 7.8 ms per frame. The tracker works.
- Region model of the plug (8k vertices, 2562 views): about 3 min once on 2 CPUs of the host, then cached (private, sha256-keyed, in
  ~/.cache/vision-bench/m3t_models). Per sample over ssh + docker: about 22 s wall time (the tracker itself is a few ms per frame; ssh, tar and the
  container start dominate); run the benchmark where the image is to avoid it.
- Real cam2 stills at approach1 (3 frames): NOT usable. Initial pose = taught grasp1 TCP + hand-eye + Michal's CAD plug in the clamp. The overlay of the
  initial silhouette (first frame, looked at by eye) lies about 30 px (about 11 mm at 160 mm) beside the plug, and the plug tilt in the clamp is not verified; Kosma's README asks for an initial error of a few mm / degrees. The tracker moves the model 5-17 mm and 2-7 deg, sigma in depth 3.6-5.9 mm, and
  the answers scatter (dy -13.2 .. 0.2 mm, dz -3.3 .. 9.6 mm over 3 frames). A diagnostic start shifted by 11 mm (`init_shift_mm=11,0,0`) made it rotate by 51-56
  deg in all 3 frames; those answers repeat (std 0.3-1.7 mm) but differ from the unshifted start by about 25 mm in dy, so the result is set by the start, not by
  the image: the basin is narrow and the real plug (dark body in front of a white background, held between black fingers) gives the colour histograms little to hold.
- What it would take: (1) an initial pose good to a few mm and about 5 deg: from cam1 (michal_edge gives the plug place on the board to about 1 mm spread), or from a
  goal-image / C1 estimate, or a measured plug pose in the gripper; (2) a check that the mesh and its pose in the clamp match the real plug; (3) then re-run `stills_m3t.py`.
