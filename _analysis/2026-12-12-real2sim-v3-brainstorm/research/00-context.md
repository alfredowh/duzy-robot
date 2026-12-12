# Context for the v3 real2sim research (2026-12-12, Claude session with alfredo)

## The idea (user's words, condensed)
- v1 (docs/PLAN.md, active): take cable out + move between sockets scripted; insertion as closed loop
  "estimate poses -> generate trajectory -> execute -> get error".
- v2 (Kosma's track, design NOT known yet): no scripted reach; 6-DoF pose estimation of plug/cable and
  hole, trajectory A->B computed from the poses. Depends on pose accuracy.
- v3 (this research): a REAL-TIME real2sim pipeline keeps an Isaac Sim twin of the cell in sync (assume
  objects in sim at ~100% precision). The policy (scripted / code-as-policy / learned) runs or is rehearsed
  in sim; the real arm mirrors it. Real2sim keeps running during the rollout; sim is re-synced regularly or
  when a DISAGREEMENT between sim and real is detected (pose/detection disagreement, and physics/trajectory
  disagreement that should be ~0). Analogy: Wandelbots NOVA, where the same controller drives a virtual
  and a real robot. Question: can we have the same controller in sim as on the real cell?
- v4 (later): combine v2 + v3, reuse the disagreement monitor. Keep the design open for that.
- Mirror mode NOT decided: lockstep twin / rehearse-then-replay / sim-runs-ahead (MPC-like). Compare.
- Hackathon: Forgis x NVIDIA. Using NVIDIA tools is a judging criterion. 10-minute pitch TOMORROW
  2026-12-13 17:00, so ~1 build day. v3 target = pitch + partial prototype (v2 is the must-work demo).

## Hardware facts (checked 2026-12-12)
- Robot: UFactory 850 (6-DoF), WSG 50-110 gripper, cell "UFactory_850_3" (label 04).
- Robot access ONLY via cell_api 0.5.0rc1 (repo submodule code/cell/forgisx-cell-api): ZMQ gateway.
  Calls: move_j/move_l/move_c, servo_start/servo(times, positions)/servo_stop (timed joint-target batches,
  cell follows at its own rate, stops by itself 1 s after the last batch), state() (joints; tool pose;
  'effort' = estimated joint torques; extras.estimated_tcp_wrench_0..5 from motor currents; 'wrench' NaN),
  gripper_move(width, force), record_start/stop (ROS bag-like episodes), calibrate(cam).
  Earlier notes: joint servo ~0.5 rad/s cap, ~0.1 s lag, state ~125 Hz. No F/T sensor.
- Cameras: cam1 top/context RGB ~15 fps (no depth); a wrist camera to be mounted. Calibration
  KIT-ADR-005: cam1 -> robot base, wrist cam -> flange.
- Task objects: organisers' taskboard (2 rails), NIC card, SC port, SC plug and SFP module on a cable.
  Connector tolerance ~1 mm. Board fixed.
- Cell gateway = NVIDIA Jetson Orin Nano Super 8 GB (aarch64, L4T R39, Ubuntu 24.04, CUDA 13.2,
  ROS 2 Jazzy) at 192.168.252.29, reached over Wi-Fi from the laptop (ping 3-17 ms, avg ~9 ms). It
  already runs cell_gateway, robot_node, camera_system (one process at ~98% CPU), jog, gripper nodes.
- Laptop (this PC): RTX A5500 Laptop 16 GB, Isaac Sim 6.0.0 installed at ~/isaac-sim-6.0.0.
- Also: user's 2x RTX PRO 6000 (96 GB) box (GR00T training), Brev L40S credit (~USD 1000).
- USD scene exists: code/sim (UF850 articulation + WSG boxes, taskboard, SC plug/SFP rigid kinematic,
  2 cameras; poses ESTIMATED in code/sim/cable_scene/layout.yaml; cable not modelled; not yet opened in
  Isaac Sim; README says insertion likely needs PhysX SDF colliders).
- Local Wandelbots NOVA 26.6.1 (k3s, http://localhost, API /api/v2): cell "cell" with VirtualController
  ur5e-demo-l/r and real UniversalrobotsController ur5e-real-l/r (192.168.1.50/.60). Not the hackathon robot.
