# UFactory 850 - one-page summary (cell 3, C03 kitting)

Compiled 2026-12-12 from UFactory documents saved in pdfs/ and pages/. The cell is driven through the organiser's cell_api, so
the xArm SDK items below describe what the controller can do; which of them cell_api exposes must be checked with capabilities().

## Spec table
| Item | Value | Source |
|---|---|---|
| Degrees of freedom | 6 | [1][2] |
| Reach | 850 mm (Cartesian range X/Y +-850, Z -400..1214 mm) | [1][2] |
| Payload | 5 kg (includes tool + part) | [1][2] |
| Repeatability | +-0.02 mm | [1][2] |
| Joint ranges | J1 +-360, J2 +-132, J3 -242..+3.5, J4 +-360, J5 +-124, J6 +-360 deg | [2] |
| Max joint speed | 180 deg/s (accel to 1145 deg/s2, jerk 28647 deg/s3) | [2] |
| Max TCP speed | 1000 mm/s (accel to 50000 mm/s2, jerk 100000 mm/s3) | [2] |
| Weight | 20 kg arm body; control box AC 3.8 kg / DC 2.5 kg | [1][2] |
| Ambient / power | 0-50 C; typical 240 W, max 1000 W | [2] |
| Encoders / drives | 17-bit absolute encoders, harmonic drives | [1] |

## Torque / current / force data from the controller
- Joint currents (A) and estimated joint torques (N.m) for all joints, estimated TCP force/torque (N, N.m), actual joint
  velocity/acceleration, TCP pose/speed: report port 30000 "REPORT_TCP_RT_FULL", 250 Hz (200 Hz with a F/T sensor), firmware V2.7.101+ [3].
- Same port also carries raw and filtered 6-axis F/T sensor data [Fx,Fy,Fz,Tx,Ty,Tz] (N, N.m) and gripper type/state [3].
- Other ports: 29999 REPORT_TCP_DEBUG 250 Hz; 30003 REPORT_TCP_DEVELOP 100 Hz; 30001 NORMAL and 30002 RICH 5 Hz (include
  joint torque and collision sensitivity in "rich") [3][4].
- Joint torque is an ESTIMATE from motor current plus a dynamic model, for reference only; accuracy depends on correct TCP payload and
  mounting direction [3]. SDK: get_joints_torque(), arm.currents, arm.joints_torque, arm.ft_ext_force / ft_raw_force,
  set_report_tau_or_i() selects torque or current for the report, register_report_callback() [4].
- True contact force at the fingers needs the F/T sensor or the gripper's own sensing (not an arm feature).

## Safety
- Collision detection triggers when the joint torque deviates from the model; sensitivity 0 (off) to 5 (most sensitive); UFactory
  advises not going below 3. Set with set_collision_sensitivity(value), persists only after save_conf() [4][5].
- Torque collision threshold can also be set per axis (xyz 5-200 N, rxyz 0.1-4 N.m) and a rebound after collision enabled [3].
- TCP payload (set_tcp_load(weight_kg, [x,y,z] mm), default 0 kg) must match tool + part; wrong load or mounting direction gives
  false collision stops [4][5]. set_collision_tool_model() informs self-collision of the end effector [4].
- Reduced mode (IO triggered): limits Cartesian speed, joint speed and joint range; safety boundary stops the TCP at a set limit [5].

## Practical notes for gentle slow motions near a crate
1. Set the real TCP payload (gripper + F/T sensor + block) before moving; re-set when the part is gripped if the mass matters.
2. Use TCP speed about 50-100 mm/s and low acceleration (a few hundred mm/s2) for the final approach and the pick/place; fast
   transfers in free space only.
3. Keep collision sensitivity at 3 or higher; a crate wall contact then stops the arm instead of pushing.
4. Monitor currents/torque (30000 at 250 Hz) or the F/T sensor to detect contact with the crate bottom (a torque/force step) and stop descent.
5. Approach vertically from a pre-pick pose above the crate; J3 limit (-242..+3.5) and J5 +-124 constrain wrist poses near the crate.
6. Joint torque estimates are noisy at rest and with an unset payload: zero/offset checks before using them as a contact signal.

## Sources
[1] https://www.ufactory.cc/ufactory-850/
[2] https://www.ufactory.cc/upfiles/download/202611/9SGBN34X4DUB.pdf (UFACTORY 850 Hardware Manual v2.6.1)
[3] https://www.ufactory.cc/upfiles/download/202611/R4CHMSGSKBZE.pdf (Developer Manual v2.0.2, report formats)
[4] https://raw.githubusercontent.com/xArm-Developer/xArm-Python-SDK/master/doc/api/xarm_api.md
[5] https://www.ufactory.cc/upfiles/download/202610/QRC17SUM72J6.pdf (UFACTORY Studio User Manual v2.8.2)
