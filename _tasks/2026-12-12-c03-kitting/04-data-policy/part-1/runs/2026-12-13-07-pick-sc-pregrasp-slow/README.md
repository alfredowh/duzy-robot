# 2026-12-13-07-pick-sc-pregrasp-slow

Goal: SC pick, stage 1: from where the arm was to the pre-grasp (70 mm in front of the plug on the holder's 45 deg axis,
jaws open), slow. Cell: UFactory_850_3, ~02:17-02:20 CET, someone at the e-stop. Code: branch real2sim 08a065d + the uncommitted console of the working copy; watchdog code/twin/l0_watchdog.py on the Jetson, started by by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh + patch by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-console-retry-slowpick.patch (link retry in play(), the console speed caps picks).

Console run pick:sc until pregrasp, speed 0.05 rad/s -> "pick slowed x2.70" (straight lines 6.7 mm/s). Plan 33.4 s
(planned in 40 s from [0.149, 0.27, -0.702, -3.077, -0.373, 1.579]), 2 segments. Twin rehearsal 5.8 mrad, 0 collisions.
Jaws: command 40 mm, the WSG reported 34.6 mm ("reached_goal": true).

Result: done. Real vs plan max 15.4 mrad, vs rehearsal 9.9 mrad, 348 batches, no link stop. TCP from the joints
(0.5101, -0.0120, 0.0421) m = planned pre-grasp within 1.1 mm, tool axis (0.707, 0, -0.707).
Operator at the cell: the fingertips are OFF BY MORE THAN 10 mm against the real plug (direction not measured; phone video
with its calibration taken). From cam1 / wrist camera the plug looks centred ACROSS the jaws, so the offset is most
likely in height or along the axis (scene estimates: base yaw, holder pose, table height / ChArUco thickness).
pregrasp-cam1.jpg: context camera at the pre-grasp.

pregrasp-phone-front-left.jpg: phone (Galaxy S24) at 02:20:06, the arm at the pre-grasp (see run 08/09 for the offset read).
