# 2026-12-13-09-pick-sc-grasp-75

Goal: from the 50% point: back to the pre-grasp, then down the axis with a STOP at 75% (~17 mm before the grasp).
Cell: UFactory_850_3, 02:34-02:38 CET. Code: branch real2sim 08a065d + the uncommitted console of the working copy; watchdog code/twin/l0_watchdog.py on the Jetson, started by by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh + patch by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-console-retry-slowpick.patch (link retry in play(), the console speed caps picks). Driver as run 08 (--stop-seg-frac 0.75).

Plan 118.6 s ("pick slowed x13.46", straight lines 1.3 mm/s), twin rehearsal 1.2 mrad, 0 collisions, cameras clear
before the replay (pregrasp-cam1.jpg, pregrasp-wrist-crop.jpg).

Result: ENDED by the link during the move back up to the pre-grasp: play() retried 5 failed connections (link retry,
"[play] ... again" in console.log) but one gap lasted longer than 0.8 s -> run failed (Unreachable), the laptop disarmed
the Jetson and stopped the arm. Real vs plan max 1.6 mrad until then. Arm at [-0.0368, -0.6694, -0.5188, -3.1739,
-0.9359, 1.5639] = the pre-grasp within ~5 mrad, disabled, jaws 34.9 mm. Event Wi-Fi at the time: ping avg 71 ms,
max 444 ms, 0% loss, signal -53 dBm (congestion). Decision (alfredo): stop here for now.
