# 2026-12-13-08-pick-sc-grasp-half

Goal: SC pick, stage 2 with a safety stop: along the holder axis toward the grasp, jaws open, STOP at 50% of the
approach (35 mm before the grasp). Cell: UFactory_850_3, 02:21-02:34 CET. Code: branch real2sim 08a065d + the uncommitted console of the working copy; watchdog code/twin/l0_watchdog.py on the Jetson, started by by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh + patch by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-console-retry-slowpick.patch (link retry in play(), the console speed caps picks). Driver: ../2026-12-13-05-console-wave-stop/console_run.py
(--speed 0.01 --max-line-mm-s 6 --stop-in "approach along" --stop-seg-frac 0.5).

- Try 1 (02:24): STOPPED during the twin rehearsal (no motion): the wrist camera showed a hand at the left jaw.
- Try 2 (02:27): STOPPED during the rehearsal (no motion): the SC plug had been taken out of its holder.
- Try 3 (02:32): plug reseated, cameras clear. "pick slowed x9.00": joint peak 0.01 rad/s, straight lines 2.0 mm/s,
  plan 70.5 s (open 18 s, approach 52.5 s). STOP at 50% of the approach: "stop asked: arm stopped" in 94 ms; real vs
  plan max 1.4 mrad, vs rehearsal 0.9 mrad, 461 batches. Moved 35.2 mm exactly along the axis; TCP (0.535, -0.012, 0.017).
  half-wrist-crop.jpg: wrist camera there, the plug centred between the open jaws, nothing touching.

Also seen: the wrist camera node restarted itself at 02:31:10 (after the plug was handled), first frames overexposed and
2048x1536 instead of 1024x768; cam1 does not see the area beside the gripper body (a hand there was only on the wrist camera).

## Third-person phone photos at the 50% stop (alfredo)
half-phone-front-1.jpg, half-phone-front-2.jpg (02:33:58 / 02:34:01; the side views show people and stay out of git;
all originals + the S24 intrinsics: local-only/phone-s24/2026-12-13-real2sim/).
- Across the jaws: the boots sit centred between the fingertips within ~1-2 mm in the most frontal view.
- Square to the plug axis: in the low side views (two at the half stop, 02:33:48/51; one at the pre-grasp, 02:30:10)
  the fingertips sit ~9-12 mm BELOW the plug's axis line extended
  toward the gripper (estimate from the SC body / boot size, phone perspective, no calibration), consistent with the
  end-state photos of run 09.
- Along the axis: the fingertips are near the boot ends, about where 35 mm before the grasp should be.
- Fits the 14.8 mm --z-source calib drop (= 10.5 mm below the axis line + 10.5 mm along it). Next: --z-source scene.
