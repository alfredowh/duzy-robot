# 2026-12-13-04-jetson-l0-start-stop

Goal: check that the L0 watchdog on cell 04's Jetson starts, watches and stops the arm (start and stop), no motion.
Cell: UFactory_850_3 (cell 04), 2026-12-13 02:00-02:02 CET, someone at the e-stop. Code: branch real2sim 08a065d + the uncommitted console of the working copy; watchdog code/twin/l0_watchdog.py on the Jetson, started by by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh.

Before: the arm read emergency_stop (joints NaN) after the button was released; recover() -> "errors cleared, motors
enabled, position mode", the arm held (2.9e-5 rad in 1 s).

| test | what | result |
|---|---|---|
| start | l0_still_test.py --seconds 10: armed with a hold-still plan at the arm's joints, started, heartbeats, disarmed | PASS: ack, 101 Hz, state() round trip p50 1.1-1.4 ms (max 10 ms), worst joint error 1e-5 rad, no trip, disarmed by the laptop, mode ready |
| stop | hold-still plan with J6 0.1 rad off (band 0.05) | PASS: STOP at the first check after the grace ("J6 0.1000 rad from plan > band"), reaction 26.9 ms, gateway "nothing was moving", the arm did not move (0.0 rad); mode then disabled, enable() -> ready |

The log of the whole session's watchdog (these tests and runs 05-09) is jetson_l0_watchdog.jsonl (Jetson clock).
