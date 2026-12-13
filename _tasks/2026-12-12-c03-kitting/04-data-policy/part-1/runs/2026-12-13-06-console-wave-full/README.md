# 2026-12-13-06-console-wave-full

Goal: the same wave to the end (no STOP). Cell: UFactory_850_3, 02:04-02:05 CET. Code: branch real2sim 08a065d + the uncommitted console of the working copy; watchdog code/twin/l0_watchdog.py on the Jetson, started by by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh.

Result: ENDED EARLY at 20.0 s of 37.7 s. One servo batch's connection to the gateway could not be opened within the
console's 1 s connect timeout (cell_api Unreachable, "nothing sent", event Wi-Fi); play() stopped the arm on purpose
(gateway: "servo ended (stop asked)", stream healthy until then: 2003 periods, worst 29 ms). The Jetson then saw
"robot mode disabled" and stopped too (23 ms). Real arm vs plan max 14.3 mrad. -> fix: retry a batch whose
connection failed (patch 2026-12-13-console-retry-slowpick, used from run 07 on).
