"""The Jetson L0 watchdog's still test: NO motion. Reads the real arm's joints (read-only), arms the watchdog with a
'hold still' plan at those joints for --seconds, starts it, sends heartbeats, then disarms. The watchdog must not trip
(unless the arm is moved meanwhile: then it calls stop(), which is what it is for).

    uv run --env-file ~/.config/forgis/cell.env python l0_still_test.py --jetson 192.168.252.29:5591 --seconds 30
"""

from __future__ import annotations

import argparse
import time

from l0_link import JetsonL0
from rehearse_replay import real_cell


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jetson", required=True, help="the watchdog's UDP address, HOST[:PORT]")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--band", type=float, default=0.05)
    args = ap.parse_args()

    st = real_cell().state()  # read-only
    if st["mode"] != "ready":
        raise SystemExit(f"arm not ready ({st['mode']}): not arming")
    q0 = list(st["position"])
    plan = [(0.0, q0), (args.seconds, q0)]
    l0 = JetsonL0(args.jetson)
    print("arm:", l0.arm(plan, band=args.band, lag_s=0.1))
    l0.on_start(time.monotonic())
    print(f"started: holding still for {args.seconds:.0f} s (heartbeats every 0.1 s)")
    time.sleep(args.seconds)
    l0.disarm()
    print("disarmed; mode now:", real_cell().state()["mode"])


if __name__ == "__main__":
    main()
