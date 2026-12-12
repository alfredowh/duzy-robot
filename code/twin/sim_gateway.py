"""The simulated UF850 (SimCell) behind a ZMQ socket that speaks the real gateway's protocol, so the UNMODIFIED
cell_api.Cell("127.0.0.1", "fake-token", port=...) drives it, and the L0 watchdog can be tested next to it.

    uv run python sim_gateway.py                                  # 127.0.0.1:5560, token "fake-token"
    uv run python sim_gateway.py --port 15560 --inject-offset 0.2 --inject-after 4 [--inject-mode servo|batch]
        # 4 s after servo_start, J6 leaves the plan by 0.2 rad:
        # servo: the servo misses its targets (FakeCell's servo_offset_rad): robot_sdk's ServoLoop sees the arm
        #        off its command and ends the stream itself (its own check, within a few periods);
        # batch: every servo batch's J6 is moved by the offset (a stream that isn't the rehearsed plan: a bug, a
        #        policy gone off): the servo follows it smoothly, only a check against the PLAN can see it (L0).

Served as the real gateway serves (cell_gateway/gateway_node.py): one ROUTER; state and capabilities answered at once
in the serving loop; every other command in a thread of its own, its reply sent back through an inproc PULL, so a
stop is taken while a long command runs. Replies are cell_api.protocol's (image: [reply(meta), jpeg]). The answers
themselves are FakeCell's Gateway.take: its checks, refusals, robot_sdk's ServoLoop. SimCell's mirror to the Isaac
twin (UDP 127.0.0.1:5570) stays on. Listens on loopback only by default: this is a test bench, never a cell.
"""

from __future__ import annotations

import argparse
import json
import threading
import time

import zmq
from cell_api.protocol import reply  # type: ignore[import-untyped]

from sim_cell import SimCell, fake

AT_ONCE = ("capabilities", "state", "gripper_state", "record_status", "jog_status")


def answer(gateway, body: bytes) -> list[bytes]:
    """The reply frames for one request, as the real gateway sends them."""
    try:
        result, jpeg = gateway.take(body)
    except fake.Refused as e:
        return [reply(error=str(e))]
    except Exception as e:  # noqa: BLE001  # the gateway answers, and goes on
        return [reply(error=f"gateway error: {type(e).__name__}: {e}")]
    return [reply(result)] if jpeg is None else [reply(result), jpeg]


def command_of(body: bytes) -> str:
    try:
        return str(json.loads(body.decode()).get("command", ""))
    except Exception:  # noqa: BLE001  # take() answers the malformed request
        return ""


def serve(cell: SimCell, bind: str, port: int, log) -> None:
    ctx = zmq.Context.instance()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    router.setsockopt(zmq.MAXMSGSIZE, fake.MAX_REQUEST_BYTES)
    router.bind(f"tcp://{bind}:{port}")
    replies_at = "inproc://sim_gateway_replies"
    replies = ctx.socket(zmq.PULL)
    replies.bind(replies_at)

    def work(envelope: list[bytes], body: bytes, command: str) -> None:
        out = answer(cell.gateway, body)
        if command in ("stop", "servo_start", "servo_stop"):
            log(f"{command} -> {out[0][:100].decode(errors='replace')}")
        push = ctx.socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 1000)
        push.connect(replies_at)
        push.send_multipart(envelope + out)
        push.close()

    poller = zmq.Poller()
    poller.register(router, zmq.POLLIN)
    poller.register(replies, zmq.POLLIN)
    log(f"sim gateway on tcp://{bind}:{port}, token {fake.FAKE_TOKEN!r}, robot {cell.gateway.robot}")
    while True:
        ready = dict(poller.poll(100))
        if replies in ready:
            while True:
                try:
                    router.send_multipart(replies.recv_multipart(zmq.NOBLOCK))
                except zmq.Again:
                    break
        if router in ready:
            frames = router.recv_multipart()
            cut = 2 if len(frames) > 1 and frames[1] == b"" else 1  # a REQ's [identity, b"", request]
            envelope, body = frames[:cut], frames[cut:]
            if len(body) != 1:
                router.send_multipart(envelope + [reply(error="one frame per request (cell_api's protocol)")])
                continue
            command = command_of(body[0])
            if command in AT_ONCE:
                router.send_multipart(envelope + answer(cell.gateway, body[0]))
            else:
                threading.Thread(target=work, args=(envelope, body[0], command), daemon=True).start()


def injector(cell: SimCell, offset: float, after_s: float, mode: str, log) -> None:
    """after_s after the servo starts, J6 off the plan by offset rad (once; see the module's text)."""
    g = cell.gateway
    while g.servo_loop is None or not g.servo_loop.running:
        time.sleep(0.005)
    time.sleep(after_s)
    if mode == "servo":
        g.servo_offset_rad = offset
    else:
        servo = g.do_servo  # take() calls getattr(gateway, "do_servo"): this instance's, from now on

        def moved(times, positions):
            return servo(times, [[*p[:-1], p[-1] + offset] for p in positions])

        g.do_servo = moved
    log(f"INJECT ({mode}): J6 off the plan by {offset} rad from now (wall {time.time():.4f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bind", default="127.0.0.1", help="address to listen on (loopback: a test bench)")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--inject-offset", type=float, default=0.0, help="rad added to J6's servo target (0: off)")
    ap.add_argument("--inject-after", type=float, default=3.0, help="s after servo_start")
    ap.add_argument("--inject-mode", choices=["servo", "batch"], default="batch",
                    help="servo: the servo misses its targets; batch: the stream leaves the plan")
    ap.add_argument("--no-mirror", action="store_true", help="no UDP mirror to the Isaac twin")
    args = ap.parse_args()

    def log(text: str) -> None:
        print(f"[sim_gateway {time.time():.4f}] {text}", flush=True)

    cell = SimCell(mirror=not args.no_mirror)
    if args.inject_offset:
        threading.Thread(target=injector, args=(cell, args.inject_offset, args.inject_after, args.inject_mode, log),
                         daemon=True).start()
    try:
        serve(cell, args.bind, args.port, log)
    except KeyboardInterrupt:
        pass
    finally:
        cell.close()


if __name__ == "__main__":
    main()
