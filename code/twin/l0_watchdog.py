#!/usr/bin/env python3
"""L0 watchdog: runs ON the cell's Jetson, next to the gateway, and calls stop() when the arm leaves its plan.

Why here: over the event Wi-Fi one cell_api call takes 75 ms typical, up to ~1 s, so the laptop's own stop check can
be blind for a second. On the Jetson the same calls are local (~1-2 ms).

    read -r CELL_TOKEN  # then: echo "$CELL_TOKEN" | python3 l0_watchdog.py [--gateway 127.0.0.1:5560] [--udp 0.0.0.0:5591]

The token is the first line of stdin (never argv, never a file). Only the Python standard library and pyzmq.

The laptop sends plans over UDP (JSON, or zlib-compressed JSON); each is acked to its sender as {"ack": cmd, ...}:
    {"cmd": "arm", "traj": [[t, [6 joints rad]], ...], "band": rad, "lag_s": s}
    {"cmd": "start", "t": s since the laptop's play() began}   t0 = receipt - t
    {"cmd": "ping", "t": s since play() began}                  heartbeat; t0 = min(t0, receipt - t)
    {"cmd": "disarm"}
Armed and started, it polls state() (--hz, default 100) and calls stop() when
    - any joint is further than band from the plan at (now - t0 - lag_s), after --grace-s (0.3 s);
    - state()'s mode is not "ready";
    - state()'s age_s is over --max-age (0.1 s), or state() gives no answer within --max-age;
    - (--heartbeat-s > 0) no heartbeat from the laptop for that long.
After a stop it is "tripped": it stops watching until the next "arm". It disarms itself --linger-s after the plan's end.

It can never move the arm: the only commands it can send are state and stop (ALLOWED, checked in request()).
Every decision goes to stdout and to a JSON-lines file (--log).
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import zlib

import zmq

ALLOWED = frozenset({"state", "stop"})  # the watchdog's whole vocabulary: nothing else can leave this process


class Gateway:
    """state() and stop() on the cell's gateway; cell_api.protocol's request and reply, vendored (no args, ever)."""

    def __init__(self, host: str, port: int, token: str):
        self.endpoint = f"tcp://{host}:{port}"
        self.token = token
        self.ctx = zmq.Context.instance()
        self.state_sock = self._socket()
        self.stop_sock = self._socket()  # connected ahead of time: a stop never waits for a connect

    def _socket(self) -> zmq.Socket:
        s = self.ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(self.endpoint)
        return s

    def request(self, sock: zmq.Socket, command: str, timeout_s: float):
        """(ok, result or error); (False, "no answer ...") on a timeout. Only ALLOWED commands, never any args."""
        if command not in ALLOWED:
            raise PermissionError(f"the L0 watchdog never sends {command!r} (only {sorted(ALLOWED)})")
        sock.send(json.dumps({"token": self.token, "command": command, "args": {}}).encode())
        if not sock.poll(timeout_s * 1000):
            return False, f"no answer in {timeout_s:g} s"
        msg = json.loads(sock.recv_multipart()[0].decode())
        if msg.get("ok") is True:
            return True, msg.get("result")
        return False, str(msg.get("error", "failed (no reason given)"))

    def state(self, timeout_s: float):
        ok, out = self.request(self.state_sock, "state", timeout_s)
        if not ok and out.startswith("no answer"):  # a REQ that sent and got nothing can't send again
            self.state_sock.close()
            self.state_sock = self._socket()
        return ok, out

    def stop(self, timeout_s: float = 1.0):
        """stop() on its own socket: never gated, never behind a state() in flight."""
        sock, self.stop_sock = self.stop_sock, self._socket()
        try:
            return self.request(sock, "stop", timeout_s)
        finally:
            sock.close()


def at(traj: list, t: float) -> list[float]:
    """Joints at time t, linear between points, held at the ends (trajectory.at)."""
    if t <= traj[0][0]:
        return list(traj[0][1])
    for (ta, qa), (tb, qb) in zip(traj[:-1], traj[1:]):
        if t <= tb:
            f = (t - ta) / max(tb - ta, 1e-9)
            return [a + f * (b - a) for a, b in zip(qa, qb)]
    return list(traj[-1][1])


class Watchdog:
    def __init__(self, args, gateway: Gateway, udp: socket.socket, logfile):
        self.args, self.gw, self.udp, self.logfile = args, gateway, udp, logfile
        self.plan: dict | None = None  # the armed plan: traj, band, lag_s
        self.t0: float | None = None  # monotonic time the laptop's play() began (None: not started)
        self.last_ping = 0.0
        self.ticks: list[float] = []  # this second's state() round trips
        self.worst = 0.0  # this second's largest joint error
        self.next_report = 0.0

    def log(self, event: str, **fields) -> None:
        rec = {"wall": round(time.time(), 4), "event": event, **fields}
        line = json.dumps(rec)
        print(line, flush=True)
        self.logfile.write(line + "\n")
        self.logfile.flush()

    # -- the laptop's messages

    def receive(self, timeout_s: float) -> None:
        self.udp.settimeout(timeout_s)
        try:
            data, sender = self.udp.recvfrom(65535)
        except (TimeoutError, BlockingIOError):
            return
        now = time.monotonic()
        try:
            msg = json.loads(data if data[:1] == b"{" else zlib.decompress(data))
            self.handle(msg, now, sender)
        except Exception as e:  # noqa: BLE001  # a bad message is logged, never fatal
            self.log("bad_message", error=f"{type(e).__name__}: {e}", sender=str(sender))
        self.udp.settimeout(0)
        while True:  # the rest that waits, without blocking
            try:
                data, sender = self.udp.recvfrom(65535)
            except (BlockingIOError, TimeoutError):
                return
            try:
                self.handle(json.loads(data if data[:1] == b"{" else zlib.decompress(data)), time.monotonic(), sender)
            except Exception as e:  # noqa: BLE001
                self.log("bad_message", error=f"{type(e).__name__}: {e}", sender=str(sender))

    def ack(self, sender, cmd: str, **fields) -> None:
        try:
            self.udp.sendto(json.dumps({"ack": cmd, **fields}).encode(), sender)
        except OSError:
            pass

    def handle(self, msg: dict, now: float, sender) -> None:
        cmd = msg.get("cmd")
        if cmd == "arm":
            traj = [(float(t), [float(v) for v in q]) for t, q in msg["traj"]]
            if not traj or any(len(q) != len(traj[0][1]) for _, q in traj):
                raise ValueError("traj: [[t, [joints]], ...], every point the same joints")
            self.plan = {"traj": traj, "band": float(msg["band"]), "lag_s": float(msg.get("lag_s", 0.0))}
            self.t0 = None
            self.log("armed", points=len(traj), duration_s=traj[-1][0], band=self.plan["band"],
                     lag_s=self.plan["lag_s"], sender=str(sender))
            self.ack(sender, "arm", points=len(traj))
        elif cmd == "start":
            if self.plan is None:
                self.log("start_ignored", why="not armed")
                self.ack(sender, "start", armed=False)
                return
            t0 = now - float(msg.get("t", 0.0))
            if self.t0 is None:
                self.t0, self.last_ping = t0, now
                self.log("started", t_laptop=msg.get("t", 0.0))
            self.ack(sender, "start", armed=True)
        elif cmd == "ping":
            self.last_ping = now
            if self.t0 is not None and "t" in msg:
                self.t0 = min(self.t0, now - float(msg["t"]))  # the least delayed message: the best t0
        elif cmd == "disarm":
            if self.plan is not None:
                self.log("disarmed", why="laptop")
            self.plan, self.t0 = None, None
            self.ack(sender, "disarm")
        else:
            raise ValueError(f"unknown cmd {cmd!r}")

    # -- the watch

    def breach(self, ok: bool, state, now: float) -> tuple[str | None, dict]:
        a, plan = self.args, self.plan
        if not ok:
            return f"state() failed: {state}", {}
        if state.get("mode") != "ready":
            return f"robot mode {state.get('mode')}", {}
        age = float(state.get("age_s", 0.0))
        if age > a.max_age:
            return f"state {age:.3f} s old > {a.max_age} s", {"age_s": age}
        if a.heartbeat_s > 0 and now - self.last_ping > a.heartbeat_s:
            return f"no heartbeat for {now - self.last_ping:.2f} s > {a.heartbeat_s} s", {}
        t = now - self.t0 - plan["lag_s"]
        if now - self.t0 < a.grace_s:
            return None, {}
        expected = at(plan["traj"], t)
        errors = [abs(x - y) for x, y in zip(state["position"], expected)]
        err = max(errors)
        self.worst = max(self.worst, err)
        if err > plan["band"]:
            j = errors.index(err)
            return (f"J{j + 1} {err:.4f} rad from plan > band {plan['band']} rad at t={t:.3f} s",
                    {"joint": j + 1, "err": round(err, 5), "t_plan": round(t, 4),
                     "position": state["position"], "expected": expected, "stamp": state.get("stamp")})
        return None, {}

    def trip(self, why: str, detail: dict, seen_wall: float) -> None:
        sent = time.time()
        ok, said = self.gw.stop()
        answered = time.time()
        self.log("STOP", why=why, stop_ok=ok, stop_reply=said, seen_wall=round(seen_wall, 4),
                 reaction_ms=round((answered - seen_wall) * 1e3, 2), stop_rtt_ms=round((answered - sent) * 1e3, 2),
                 **detail)
        if ok:
            self.plan, self.t0 = None, None  # tripped: nothing more to watch until the next arm
            self.log("tripped", why="stopped; waiting for the next arm")
        # a failed stop: still armed, so the next tick tries again

    def report(self, now: float) -> None:
        if self.ticks:
            rtts = sorted(self.ticks)
            self.log("watch", hz=len(rtts), rtt_ms_p50=round(rtts[len(rtts) // 2] * 1e3, 2),
                     rtt_ms_max=round(rtts[-1] * 1e3, 2), worst_err=round(self.worst, 5),
                     t=round(now - self.t0, 2) if self.t0 is not None else None)
        self.ticks, self.worst, self.next_report = [], 0.0, now + 1.0

    def run(self) -> None:
        a = self.args
        period = 1.0 / a.hz if a.hz > 0 else 0.0
        self.log("ready", gateway=self.gw.endpoint, udp=f"{a.udp}", hz=a.hz, max_age=a.max_age, grace_s=a.grace_s,
                 heartbeat_s=a.heartbeat_s, allowed=sorted(ALLOWED))
        due = time.monotonic()
        while True:
            if self.plan is None or self.t0 is None:  # not watching: wait for the laptop
                self.receive(0.2)
                due = time.monotonic()
                continue
            self.receive(0.0)
            if self.plan is None or self.t0 is None:
                continue
            asked = time.monotonic()
            ok, state = self.gw.state(a.max_age)
            now, seen = time.monotonic(), time.time()
            self.ticks.append(now - asked)
            why, detail = self.breach(ok, state, now)
            if why:
                self.trip(why, detail, seen)
                continue
            if now - self.t0 - self.plan["lag_s"] > self.plan["traj"][-1][0] + a.linger_s:
                self.log("disarmed", why=f"{a.linger_s} s after the plan's end")
                self.report(now)
                self.plan, self.t0 = None, None
                continue
            if now >= self.next_report:
                self.report(now)
            due += period
            pause = due - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            else:
                due = time.monotonic()


def host_port(text: str, default_port: int) -> tuple[str, int]:
    host, _, port = text.rpartition(":") if ":" in text else (text, "", "")
    return host, int(port or default_port)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gateway", default="127.0.0.1:5560", help="the cell's gateway, HOST[:PORT]")
    ap.add_argument("--udp", default="0.0.0.0:5591", help="where to listen for the laptop's plans, HOST[:PORT]")
    ap.add_argument("--hz", type=float, default=100.0, help="state() polls per second at most (0: as fast as answered)")
    ap.add_argument("--max-age", type=float, default=0.1, help="s: stop if the state is older, or unanswered as long")
    ap.add_argument("--grace-s", type=float, default=0.3, help="s after start before the band is checked")
    ap.add_argument("--heartbeat-s", type=float, default=0.0, help="s: stop without a laptop heartbeat (0: off)")
    ap.add_argument("--linger-s", type=float, default=3.0, help="s after the plan's end: disarm by itself")
    ap.add_argument("--log", default=f"l0_watchdog-{time.strftime('%Y%m%d-%H%M%S')}.jsonl", help="JSON-lines log")
    args = ap.parse_args()

    token = sys.stdin.readline().strip()
    if not token:
        sys.exit("no token: give it as the first line of stdin (never as an argument)")
    host, port = host_port(args.gateway, 5560)
    gw = Gateway(host, port, token)
    ok, out = gw.state(1.0)
    if not ok:
        sys.exit(f"the gateway at {gw.endpoint} doesn't answer state(): {out}")
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(host_port(args.udp, 5591))
    with open(args.log, "a") as logfile:
        dog = Watchdog(args, gw, udp, logfile)
        dog.log("gateway_ok", mode=out.get("mode"), age_s=round(float(out.get("age_s", 0.0)), 4))
        try:
            dog.run()
        except KeyboardInterrupt:
            dog.log("exit", why="Ctrl-C")


if __name__ == "__main__":
    main()
