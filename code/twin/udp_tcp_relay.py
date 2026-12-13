"""Carry the console's UDP feed to a remote Isaac twin over a TCP port (an ssh -L tunnel), keeping datagram boundaries.

ssh forwards TCP only; socat UDP<->TCP would merge datagrams. Each datagram travels as a 2-byte big-endian length
followed by the payload. Stdlib only (runs in any python3, on the laptop and on the GPU instance).

    # on the instance (TCP 127.0.0.1:15572 -> UDP to the twin on 127.0.0.1:5570)
    python3 udp_tcp_relay.py recv --tcp 127.0.0.1:15572 --udp 127.0.0.1:5570
    # on the laptop (console --twin-udp 127.0.0.1:5572 -> TCP 127.0.0.1:15572, forwarded by ssh -L 15572:127.0.0.1:15572)
    python3 udp_tcp_relay.py send --udp 127.0.0.1:5572 --tcp 127.0.0.1:15572

send: datagrams that arrive while the TCP link is down are dropped (the feed is 30 Hz state, the next one replaces
it); it reconnects every second. recv: accepts any number of senders, one after the other or at once.
Every --report seconds both sides print the datagram count and rate.
"""

import argparse
import socket
import struct
import sys
import threading
import time


def hp(s):
    h, p = s.rsplit(":", 1)
    return h, int(p)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Counter:
    def __init__(self, name, every):
        self.name, self.every, self.n, self.dropped, self.lock = name, every, 0, 0, threading.Lock()
        if every > 0:
            threading.Thread(target=self._report, daemon=True).start()

    def add(self, ok=True):
        with self.lock:
            if ok:
                self.n += 1
            else:
                self.dropped += 1

    def _report(self):
        last = 0
        while True:
            time.sleep(self.every)
            with self.lock:
                n, d = self.n, self.dropped
            log(f"{self.name}: {n} datagrams ({(n - last) / self.every:.1f}/s), {d} dropped")
            last = n


def send(args):
    """UDP in (local) -> length-prefixed TCP out."""
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    u.bind(hp(args.udp))
    cnt = Counter("send", args.report)
    conn = {"s": None}
    lock = threading.Lock()

    def connector():
        while True:
            with lock:
                up = conn["s"] is not None
            if not up:
                try:
                    s = socket.create_connection(hp(args.tcp), timeout=3)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.settimeout(2.0)
                    with lock:
                        conn["s"] = s
                    log(f"send: connected to {args.tcp}")
                except OSError as e:
                    log(f"send: {args.tcp} not reachable ({e}); retry in 1 s")
            time.sleep(1.0)

    threading.Thread(target=connector, daemon=True).start()
    log(f"send: UDP {args.udp} -> TCP {args.tcp}")
    while True:
        data, _ = u.recvfrom(65535)
        with lock:
            s = conn["s"]
        if s is None:
            cnt.add(False)
            continue
        try:
            s.sendall(struct.pack(">H", len(data)) + data)
            cnt.add()
        except OSError as e:
            log(f"send: link lost ({e})")
            with lock:
                conn["s"] = None
            s.close()
            cnt.add(False)


def recv_exact(f, n):
    b = f.read(n)
    return b if b is not None and len(b) == n else None


def recv(args):
    """Length-prefixed TCP in -> UDP out (to the twin)."""
    dst = hp(args.udp)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cnt = Counter("recv", args.report)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(hp(args.tcp))
    srv.listen(4)
    log(f"recv: TCP {args.tcp} -> UDP {args.udp}")

    def serve(c, peer):
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        f = c.makefile("rb")
        log(f"recv: sender {peer} connected")
        while True:
            h = recv_exact(f, 2)
            if h is None:
                break
            data = recv_exact(f, struct.unpack(">H", h)[0])
            if data is None:
                break
            out.sendto(data, dst)
            cnt.add()
        log(f"recv: sender {peer} gone")
        c.close()

    while True:
        c, peer = srv.accept()
        threading.Thread(target=serve, args=(c, peer), daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["send", "recv"])
    ap.add_argument("--udp", required=True, help="send: UDP address to listen on; recv: UDP address to deliver to")
    ap.add_argument("--tcp", required=True, help="send: TCP address to connect to; recv: TCP address to listen on")
    ap.add_argument("--report", type=float, default=30.0, help="seconds between count lines (0: off)")
    args = ap.parse_args()
    try:
        (send if args.mode == "send" else recv)(args)
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
