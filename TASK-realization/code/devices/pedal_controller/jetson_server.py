#!/usr/bin/env python3
"""Event streamer, runs ON the cell 04 Jetson (KIT-ADR-005 amendment 3).

Reads the foot pedal and the SpaceMouse buttons WITHOUT grabbing them (the organisers' jog_node
reads the SpaceMouse too) and streams every button change as JSON lines over TCP to every client.
stdlib + python3-evdev only. Never sends robot commands: it only reports button events.

Lines (one JSON object per line):
  {"type":"hello","version":1,"t":...}
  {"type":"btn","name":"pedal","code":"KEY_B","down":true,"t":...}
  {"type":"hb","seq":N,"t":...,"devices":{"pedal":true,"spacemouse":true}}   every 1 s
"""
import argparse
import fcntl
import json
import socket
import struct
import sys
import threading
import time

# ---- configuration -----------------------------------------------------------------------
PORT = 5590
WIFI_IFACE = "wlP1p1s0"      # the event Wi-Fi interface; its address is bound (plus 127.0.0.1)
HEARTBEAT_S = 1.0
RESCAN_S = 2.0               # retry period for a missing / unplugged device
DEVICES = {
    "pedal": {
        "path": "/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd",
        "keys": {"KEY_B": "pedal"},
    },
    "spacemouse": {
        "path": "/dev/input/by-id/usb-3Dconnexion_SpaceMouse_Compact-event-if00",
        "keys": {"BTN_0": "sm_left", "BTN_1": "sm_right"},
    },
}
# -------------------------------------------------------------------------------------------


def iface_address(iface):
    """IPv4 address of an interface (SIOCGIFADDR), or None."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        packed = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", iface.encode()[:15]))
        return socket.inet_ntoa(packed[20:24])
    except OSError:
        return None
    finally:
        s.close()


class Hub:
    """Set of connected clients; broadcast never blocks the readers for long."""

    def __init__(self):
        self.clients = {}
        self.lock = threading.Lock()
        self.state = {name: False for name in DEVICES}

    def add(self, conn, addr):
        conn.settimeout(0.5)
        with self.lock:
            self.clients[conn] = addr
        self._send(conn, {"type": "hello", "version": 1, "t": time.time()})

    def _send(self, conn, obj):
        try:
            conn.sendall((json.dumps(obj, separators=(",", ":")) + "\n").encode())
            return True
        except OSError:
            with self.lock:
                self.clients.pop(conn, None)
            try:
                conn.close()
            except OSError:
                pass
            return False

    def broadcast(self, obj):
        with self.lock:
            conns = list(self.clients)
        for c in conns:
            self._send(c, obj)


def device_loop(name, cfg, hub, stop):
    from evdev import InputDevice, ecodes
    wanted = {ecodes.ecodes[k]: v for k, v in cfg["keys"].items()}
    codes = {ecodes.ecodes[k]: k for k in cfg["keys"]}
    while not stop.is_set():
        try:
            dev = InputDevice(cfg["path"])        # no dev.grab(): other readers keep working
        except OSError as e:
            hub.state[name] = False
            print(f"{name}: cannot open {cfg['path']}: {e}", file=sys.stderr, flush=True)
            stop.wait(RESCAN_S)
            continue
        hub.state[name] = True
        print(f"{name}: opened {dev.name}", file=sys.stderr, flush=True)
        try:
            for ev in dev.read_loop():
                if stop.is_set():
                    break
                if ev.type == ecodes.EV_KEY and ev.code in wanted and ev.value in (0, 1):
                    hub.broadcast({"type": "btn", "name": wanted[ev.code], "code": codes[ev.code],
                                   "down": bool(ev.value), "t": time.time()})
        except OSError as e:                      # unplugged
            print(f"{name}: lost: {e}", file=sys.stderr, flush=True)
        finally:
            hub.state[name] = False
            try:
                dev.close()
            except Exception:
                pass
        stop.wait(RESCAN_S)


def accept_loop(srv, hub, stop):
    while not stop.is_set():
        try:
            conn, addr = srv.accept()
        except socket.timeout:
            continue
        except OSError:
            return
        hub.add(conn, addr)
        print(f"client {addr[0]}:{addr[1]}", file=sys.stderr, flush=True)


def listen(host, port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)
    srv.settimeout(0.5)
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--bind", action="append", help="address to bind (repeatable); default: "
                    f"{WIFI_IFACE} address + 127.0.0.1. Never 0.0.0.0.")
    a = ap.parse_args()
    binds = a.bind or [x for x in (iface_address(WIFI_IFACE), "127.0.0.1") if x]
    if "0.0.0.0" in binds:
        sys.exit("refusing to bind 0.0.0.0")
    stop = threading.Event()
    hub = Hub()
    for h in binds:
        srv = listen(h, a.port)
        threading.Thread(target=accept_loop, args=(srv, hub, stop), daemon=True).start()
        print(f"listening on {h}:{a.port}", file=sys.stderr, flush=True)
    for name, cfg in DEVICES.items():
        threading.Thread(target=device_loop, args=(name, cfg, hub, stop), daemon=True).start()
    seq = 0
    try:
        while True:
            time.sleep(HEARTBEAT_S)
            seq += 1
            hub.broadcast({"type": "hb", "seq": seq, "t": time.time(), "devices": dict(hub.state)})
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    main()
