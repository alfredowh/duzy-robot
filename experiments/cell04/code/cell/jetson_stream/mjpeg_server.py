#!/usr/bin/env python3
"""Low-rate MJPEG viewer of the two cell cameras (frames only, never moves the robot).

Runs on the cell Jetson, binds 127.0.0.1 only; reach it through an SSH tunnel.
Uses only the stdlib and cell_api; cv2 is used for downscaling when importable
(otherwise frames are passed through at full size).

  CELL_HOST=<gateway ip> CELL_TOKEN=<token> python3 mjpeg_server.py [--fps 1] [--max-width 960]
                                                     [--pause-file PATH] [--port 8090]

Endpoints: /  (page with both cams, live stats, rate buttons)   /cam1.mjpg  /cam2.mjpg
           /cam1.jpg /cam2.jpg (last frame)   /stats.json   /set?fps=2 (changes the rate)
The token is read from the environment only and never written anywhere.
"""
import argparse, collections, json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from cell_api import Cell

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

CAMS = ("cam1", "cam2")
FPS_CHOICES = (0.2, 0.5, 1, 2, 5)


class Grabber(threading.Thread):
    def __init__(self, cam, cell, cfg):
        super().__init__(daemon=True)
        self.cam, self.cell, self.cfg = cam, cell, cfg
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.t_frame = None          # monotonic time the last frame arrived
        self.grab_ms = None
        self.bytes_raw = 0
        self.times = collections.deque(maxlen=64)
        self.error = None
        self.paused = False

    def scale(self, raw):
        if cv2 is None:
            return raw
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return raw
        h, w = img.shape[:2]
        mw = self.cfg["max_width"]
        if w > mw:
            img = cv2.resize(img, (mw, int(h * mw / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else raw

    def run(self):
        nxt = time.monotonic()
        while True:
            pf = self.cfg["pause_file"]
            self.paused = bool(pf and os.path.exists(pf))
            if self.paused:
                time.sleep(0.25)
                nxt = time.monotonic()
                continue
            now = time.monotonic()
            if now < nxt:
                time.sleep(min(0.1, nxt - now))
                continue
            t0 = time.monotonic()
            try:
                raw = self.cell.image(self.cam)
                t1 = time.monotonic()
                jpg = self.scale(raw)
                with self.cond:
                    self.jpeg, self.bytes_raw = jpg, len(raw)
                    self.grab_ms = (t1 - t0) * 1000
                    self.t_frame = time.monotonic()
                    self.times.append(self.t_frame)
                    self.seq += 1
                    self.error = None
                    self.cond.notify_all()
            except Exception as e:  # keep running, show the error in stats
                self.error = f"{type(e).__name__}: {e}"[:200]
                time.sleep(1.0)
            # next grab: one period after the start of this one (never faster than the link)
            nxt = max(t0 + 1.0 / self.cfg["fps"], time.monotonic())

    def stats(self):
        now = time.monotonic()
        with self.cond:
            ts = [t for t in self.times if now - t <= 10.0]
            fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) >= 2 and ts[-1] > ts[0] else 0.0
            return {
                "fps_10s": round(fps, 2),
                "frames": self.seq,
                "age_ms": None if self.t_frame is None else round((now - self.t_frame) * 1000),
                "grab_ms": None if self.grab_ms is None else round(self.grab_ms),
                "jpeg_bytes": len(self.jpeg) if self.jpeg else 0,
                "raw_bytes": self.bytes_raw,
                "paused": self.paused,
                "error": self.error,
            }


PAGE = """<!doctype html><meta charset=utf-8><title>cell04 cameras</title>
<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:8px}
.row{display:flex;gap:8px;flex-wrap:wrap}.c{flex:1 1 480px}img{width:100%;background:#000}
button{margin-right:4px}button.on{background:#4a8;color:#000}.s{font:13px monospace}</style>
<div>target rate per camera: <span id=btns></span> <span class=s id=cur></span></div>
<div class=row>
<div class=c><b>cam1</b> <span class=s id=s1></span><img src=/cam1.mjpg></div>
<div class=c><b>cam2</b> <span class=s id=s2></span><img src=/cam2.mjpg></div></div>
<script>
const ch=[0.2,0.5,1,2,5],b=document.getElementById('btns');
ch.forEach(f=>{const e=document.createElement('button');e.textContent=f+' fps';e.onclick=()=>fetch('/set?fps='+f).then(poll);e.dataset.f=f;b.appendChild(e)});
const q=new URLSearchParams(location.search);if(q.get('fps'))fetch('/set?fps='+q.get('fps'));
function fmt(s){return s.error?('ERROR '+s.error):((s.paused?'PAUSED ':'')+'fps(10s) '+s.fps_10s+' | age '+s.age_ms+' ms | grab '+s.grab_ms+' ms | '+Math.round(s.jpeg_bytes/1024)+' kB shown / '+Math.round(s.raw_bytes/1024)+' kB raw | frames '+s.frames)}
function poll(){fetch('/stats.json').then(r=>r.json()).then(j=>{
 document.getElementById('s1').textContent=fmt(j.cam1);document.getElementById('s2').textContent=fmt(j.cam2);
 document.getElementById('cur').textContent='(set '+j.fps+' fps'+(j.pause_file?', pause file '+j.pause_file:'')+')';
 [...b.children].forEach(e=>e.className=(+e.dataset.f==j.fps)?'on':'')}).catch(()=>{})}
poll();setInterval(poll,1000);
</script>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=1.0, help="frames per second per camera")
    ap.add_argument("--max-width", type=int, default=960)
    ap.add_argument("--pause-file", default=None, help="while this file exists no frames are grabbed")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default=os.environ.get("CELL_HOST", "127.0.0.1"))
    a = ap.parse_args()
    cfg = {"fps": max(0.1, min(a.fps, 5.0)), "max_width": a.max_width, "pause_file": a.pause_file}
    token = os.environ["CELL_TOKEN"]
    grabbers = {c: Grabber(c, Cell(a.host, token), cfg) for c in CAMS}
    for g in grabbers.values():
        g.start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            p = u.path
            if p == "/":
                return self._send(200, "text/html; charset=utf-8", PAGE.encode())
            if p == "/stats.json":
                d = {c: g.stats() for c, g in grabbers.items()}
                d["fps"], d["max_width"], d["pause_file"] = cfg["fps"], cfg["max_width"], cfg["pause_file"]
                return self._send(200, "application/json", json.dumps(d).encode())
            if p == "/set":
                try:
                    cfg["fps"] = max(0.1, min(float(parse_qs(u.query)["fps"][0]), 5.0))
                except Exception:
                    return self._send(400, "text/plain", b"use /set?fps=0.1..5")
                return self._send(200, "text/plain", f"fps={cfg['fps']}".encode())
            c = p.strip("/").split(".")[0]
            if c in grabbers and p.endswith(".jpg"):
                g = grabbers[c]
                if g.jpeg is None:
                    return self._send(503, "text/plain", b"no frame yet")
                return self._send(200, "image/jpeg", g.jpeg)
            if c in grabbers and p.endswith(".mjpg"):
                g = grabbers[c]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with g.cond:
                            g.cond.wait_for(lambda: g.seq != last, timeout=30)
                            if g.seq == last:
                                continue
                            last, jpg = g.seq, g.jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                        self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            self._send(404, "text/plain", b"not found")

    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
