"""Serve a cell camera as a local MJPEG stream, so m3t_port_tracker's opencv camera mode can track it live.

The cell gives one JPEG per request (cell API image()). OpenCV's VideoCapture (FFmpeg) opens an HTTP MJPEG stream,
so this relays the cell's JPEGs unchanged (no re-encoding) at http://127.0.0.1:8090/<camera>.mjpg. Reads only.

    uv run --project $CELLAPI python cell_mjpeg_bridge.py --camera cam1      # leave it running

Check it in a browser: http://127.0.0.1:8090/cam1.mjpg  (or /cam1.jpg for one frame).
Each frame is the newest one from the cell. The tracker must read faster than the bridge sends, or frames queue up
in the network buffers (measured: ~95 frames) and the tracker runs behind: --max-fps caps the sending rate.
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cell_cam

BOUNDARY = "frame"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="cam1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--max-fps", type=float, default=10.0,
                    help="cap on frames sent per client; keep it below the tracker's rate")
    a = ap.parse_args()
    cell = cell_cam.connect()
    lock = threading.Lock()
    stats = {"n": 0, "t": time.perf_counter(), "ms": 0.0}

    def latest_jpeg(camera):
        with lock:  # one request to the cell at a time
            _, meta, jpeg = cell_cam.grab(cell, camera)
        stats["n"] += 1
        stats["ms"] = meta["call_ms"]
        now = time.perf_counter()
        if now - stats["t"] > 5:
            print(f"{stats['n'] / (now - stats['t']):.1f} fps from the cell, last call {stats['ms']:.0f} ms,"
                  f" {meta.get('width')}x{meta.get('height')}")
            stats["n"], stats["t"] = 0, now
        return jpeg

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.strip("/")
            camera, _, ext = path.partition(".")
            if ext not in ("mjpg", "jpg") or not camera:
                self.send_error(404, f"use /{a.camera}.mjpg or /{a.camera}.jpg")
                return
            if ext == "jpg":
                jpeg = latest_jpeg(camera)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            print(f"client {self.client_address[0]} streaming {camera}")
            period, t_last = 1.0 / max(a.max_fps, 0.1), 0.0
            try:
                while True:
                    wait = period - (time.perf_counter() - t_last)
                    if wait > 0:
                        time.sleep(wait)
                    t_last = time.perf_counter()
                    jpeg = latest_jpeg(camera)
                    self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                     f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                print(f"client {self.client_address[0]} left")

    srv = ThreadingHTTPServer((a.bind, a.port), Handler)
    print(f"serving http://{a.bind}:{a.port}/{a.camera}.mjpg  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
