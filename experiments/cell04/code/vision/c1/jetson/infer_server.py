#!/usr/bin/env python3
"""C1 offset inference server, runs ON the cell 04 Jetson under ~/team04/vision/ (KIT-ADR-010; pattern of devices/pedal_controller/jetson_server.py).

    POST /infer   {"stage": "grasp"|"pre_insert", "camera": "cam2", "jpeg_b64": "<cam2 frame, JPEG, base64>"}
               -> {"dx_mm","dy_mm","dz_mm","dyaw_deg","conf","ms","model","backend","stage"}
    GET  /health  -> {"ok", "backend", "model", "stages", "requests", "uptime_s", "providers"}

The laptop sends the cam2 frame it already grabbed: no cell token is ever needed on the Jetson, and the server never talks to the cell or the robot.
The answer is a tool-frame move that brings the arm back to the taught pose (geometry.py in this folder's parent). conf = exp(-exp(0.5 * logvar)).

Backend order (first that loads; --backend forces one):
  tensorrt  models/c1.engine, python `tensorrt` + `pycuda`            (UNTESTED here: versions on the Jetson are unverified)
  onnx      models/c1.onnx via onnxruntime: CUDA provider if present, else CPU (the TensorRT provider only with --ort-trt: it builds an engine at start)
  stub      no model or no runtime: conf 0.0 and zeros, so the laptop falls back to the goal-image servo (never an error for that reason)
Single-threaded request handling (one inference at a time, a lock around the backend), OMP/ORT threads capped at 2, runs under `nice -n 10`
(deploy.sh). Binds the Wi-Fi interface address and 127.0.0.1 (like the pedal server). stdlib only for the stub; numpy + cv2 (or PIL) for real backends.
Writes only under ~/team04/vision/ (logs/, and frames/ with --save-frames).
"""
from __future__ import annotations

import argparse
import base64
import binascii
import fcntl
import json
import os
import pathlib
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # preprocess.py sits next to the server on the Jetson, one folder up in the repo

PORT = 5591
WIFI_IFACE = "wlP1p1s0"
MAX_BODY = 6 * 1024 * 1024
DEFAULT_STAGES = ["grasp", "pre_insert"]


def iface_address(iface):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        return socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", iface.encode()[:15]))[20:24])
    except OSError:
        return None
    finally:
        s.close()


def conf_from_logvar(logvar):
    import math
    return math.exp(-math.exp(0.5 * max(-6.0, min(4.0, float(logvar)))))


# ----- backends: run(image (1,3,224,224) float32 [0,1], stage (1,S) float32) -> sequence of 5 floats; None for the stub
class Stub:
    name = "stub"
    providers = []

    def run(self, image, stage):
        return None


class Onnx:
    name = "onnx"

    def __init__(self, path, use_trt=False):
        import onnxruntime as ort
        avail = ort.get_available_providers()
        want = (["TensorrtExecutionProvider"] if use_trt else []) + ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.providers = [p for p in want if p in avail]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=self.providers)

    def run(self, image, stage):
        return self.sess.run(["out"], {"image": image, "stage": stage})[0][0]


class Trt:
    """TensorRT 10 engine through pycuda. UNTESTED (no Jetson access when written): any failure at load falls through to onnx."""
    name = "tensorrt"
    providers = ["TensorRT"]

    def __init__(self, path):
        import numpy as np
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
        import tensorrt as trt
        self.np, self.cuda = np, cuda
        eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(pathlib.Path(path).read_bytes())
        if eng is None:
            raise RuntimeError("engine did not deserialize (built with another TensorRT version?)")
        self.eng, self.ctx = eng, eng.create_execution_context()
        self.stream = cuda.Stream()
        self.io = []
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            shape, dt = tuple(eng.get_tensor_shape(n)), trt.nptype(eng.get_tensor_dtype(n))
            host = cuda.pagelocked_empty(shape, dt)
            dev = cuda.mem_alloc(host.nbytes)
            self.ctx.set_tensor_address(n, int(dev))
            self.io.append((n, eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT, host, dev))

    def run(self, image, stage):
        feeds = {"image": image, "stage": stage}
        for n, is_in, host, dev in self.io:
            if is_in:
                host[...] = feeds[n].astype(host.dtype).reshape(host.shape)
                self.cuda.memcpy_htod_async(dev, host, self.stream)
        self.ctx.execute_async_v3(self.stream.handle)
        out = None
        for n, is_in, host, dev in self.io:
            if not is_in:
                self.cuda.memcpy_dtoh_async(host, dev, self.stream)
                out = host
        self.stream.synchronize()
        return self.np.array(out).reshape(-1)


def load_backend(model_dir, force=None, use_trt=False, log=print):
    model_dir = pathlib.Path(model_dir)
    side = {"model": "none", "stages": DEFAULT_STAGES}
    sj = model_dir / "c1.json"
    if sj.is_file():
        side.update(json.loads(sj.read_text()))
    order = [force] if force else ["tensorrt", "onnx", "stub"]
    for b in order:
        try:
            if b == "tensorrt":
                if not (model_dir / "c1.engine").is_file():
                    raise FileNotFoundError("no c1.engine")
                return Trt(model_dir / "c1.engine"), side
            if b == "onnx":
                if not (model_dir / "c1.onnx").is_file():
                    raise FileNotFoundError("no c1.onnx")
                return Onnx(model_dir / "c1.onnx", use_trt), side
            if b == "stub":
                return Stub(), {**side, "model": "stub"}
        except Exception as e:  # missing runtime, missing file, bad engine: next backend
            log(f"backend {b} not available: {type(e).__name__}: {e}")
    return Stub(), {**side, "model": "stub"}


# ----- service
class Service:
    def __init__(self, backend, side, log=print, frames_dir=None):
        self.backend, self.side, self.log, self.frames_dir = backend, side, log, frames_dir
        self.stages = list(side.get("stages") or DEFAULT_STAGES)
        self.lock = threading.Lock()
        self.n, self.t0 = 0, time.time()
        self.model_name = "stub" if backend.name == "stub" else f"{side.get('model', 'c1')}:{backend.name}"

    def health(self):
        return {"ok": True, "backend": self.backend.name, "model": self.model_name, "stages": self.stages, "requests": self.n,
                "uptime_s": round(time.time() - self.t0, 1), "providers": getattr(self.backend, "providers", [])}

    def infer(self, req):
        t0 = time.perf_counter()
        if not isinstance(req, dict):
            raise ValueError("body must be a JSON object")
        stage, cam = req.get("stage"), req.get("camera", "cam2")
        if stage not in self.stages:
            raise ValueError(f"stage must be one of {self.stages}")
        if cam != "cam2":
            raise ValueError("camera must be cam2")
        try:
            jpeg = base64.b64decode(req.get("jpeg_b64") or "", validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("jpeg_b64 is not valid base64")
        if jpeg[:2] != b"\xff\xd8":
            raise ValueError("jpeg_b64 is not a JPEG")
        with self.lock:
            self.n += 1
            if self.backend.name == "stub":
                out = {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0, "conf": 0.0}
            else:
                import numpy as np
                import preprocess as pp
                x = pp.to_input(pp.crop_cam2_u8(pp.decode_jpeg(jpeg)))
                s = pp.stage_onehot(stage, self.stages)
                o = np.asarray(self.backend.run(x, s), dtype=float).reshape(-1)
                if o.size < 5 or not np.all(np.isfinite(o)):
                    raise RuntimeError("model output is not 5 finite numbers")
                out = {"dx_mm": float(o[0]), "dy_mm": float(o[1]), "dz_mm": float(o[2]), "dyaw_deg": float(o[3]), "conf": conf_from_logvar(o[4])}
            if self.frames_dir:
                (pathlib.Path(self.frames_dir) / f"{int(time.time() * 1000)}-{stage}.jpg").write_bytes(jpeg)
        out.update(ms=round((time.perf_counter() - t0) * 1000, 2), model=self.model_name, backend=self.backend.name, stage=stage)
        self.log(f"infer stage={stage} backend={self.backend.name} conf={out['conf']:.3f} d=({out['dx_mm']:+.2f},{out['dy_mm']:+.2f},{out['dz_mm']:+.2f}) mm "
                 f"{out['dyaw_deg']:+.2f} deg {out['ms']} ms")
        return out


def make_handler(svc):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):  # our own log line per request
            pass

        def send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/health":
                self.send(200, svc.health())
            else:
                self.send(404, {"error": "GET /health or POST /infer"})

        def do_POST(self):
            if self.path.split("?")[0] != "/infer":
                return self.send(404, {"error": "GET /health or POST /infer"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0 or n > MAX_BODY:
                    return self.send(413 if n > MAX_BODY else 400, {"error": "bad Content-Length"})
                req = json.loads(self.rfile.read(n))
                self.send(200, svc.infer(req))
            except (ValueError, json.JSONDecodeError) as e:
                self.send(400, {"error": str(e)})
            except Exception as e:
                svc.log(f"ERROR {type(e).__name__}: {e}")
                self.send(500, {"error": f"{type(e).__name__}: {e}"})
    return H


def serve(svc, binds, port):
    servers = []
    for b in binds:
        srv = HTTPServer((b, port), make_handler(svc))
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    return servers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    base = pathlib.Path(os.path.expanduser("~/team04/vision"))
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--models", default=str(base / "models"))
    ap.add_argument("--backend", choices=("tensorrt", "onnx", "stub"), default=None)
    ap.add_argument("--ort-trt", action="store_true", help="let onnxruntime use its TensorRT provider (builds an engine at start; memory!)")
    ap.add_argument("--bind", action="append", help="address to bind (repeatable); default the Wi-Fi interface address and 127.0.0.1")
    ap.add_argument("--logdir", default=str(base / "logs"))
    ap.add_argument("--save-frames", action="store_true", help="keep every received frame under ~/team04/vision/frames/ (disk!)")
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    pathlib.Path(a.logdir).mkdir(parents=True, exist_ok=True)
    logf = open(pathlib.Path(a.logdir) / "infer.log", "a", buffering=1)

    def log(msg):
        line = time.strftime("%Y-%m-%dT%H:%M:%S ") + msg
        print(line, flush=True)
        logf.write(line + "\n")

    frames = None
    if a.save_frames:
        frames = base / "frames"
        frames.mkdir(parents=True, exist_ok=True)
    backend, side = load_backend(a.models, a.backend, a.ort_trt, log)
    svc = Service(backend, side, log, frames)
    binds = a.bind or [x for x in (iface_address(WIFI_IFACE), "127.0.0.1") if x]
    serve(svc, binds, a.port)
    log(f"c1 infer server: backend {backend.name}, model {svc.model_name}, stages {svc.stages}, listening on {binds} port {a.port}")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
