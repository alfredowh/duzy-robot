#!/usr/bin/env python3
"""The C1 inference server (code/vision/c1/jetson/infer_server.py) PLUS POST /detect for the C2 detector, in the same process and port (5591).

    python3 infer_server_c2.py [same options as infer_server.py]

POST /infer and GET /health behave exactly as in infer_server.py ("health" gains a "c2" entry); POST /detect is c2_detect.py's API.
The two files infer_server.py + preprocess.py (C1) and this one + c2_detect.py sit in ONE folder on the Jetson (~/team04/vision/): 60_deploy_jetson.sh
copies them. The C1 file is not edited: this wrapper imports it and adds the route. Runs on the host (stub / numpy+cv2 only) or inside the
organisers' TensorRT / onnxruntime container (real backends).
"""
from __future__ import annotations

import os
import pathlib
import sys
import threading
import time
from http.server import HTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_up = list(HERE.parents)
if len(_up) > 2:  # repo layout (tests); on the Jetson (also in the container: /team04/vision) the C1 files sit next to this one
    sys.path.insert(0, str(_up[2] / "c1" / "jetson"))
    sys.path.insert(0, str(_up[2] / "c1"))
import infer_server as base  # noqa: E402
import c2_detect as c2  # noqa: E402


def make_handler(svc, dsvc):
    B = base.make_handler(svc)

    class H(B):
        def do_GET(self):
            if self.path.split("?")[0] == "/health":
                h = svc.health()
                h["c2"] = dsvc.health()
                return self.send(200, h)
            return super().do_GET()

        def do_POST(self):
            if self.path.split("?")[0] != "/detect":
                return super().do_POST()
            import json
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0 or n > base.MAX_BODY:
                    return self.send(413 if n > base.MAX_BODY else 400, {"error": "bad Content-Length"})
                self.send(200, dsvc.detect(json.loads(self.rfile.read(n))))
            except (ValueError, json.JSONDecodeError) as e:
                self.send(400, {"error": str(e)})
            except Exception as e:
                dsvc.log(f"ERROR {type(e).__name__}: {e}")
                self.send(500, {"error": f"{type(e).__name__}: {e}"})
    return H


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    home = pathlib.Path(os.path.expanduser("~/team04/vision"))
    ap.add_argument("--port", type=int, default=base.PORT)
    ap.add_argument("--models", default=str(home / "models"))
    ap.add_argument("--backend", choices=("tensorrt", "onnx", "stub"), default=None, help="C1 backend (C2 uses onnx or stub)")
    ap.add_argument("--ort-trt", action="store_true")
    ap.add_argument("--bind", action="append")
    ap.add_argument("--logdir", default=str(home / "logs"))
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    pathlib.Path(a.logdir).mkdir(parents=True, exist_ok=True)
    logf = open(pathlib.Path(a.logdir) / "infer.log", "a", buffering=1)

    def log(msg):
        line = time.strftime("%Y-%m-%dT%H:%M:%S ") + msg
        print(line, flush=True)
        logf.write(line + "\n")

    backend, side = base.load_backend(a.models, a.backend, a.ort_trt, log)
    svc = base.Service(backend, side, log)
    det, dside = c2.load_detector(a.models, log)
    dsvc = c2.DetectService(det, dside, log)
    binds = a.bind or [x for x in (base.iface_address(base.WIFI_IFACE), "127.0.0.1") if x]
    for b in binds:
        srv = HTTPServer((b, a.port), make_handler(svc, dsvc))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"c1+c2 server: c1 {svc.model_name}, c2 {dsvc.model_name}, listening on {binds} port {a.port}")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
