#!/usr/bin/env python3
"""ONNX (local onnxruntime) vs the Jetson server (engine or onnx backend) on 20 images, tolerance 1 %.

    ~/venvs/ml/bin/python compare_onnx_engine.py --model c1 --onnx local-only/models/c1/c1.onnx --images <dir of >=20 cam2 JPEGs> \
        [--server http://cell04-jetson:5591] [--n 20] [--stage grasp] [--dry-run]
    ~/venvs/ml/bin/python compare_onnx_engine.py --model c2 --onnx local-only/models/c2/c2.onnx --images <dir>

c1: per image the vector (dx_mm, dy_mm, dz_mm, dyaw_deg) from onnxruntime (c1/preprocess.py + the sidecar's stages) and from POST /infer must agree:
    max abs diff <= 1 % of max(max |reference|, 0.5) (the 0.5 floor avoids a division by ~0 for a near-zero correction).
c2: per image the detections from onnxruntime (c2_detect.py decode) and from POST /detect: same count per class at conf 0.3, and per matched pair
    (sorted by score) score diff <= 0.01 and box coordinates within 1 % of the image width.
The server's answer "backend" must be "tensorrt" for the engine check (c1) / any real backend for c2; "stub" fails. Exit 0 all within tolerance,
1 out of tolerance, 2 MISSING (images, model, server unreachable). --dry-run prints the plan and exits 0. Needs numpy, cv2, onnxruntime (venv ml).
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(VISION / "c1"))


def post(server, path, body, timeout=10):
    req = urllib.request.Request(server.rstrip("/") + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def within_c1(ref, got, tol=0.01, floor=0.5):
    scale = max(max(abs(v) for v in ref), floor)
    return max(abs(a - b) for a, b in zip(ref, got)) <= tol * scale


def within_c2(ref, got, width, tol=0.01):
    from collections import Counter
    if Counter(d["cls"] for d in ref) != Counter(d["cls"] for d in got):
        return False
    for a, b in zip(sorted(ref, key=lambda d: -d["score"]), sorted(got, key=lambda d: -d["score"])):
        if a["cls"] != b["cls"] or abs(a["score"] - b["score"]) > 0.01:
            return False
        if max(abs(x - y) for x, y in zip(a["box_xyxy"], b["box_xyxy"])) > tol * width:
            return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("c1", "c2"), required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--server", default="http://cell04-jetson:5591")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--stage", default="grasp")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    imgs = sorted(pathlib.Path(a.images).glob("*.jpg"))[: a.n] if pathlib.Path(a.images).is_dir() else []
    print(f"[compare] {a.model}: onnx {a.onnx} vs {a.server}, {len(imgs)} image(s) from {a.images}, tolerance 1 %")
    if a.dry_run:
        print("[compare] dry-run: nothing called")
        return 0
    if len(imgs) < a.n:
        print(f"MISSING: {a.n} JPEG images in {a.images} (found {len(imgs)}) - do copy held-out cam2 frames there (stage 11 output, or the c1 dataset images/)", file=sys.stderr)
        return 2
    if not pathlib.Path(a.onnx).is_file():
        print(f"MISSING: {a.onnx} - do run the training stage ({'41' if a.model == 'c1' else '40'}) and bring the model back", file=sys.stderr)
        return 2
    import numpy as np
    bad = 0
    if a.model == "c1":
        import onnxruntime as ort
        import preprocess as pp
        sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        stages = ["grasp", "pre_insert"]
    else:
        import cv2
        import c2_detect as c2
        det = c2.OnnxDetector(a.onnx)
        side = json.loads(pathlib.Path(a.onnx).with_name("c2.json").read_text()) if pathlib.Path(a.onnx).with_name("c2.json").is_file() else {}
        classes = side.get("classes") or c2.DEFAULT_CLASSES
    for p in imgs:
        jpeg = p.read_bytes()
        b64 = base64.b64encode(jpeg).decode()
        try:
            if a.model == "c1":
                got = post(a.server, "/infer", {"stage": a.stage, "camera": "cam2", "jpeg_b64": b64})
                x = pp.to_input(pp.crop_cam2_u8(pp.decode_jpeg(jpeg)))
                o = np.asarray(sess.run(["out"], {"image": x, "stage": pp.stage_onehot(a.stage, stages)})[0][0], float)
                ref, vec = list(o[:4]), [got["dx_mm"], got["dy_mm"], got["dz_mm"], got["dyaw_deg"]]
                ok = got.get("backend") == "tensorrt" and within_c1(ref, vec)
            else:
                got = post(a.server, "/detect", {"camera": "cam2", "jpeg_b64": b64})
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                chw, r = c2.letterbox(img, det.size)
                ref = c2.decode(det.run(chw), r, (img.shape[1], img.shape[0]), classes)
                ok = got.get("backend") != "stub" and within_c2(ref, got["detections"], img.shape[1])
        except Exception as e:
            print(f"MISSING: a reachable server at {a.server} ({type(e).__name__}: {e}) - do run 60_deploy_jetson.sh and check 'ssh cell04-jetson' / the Wi-Fi", file=sys.stderr)
            return 2
        print(f"  {p.name}: {'ok' if ok else 'OUT OF TOLERANCE'} (backend {got.get('backend')})")
        bad += 0 if ok else 1
    print(f"[compare] {len(imgs) - bad}/{len(imgs)} within 1 %")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
