"""Fresh frames from BB's Jetson stream (http://127.0.0.1:8091): the stream runs at ~0.3-0.5 fps per camera and a frame can be
2-8 s old, so after a stop we wait until the camera's frame counter has advanced by 2 (a frame captured after the stop) before
using it (2026-12-13: two different stops returned the same stale cam1 frame)."""
import json, os, pathlib, sys, time, urllib.request

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  # code/vision, appended (no shadowing)
import backend  # noqa: E402  (KIT-ADR-015 am.1: Jetson stream or SimCell frame server, same HTTP shape)

STREAM = backend.stream_url()


def stats():
    return json.load(urllib.request.urlopen(f"{STREAM}/stats.json", timeout=5))


def fresh_jpeg(cam, min_new=2, timeout_s=25.0):
    """JPEG of `cam` captured after this call started (counter advanced by min_new). Raises TimeoutError."""
    n0 = stats()[cam]["frames"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        s = stats()[cam]
        if s["frames"] >= n0 + min_new:
            return urllib.request.urlopen(f"{STREAM}/{cam}.jpg", timeout=5).read(), {"frames": s["frames"], "age_ms": s["age_ms"], "waited_s": round(time.time() - t0, 1),
                                                                             "backend": backend.name()}
        time.sleep(0.3)
    raise TimeoutError(f"{cam}: no fresh frame within {timeout_s} s")
