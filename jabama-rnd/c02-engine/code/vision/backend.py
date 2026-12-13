"""Runtime backend switch (KIT-ADR-015 amendment 1): the same vision / adaptive / VLA code drives the real cell 04 or the Isaac Sim SimCell.

One switch: env VISION_BACKEND=cell|sim (default cell), or `--backend` where a CLI has it (add_cli / apply_cli write the env var BEFORE the
modules that read the stream URL are imported, so subprocesses inherit it).

    cell  control: cell_api.Cell(CELL_HOST or 192.168.252.29, CELL_TOKEN, port 5560)
          frames:  the Jetson stream http://127.0.0.1:8091 (CAM_STREAM overrides it)
    sim   control: the SimCell, cell_api ZMQ protocol (code/cell/forgisx-cell-api/cell_api/protocol.py), tcp://SIM_HOST:SIM_PORT,
                   token SIM_TOKEN (defaults 127.0.0.1, 5561, "sim"; agreed with the sim-world session 2026-12-13)
          frames:  the SimCell frame server, the Jetson stream's HTTP shape: /stats.json {"cam1": {"frames", "age_ms"}, "cam2": ...},
                   /cam1.jpg 960x600, /cam2.jpg 1024x768; http://SIM_HOST:SIM_STREAM_PORT (default 8092; SIM_CAM_STREAM overrides it)
          tunnel:  ssh -N -L 5561:127.0.0.1:5561 -L 8092:127.0.0.1:8092 vision-servo-l40s

Fail closed in sim: importing this module with VISION_BACKEND=sim removes CELL_TOKEN and CELL_HOST from os.environ (a constructor that was
not switched to backend.cell() then dies with a KeyError instead of reaching the arm, and child processes never see the real token);
CAM_STREAM is ignored; an endpoint that is the real cell's address is refused. guard.py is backend-independent: the same box, max jump and
fingertip floor apply to both.

Data: tag() / label() put "-sim" into run folder names, stamp() adds "backend" to log records, state_dir_suffix() keeps the learning state
(prior, rounds, Jacobians, put-back refs) of the sim apart from the real arm's, so sim episodes never mix silently with real ones.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import urllib.request

BACKENDS = ("cell", "sim")
ENV = "VISION_BACKEND"
REAL_HOST, REAL_PORT, REAL_STREAM = "192.168.252.29", 5560, "http://127.0.0.1:8091"
SIM_DEFAULTS = {"SIM_HOST": "127.0.0.1", "SIM_PORT": "5561", "SIM_STREAM_PORT": "8092", "SIM_TOKEN": "sim"}
SIM_TUNNEL = "ssh -N -L 5561:127.0.0.1:5561 -L 8092:127.0.0.1:8092 vision-servo-l40s"
CELL_API = pathlib.Path(__file__).resolve().parents[1] / "cell" / "forgisx-cell-api"
REFS = pathlib.Path(__file__).resolve().parent / "autorun" / "refs"


class BackendError(RuntimeError):
    pass


def name() -> str:
    v = (os.environ.get(ENV) or "cell").strip().lower()
    if v not in BACKENDS:
        raise BackendError(f"{ENV}={v!r}: must be one of {', '.join(BACKENDS)}")
    return v


def is_sim() -> bool:
    return name() == "sim"


def _enforce() -> None:
    """sim: the real cell's token and host must not be reachable from this process or its children"""
    if is_sim():
        for k in ("CELL_TOKEN", "CELL_HOST"):
            os.environ.pop(k, None)


def select(value: str | None) -> str:
    """set the backend for this process and its children (None keeps the environment's)"""
    if value is not None:
        os.environ[ENV] = value
    n = name()
    _enforce()
    return n


def add_cli(ap, default=None):
    ap.add_argument("--backend", choices=BACKENDS, default=default,
                    help=f"cell (real cell 04) or sim (Isaac Sim SimCell); default env {ENV} or cell (KIT-ADR-015 am.1)")
    return ap


def apply_cli(a) -> str:
    return select(getattr(a, "backend", None))


def preparse(argv=None) -> str:
    """read --backend from argv before the heavy imports (the stream URL is read at import time) and apply it"""
    argv = sys.argv[1:] if argv is None else argv
    v = None
    for i, x in enumerate(argv):
        if x == "--backend" and i + 1 < len(argv):
            v = argv[i + 1]
        elif x.startswith("--backend="):
            v = x.split("=", 1)[1]
    return select(v)


def _sim(key: str) -> str:
    return os.environ.get(key) or SIM_DEFAULTS[key]


def endpoint(port: int | None = None, host: str | None = None) -> dict:
    """{"backend", "host", "port", "token"} of the control endpoint; host/port override the default for the cell backend only"""
    if is_sim():
        h, p = _sim("SIM_HOST"), int(_sim("SIM_PORT"))
        if h == REAL_HOST or (p == REAL_PORT and h not in ("127.0.0.1", "localhost")):
            raise BackendError(f"sim endpoint {h}:{p} looks like the real cell: refused (set SIM_HOST / SIM_PORT)")
        return {"backend": "sim", "host": h, "port": p, "token": _sim("SIM_TOKEN")}
    token = os.environ.get("CELL_TOKEN")
    if not token:
        raise BackendError("CELL_TOKEN is not set (set -a; . ~/.config/forgis/cell.env; set +a)")
    return {"backend": "cell", "host": os.environ.get("CELL_HOST") or host or REAL_HOST, "port": int(port or REAL_PORT), "token": token}


def cell(timeout_s: float = 10.0, port: int | None = None, host: str | None = None, **kw):
    """a cell_api-compatible client: the real cell or the SimCell (same protocol, same class)"""
    ep = endpoint(port, host)
    if str(CELL_API) not in sys.path:
        sys.path.insert(0, str(CELL_API))
    from cell_api import Cell
    return Cell(ep["host"], ep["token"], port=ep["port"], timeout_s=timeout_s, **kw)


def child_args(port: int | None = None, host: str | None = None) -> list[str]:
    """--host/--port for a child tool that takes them (cell/tools/replay.py)"""
    ep = endpoint(port, host)
    return ["--host", ep["host"], "--port", str(ep["port"])]


def child_env(env: dict | None = None) -> dict:
    """environment for a child that builds its own Cell: sim -> CELL_TOKEN is the sim token, CELL_HOST the sim host (never the real ones)"""
    e = dict(os.environ if env is None else env)
    e[ENV] = name()
    if is_sim():
        ep = endpoint()
        e["CELL_TOKEN"], e["CELL_HOST"] = ep["token"], ep["host"]
        e.pop("CAM_STREAM", None)
    return e


def stream_url() -> str:
    if is_sim():
        return os.environ.get("SIM_CAM_STREAM") or f"http://{_sim('SIM_HOST')}:{_sim('SIM_STREAM_PORT')}"
    return os.environ.get("CAM_STREAM") or REAL_STREAM


class HttpFrames:
    """the frame source for cam1 / cam2: the Jetson stream or the SimCell frame server (same HTTP shape)"""

    def __init__(self, base: str | None = None, timeout_s: float = 5.0):
        self.base, self.timeout = (base or stream_url()).rstrip("/"), timeout_s

    def stats(self) -> dict:
        with urllib.request.urlopen(f"{self.base}/stats.json", timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def jpeg(self, cam: str) -> bytes:
        with urllib.request.urlopen(f"{self.base}/{cam}.jpg", timeout=self.timeout) as r:
            return r.read()

    def fresh_jpeg(self, cam: str, min_new: int = 2, timeout_s: float = 25.0, poll_s: float = 0.3):
        """JPEG captured after this call started (the counter advanced by min_new) -> (bytes, meta). Raises TimeoutError."""
        n0 = self.stats()[cam]["frames"]
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            s = self.stats()[cam]
            if s["frames"] >= n0 + min_new:
                return self.jpeg(cam), {"frames": s["frames"], "age_ms": s.get("age_ms"), "waited_s": round(time.time() - t0, 1),
                                        "backend": name()}
            time.sleep(poll_s)
        raise TimeoutError(f"{cam}: no fresh frame within {timeout_s} s ({self.base})")


def frames(base: str | None = None) -> HttpFrames:
    return HttpFrames(base)


# ---------------------------------------------------------------- data tagging
def tag() -> str:
    """'' (cell) or '-sim': goes into run folder names"""
    return "-sim" if is_sim() else ""


def label(kind: str) -> str:
    """'adaptive' -> 'adaptive' or 'adaptive-sim'"""
    return kind + tag()


def state_dir_suffix() -> str:
    """suffix of local-only learning-state folders (adaptive, jacobians, pose): the sim never writes the real arm's state"""
    return tag()


def stamp(rec: dict) -> dict:
    """the record with "backend" set (every log line of a run records it)"""
    rec.setdefault("backend", name())
    return rec


def source(default: str = "real") -> str:
    """the `source` field of VLA / C1 dataset samples: 'sim' or the given real source name"""
    return "sim" if is_sim() else default


def ref_image(stem: str, refs: pathlib.Path = REFS) -> pathlib.Path:
    """per-backend reference image refs/<stem>_<backend>.jpg; the cell backend falls back to refs/<stem>.jpg (the measured original).
    WORKSPACE_REF overrides it for workspace_clear (cam1_clear)."""
    if stem == "cam1_clear" and os.environ.get("WORKSPACE_REF"):
        return pathlib.Path(os.environ["WORKSPACE_REF"])
    p = pathlib.Path(refs) / f"{stem}_{name()}.jpg"
    if p.is_file() or is_sim():
        return p
    return pathlib.Path(refs) / f"{stem}.jpg"


def cam1_params(check: str, defaults: dict) -> dict:
    """per-backend ROIs, thresholds and reference files of a cam1 pixel check (coordinator decision 2026-12-13, one code path):
    cell -> `defaults` (the module's own constants and files, unchanged); sim -> refs/sim/roi_sim.json[check] over `defaults`, file
    names resolved in refs/sim/ (REFS_DIR). A sim without that file or that section raises BackendError: fail closed, never the real
    camera's ROIs on a render. check: "seg_check" (c02 S0, holder_numeric) | "holder_column" (op_check)."""
    if not is_sim():
        return dict(defaults)
    p = REFS / name() / f"roi_{name()}.json"
    if not p.is_file():
        raise BackendError(f"no cam1 ROI file for backend {name()}: {p} (fail closed)")
    sec = json.loads(p.read_text()).get(check)
    if not isinstance(sec, dict):
        raise BackendError(f"{p}: no section {check!r} (fail closed)")
    out = dict(defaults)
    out.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in sec.items() if not k.startswith("_")})
    out["REFS_DIR"] = str(p.parent)
    return out


def describe() -> str:
    try:
        ep = endpoint()
        where = f"{ep['host']}:{ep['port']}"
    except BackendError as e:
        where = f"(no endpoint: {e})"
    return f"backend {name()}: control {where}, frames {stream_url()}"


_enforce()
