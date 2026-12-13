"""Isaac Sim renders of candidate waypoints WITHOUT moving the shared sim arm (KIT-ADR-008 am.20).

The shared sim (sim_server.py on 8092 + SimCell on 5561, lease token "sim") renders only where its one arm is; moving that arm for a
candidate would take the lease from the sim runner. So the candidates are rendered by a SECOND, headless sim_server.py on the same Brev
L40S, in a scratch copy of the code (~/trajplan-c12/TASK-realization, the scene's local-only/ linked to the shared one), on its own
ports (HTTP 127.0.0.1:8093, UDP 127.0.0.1:5571), as a --play program with --record --quit: the same scene, world yaml, calibrated
cameras, arm placement (T_fix @ FK) and plug carry as the shared sim, nothing of the shared sim is touched. Its tmux session on the
instance is `trajplan-render`; its log is <remote out>/run.log with the marker `DONE-trajplan-render rc=N`.

The candidate program replays the cycle in order (hover candidates with the gripper open, approach1, the grasp closes at grasp1 so the
plug carry attaches, pull_out, then the carried candidates), STEPS interpolation samples between stills, each still labelled
`cand <k> <cid>` (sim_server --still-label-prefix cand writes its cam1 / cam2 / overview jpgs as frames/<k>_<cam>.jpg). The PhysX
first-contact report (<name>_report.json) is mapped back to the candidate whose approach produced it.

    build_program(stills) -> (program dict, {k: cid})
    run_remote(program, local_out)      sync, start, wait for the DONE marker (polls the remote log), fetch frames + report + log
    images(local_out, k) -> {"cam1": jpeg, "cam2": jpeg, "overview": jpeg}
"""
from __future__ import annotations

import json
import pathlib
import shlex
import subprocess
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
HOST = "vision-servo-l40s"
REMOTE_ROOT = "~/trajplan-c12/TASK-realization"
SHARED_ROOT = "~/isaacsim-c12/TASK-realization"
PY = "~/isaacsim-c12/env/bin/python"
SESSION = "trajplan-render"
PORTS = ("127.0.0.1:8093", "127.0.0.1:5571")
STEPS = 4
SYNC = ("code/sim/world/", "code/sim/brev/", "configs/calibration/")
CAMS = ("cam1", "cam2", "overview")


def build_program(stills: list, name: str = "trajplan_candidates", steps: int = STEPS):
    """stills: [{"cid", "joints", "width"}] in replay order; a still with cid None is a pass-through pose (grasp, pull_out). Returns the
    sim_server program and {k: cid} of the still samples."""
    samples, kmap = [], {}
    prev = None
    for st in stills:
        q = np.asarray(st["joints"], float)
        w = float(st["width"])
        if prev is not None:
            q0, w0 = prev
            for t in np.linspace(0, 1, steps + 2)[1:-1]:
                samples.append({"k": len(samples), "label": "move", "joints_rad": [float(v) for v in q0 + (q - q0) * t],
                                "gripper_width_m": max(w0, w)})   # close only at the still, open at once
        k = len(samples)
        lab = f"cand {k} {st['cid']}" if st.get("cid") else str(st.get("label", "pass"))
        samples.append({"k": k, "label": lab, "joints_rad": [float(v) for v in q], "gripper_width_m": w})
        for _ in range(2 if st.get("cid") is None else 1):      # settle the carry at a pass-through pose
            samples.append({"k": len(samples), "label": "hold", "joints_rad": [float(v) for v in q], "gripper_width_m": w})
        if st.get("cid"):
            kmap[k] = st["cid"]
        prev = (q, w)
    return {"name": name, "rate_hz": 10, "samples": samples, "note": "trajplan candidate renders (KIT-ADR-008 am.20)"}, kmap


def _ssh(cmd, timeout=60):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST, cmd], capture_output=True, text=True,
                          timeout=timeout)


def sync_code():
    """copy the code the renderer needs into the scratch tree on the instance (never into the shared tree)"""
    _ssh(f"mkdir -p {REMOTE_ROOT}/code/sim {REMOTE_ROOT}/configs && ln -sfn {SHARED_ROOT}/local-only {REMOTE_ROOT}/local-only")
    for rel in SYNC:
        dst = f"{HOST}:{REMOTE_ROOT}/{rel}"
        _ssh(f"mkdir -p {REMOTE_ROOT}/{rel}")
        subprocess.run(["rsync", "-a", "--delete", "--exclude", "__pycache__", "--exclude", "programs/", str(TASK / rel) + "/", dst],
                       check=True, timeout=120)


def gpu_free_mib():
    r = _ssh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits")
    used, total = (int(v) for v in r.stdout.strip().split(","))
    return total - used


def run_remote(program: dict, local_out, tag: str, poll_s: float = 5.0, max_wait_s: float = 3600.0, log=print) -> dict:
    """render the program on the instance in a tmux session; returns {"rc", "seconds", "report", "out"}"""
    local_out = pathlib.Path(local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / "program.json").write_text(json.dumps(program))
    free = gpu_free_mib()
    if free < 8000:
        raise RuntimeError(f"Brev GPU has only {free} MiB free; a second renderer needs about 6-8 GB: not started")
    sync_code()
    rout = f"~/trajplan-c12/out/{tag}"
    _ssh(f"rm -rf {rout} && mkdir -p {rout}")
    subprocess.run(["scp", "-q", str(local_out / "program.json"), f"{HOST}:{rout}/program.json"], check=True, timeout=60)
    http, udp = PORTS
    cmd = (f"cd {REMOTE_ROOT} && OMNI_KIT_ACCEPT_EULA=YES {PY} code/sim/brev/sim_server.py --play {rout}/program.json --record {rout} "
           f"--quit --http {http} --udp {udp} --still-label-prefix cand > {rout}/run.log 2>&1; "
           f"echo DONE-trajplan-render rc=$? >> {rout}/run.log")
    _ssh(f"tmux kill-session -t {SESSION} 2>/dev/null; tmux new-session -d -s {SESSION} {shlex.quote(cmd)}")
    log(f"render: started tmux {SESSION} on {HOST}, log {rout}/run.log ({len(program['samples'])} samples)")
    t0 = time.time()
    rc = None
    while time.time() - t0 < max_wait_s:
        r = _ssh(f"grep -a -o 'DONE-trajplan-render rc=[0-9]*' {rout}/run.log | tail -1")
        if r.stdout.strip():
            rc = int(r.stdout.strip().rsplit("=", 1)[1])
            break
        time.sleep(poll_s)
    secs = round(time.time() - t0, 1)
    subprocess.run(["rsync", "-a", f"{HOST}:{rout}/", str(local_out) + "/", "--exclude", "*.mp4"], timeout=600)
    rep = local_out / f"{program['name']}_report.json"
    return {"rc": rc, "seconds": secs, "report": json.loads(rep.read_text()) if rep.exists() else None, "out": str(local_out)}


def images(local_out, k: int) -> dict | None:
    d = pathlib.Path(local_out) / "frames"
    out = {}
    for c in CAMS:
        f = d / f"{k:05d}_{c}.jpg"
        if not f.exists():
            return None
        out[c] = f.read_bytes()
    return out


def contacts_by_candidate(report: dict | None, kmap: dict) -> dict:
    """{cid: [ 'probe x object', ...]}: a PhysX first contact at sample k belongs to the first candidate still at or after k"""
    out = {}
    if not report:
        return out
    ks = sorted(kmap)
    for c in report.get("collisions_first_contact", []):
        k = int(c.get("k", -1))
        nxt = next((x for x in ks if x >= k), None)
        if nxt is not None:
            out.setdefault(kmap[nxt], []).append(f"{c.get('probe')} x {c.get('object')}")
    return out
