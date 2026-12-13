#!/usr/bin/env python3
"""Sim-before-real gate (KIT-ADR-008 amendment 22, point 1): a real-arm run is refused unless the SAME plan passed in the Isaac Sim SimCell.

A plan = the entry point (rounds | c02_run) + the program's file contents + the normalised CLI arguments. Its sha256 names the record
local-only/vision/simgate/<plan-hash>.json (local-only of the MAIN checkout, like the adaptive state, so a sim run in one worktree and the
live run in another see the same records; env SIMGATE_DIR or VISION_LOCAL_ONLY override it). The record also holds the code sha (git HEAD
+ dirty flag), the sha256 of code/sim/world/cell04_world.yaml, the program's board and the world board, the result and timestamps.

    sim run  (VISION_BACKEND=sim, not --dry-run): record(...) at the end writes PASS or FAIL (the latest sim run of a plan wins)
    live run (VISION_BACKEND=cell, not --dry-run): require(...) before any connect; REFUSED (exit 3 at the caller) unless
        a PASS record exists for this plan hash, finished at most MAX_AGE_H ago, with the same code sha, a clean tree now and then,
        the same world sha and the same program / world board.
    dry run: check(...) only warns. There is no bypass flag.

PASS (rounds): rc 0 (every round a success) and no op in the run's adaptive_ops.jsonl with decision abort or jam (a retry that resolved
is allowed). PASS (c02_run): rc 0 (a stall flag exits 2 = not a pass).

Normalisation: backend, dry-run, output / state folders, capture flags, connection and confirmation flags are dropped (they do not change the
motion plan); a file or folder argument is replaced by the sha256 of its content; the program path by the program content hash.
SIM_ONLY flags (--no-op-check, --ws-write-refs, --insert-no-load-watch) are dropped too, because the cell refuses them: a live run can never
carry them, so keeping them in the hash would make every live run unreachable. They are recorded in the record (sim_only_flags) and shown
in the gate message. (Decision to confirm by the owner: see the vision-servo report of am.22.)

Dirty: tracked changes (git status --untracked-files=no) under code/, configs/ and programs/ of TASK-realization, without code/vision/results/
(generated pages). Untracked files (run folders, new programs) do not count; a program's own content is in the plan hash.

Standard library only (runs in ~/venvs/cell, ml and sim). Moves nothing.
    python simgate.py list                     # the records, newest first
    python simgate.py show <plan-hash>
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[1]
WORLD_YAML = TASK / "code" / "sim" / "world" / "cell04_world.yaml"
MAX_AGE_H = 3.0
SCHEMA = "simgate/1"
DIRTY_PATHS = ("code", "configs", "programs")
DIRTY_EXCLUDE = ("code/vision/results",)
FAIL_DECISIONS = ("abort", "jam")

# dropped from every entry: they choose the backend or a dry run, not the plan
STRIP_COMMON = {"backend", "dry_run"}
# flags the cell refuses (sim only): dropped from the hash, recorded in the record
SIM_ONLY = {"no_op_check", "ws_write_refs", "insert_no_load_watch"}
STRIP = {
    "rounds": {"set", "state_dir", "capture_refs", "capture_goal", "frames", "cam1", "dry_plug", "dry_contact_mm", "program"},
    "c02_run": {"yes", "host", "port", "supervisor_endpoint", "record_episode", "program", "program_id", "program_dir", "live", "recover",
                "jacobian", "accept_residual_mm", "lift_only", "out", "run_no"},
}
COMMAND = {
    "rounds": "VISION_BACKEND=sim code/vision/adaptive/cycle_adaptive.sh",
    "c02_run": "VISION_BACKEND=sim ~/venvs/cell/bin/python code/vision/solution/runtime/c02_run.py",
}


class SimGateRefused(Exception):
    pass


# ---------------------------------------------------------------- paths
def gate_dir() -> pathlib.Path:
    """local-only/vision/simgate of the MAIN checkout (servo.jacobian.local_only_root logic); SIMGATE_DIR or VISION_LOCAL_ONLY override it"""
    if os.environ.get("SIMGATE_DIR"):
        return pathlib.Path(os.environ["SIMGATE_DIR"])
    if os.environ.get("VISION_LOCAL_ONLY"):
        return pathlib.Path(os.environ["VISION_LOCAL_ONLY"]) / "vision" / "simgate"
    try:
        common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True,
                                text=True, check=True, timeout=10).stdout.strip()
        root = pathlib.Path(common).parent / "TASK-realization"
        if root.is_dir():
            return root / "local-only" / "vision" / "simgate"
    except (OSError, subprocess.SubprocessError):
        pass
    return TASK / "local-only" / "vision" / "simgate"


# ---------------------------------------------------------------- hashing
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha256(path) -> str:
    return sha256_bytes(pathlib.Path(path).read_bytes())


def dir_sha256(path) -> str:
    """content hash of every regular file under path (relative names + contents, sorted); __pycache__ and .pyc skipped"""
    p = pathlib.Path(path)
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts and x.suffix != ".pyc"):
        h.update(str(f.relative_to(p)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _norm_value(v):
    if isinstance(v, pathlib.Path):
        v = str(v)
    if isinstance(v, str) and v and ("/" in v or v.endswith((".jpg", ".png", ".json", ".yaml"))):
        p = pathlib.Path(v)
        for c in ((p,) if p.is_absolute() else (pathlib.Path.cwd() / p, TASK / p)):
            if c.is_file():
                return "file-sha256:" + file_sha256(c)
            if c.is_dir():
                return "dir-sha256:" + dir_sha256(c)
    if isinstance(v, (list, tuple)):
        return [_norm_value(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_value(x) for k, x in sorted(v.items())}
    if isinstance(v, float):
        return round(v, 9)
    return v


def normalise(entry: str, args) -> tuple[dict, dict]:
    """(args kept for the hash, sim-only flags that were set). args: an argparse Namespace or a dict of its vars"""
    if entry not in STRIP:
        raise ValueError(f"unknown entry {entry!r} (one of {', '.join(STRIP)})")
    d = dict(vars(args)) if not isinstance(args, dict) else dict(args)
    drop = STRIP_COMMON | STRIP[entry]
    sim_only = {k: d[k] for k in sorted(SIM_ONLY) if k in d and d[k] not in (None, False)}
    kept = {k: _norm_value(v) for k, v in sorted(d.items()) if k not in drop and k not in SIM_ONLY and not k.startswith("_")}
    return kept, sim_only


def plan(entry: str, args, program_dir) -> dict:
    kept, sim_only = normalise(entry, args)
    prog = pathlib.Path(program_dir).resolve()
    psha = dir_sha256(prog) if prog.is_dir() else None
    core = {"schema": SCHEMA, "entry": entry, "program_sha256": psha, "args": kept}
    h = sha256_bytes(json.dumps(core, sort_keys=True, default=str).encode())
    return {"hash": h, "entry": entry, "program": str(prog.relative_to(TASK)) if prog.is_relative_to(TASK) else str(prog),
            "program_sha256": psha, "args": kept, "sim_only_flags": sim_only}


# ---------------------------------------------------------------- state of the checkout and the world
def code_state(task=TASK) -> dict:
    """{"sha": HEAD, "dirty": bool, "dirty_files": [...]}; sha None when git fails (refused live)"""
    try:
        sha = subprocess.run(["git", "-C", str(task), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        spec = list(DIRTY_PATHS) + [f":(exclude){x}" for x in DIRTY_EXCLUDE]
        st = subprocess.run(["git", "-C", str(task), "status", "--porcelain", "--untracked-files=no", "--", *spec], capture_output=True,
                            text=True, check=True, timeout=60).stdout.splitlines()
        return {"sha": sha, "dirty": bool(st), "dirty_files": [s[3:] for s in st][:20]}
    except (OSError, subprocess.SubprocessError) as e:
        return {"sha": None, "dirty": True, "dirty_files": [], "error": f"{type(e).__name__}: {e}"}


def world_state(program_dir, world=None) -> dict:
    import board_ref
    wy = pathlib.Path(world) if world else WORLD_YAML
    out = {"world_yaml": str(wy), "world_sha256": file_sha256(wy) if wy.is_file() else None}
    try:
        pb, wb = board_ref.program_board(program_dir), board_ref.world_board(wy)
        out["program_board"] = {"xy": [round(v, 6) for v in pb["xy"]], "yaw_deg": round(pb["yaw_deg"], 4)}
        out["world_board"] = {"xy": [round(v, 6) for v in wb["xy"]], "yaw_deg": round(wb["yaw_deg"], 4)}
    except Exception as e:  # noqa: BLE001  (a missing board makes a live run refuse: the board fields will not match)
        out["board_error"] = f"{type(e).__name__}: {e}"
    return out


def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def sim_command(entry: str, argv) -> str:
    """the sim command for this plan: the same arguments, --backend dropped"""
    out, skip = [], False
    for x in argv or []:
        if skip:
            skip = False
            continue
        if x == "--backend":
            skip = True
            continue
        if x.startswith("--backend=") or x == "--yes":
            continue
        out.append(x)
    return f"{COMMAND[entry]} {shlex.join(out)}".strip()


def _log(rec: dict):
    try:
        d = gate_dir()
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "gate.jsonl", "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- the check
def check(entry: str, args, program_dir, argv=None, world=None, at=None, code=None) -> dict:
    """{"ok", "reasons", "plan", "record", "command"}; never raises for a missing record (ok False)"""
    p = plan(entry, args, program_dir)
    cmd = sim_command(entry, argv)
    f = gate_dir() / f"{p['hash']}.json"
    reasons, rec = [], None
    code = code or code_state()
    ws = world_state(program_dir, world)
    if code.get("sha") is None:
        reasons.append(f"git state unknown ({code.get('error')})")
    if code.get("dirty"):
        reasons.append(f"the tree is dirty (tracked changes under {', '.join(DIRTY_PATHS)}: {', '.join(code.get('dirty_files') or [])}): "
                       "commit first, then run the sim again")
    if not f.is_file():
        reasons.append(f"no sim record for this plan ({p['hash'][:12]})")
    else:
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError) as e:
            reasons.append(f"sim record unreadable ({e})")
    if rec is not None:
        if rec.get("result") != "PASS":
            reasons.append(f"the last sim run of this plan did not pass ({rec.get('result')}: {rec.get('why')})")
        t = at or now()
        try:
            fin = dt.datetime.fromisoformat(rec["finished"])
            age_h = (t - fin).total_seconds() / 3600.0
            if age_h > MAX_AGE_H:
                reasons.append(f"the sim pass is {age_h:.1f} h old (limit {MAX_AGE_H:g} h)")
            elif age_h < -0.01:
                reasons.append("the sim record is dated in the future")
        except (KeyError, ValueError, TypeError):
            reasons.append("the sim record has no valid finish time")
        rc_ = rec.get("code") or {}
        if rc_.get("dirty"):
            reasons.append("the sim run was made from a dirty tree")
        if code.get("sha") and rc_.get("sha") != code.get("sha"):
            reasons.append(f"code changed since the sim run (sim {str(rc_.get('sha'))[:10]}, now {code['sha'][:10]})")
        rw = rec.get("world") or {}
        if rw.get("world_sha256") != ws.get("world_sha256"):
            reasons.append("cell04_world.yaml changed since the sim run")
        for k in ("program_board", "world_board"):
            if rw.get(k) != ws.get(k):
                reasons.append(f"{k.replace('_', ' ')} changed since the sim run ({rw.get(k)} -> {ws.get(k)})")
    ok = not reasons
    return {"ok": ok, "reasons": reasons, "plan": p, "record": rec, "record_path": str(f), "command": cmd, "code": code, "world": ws}


def message(res: dict) -> str:
    p = res["plan"]
    lines = [f"sim-before-real gate (KIT-ADR-008 am.22): plan {p['hash'][:12]} ({p['entry']}, program {p['program']})"]
    if res["ok"]:
        r = res["record"]
        lines.append(f"  sim PASS at {r.get('finished')} ({r.get('sim_run_dir') or '-'}), code {str(r['code']['sha'])[:10]}"
                     + (f"; the sim run had sim-only flags {r.get('sim_only_flags')}" if r.get("sim_only_flags") else ""))
    else:
        lines += [f"  - {x}" for x in res["reasons"]]
        lines.append(f"  run this first: {res['command']}" + ("  (sim-only flags " + ", ".join("--" + k.replace("_", "-") for k in sorted(SIM_ONLY))
                     + " may be added; they are not part of the plan)" if p["entry"] == "rounds" else ""))
    return "\n".join(lines)


def require(entry: str, args, program_dir, argv=None, log=print) -> dict:
    """live entry point: returns the check result when allowed, raises SimGateRefused otherwise (logged either way)"""
    res = check(entry, args, program_dir, argv=argv)
    _log({"t": now().isoformat(timespec="seconds"), "event": "live_allowed" if res["ok"] else "live_refused", "plan": res["plan"]["hash"],
          "entry": entry, "reasons": res["reasons"], "code": res["code"].get("sha")})
    if not res["ok"]:
        exc = gate_dir() / f"exception-{res['plan']['hash']}.json"   # KIT-ADR-008 am.22 exceptions: one owner exception per plan, used once
        if exc.exists():
            info = json.loads(exc.read_text()); exc.rename(exc.with_suffix(".used.json"))
            _log({"t": now().isoformat(timespec="seconds"), "event": "live_owner_exception", "plan": res["plan"]["hash"], "entry": entry, "exception": info})
            log(f"simgate: OWNER EXCEPTION used once ({info.get('adr')}): " + "; ".join(res["reasons"]))
            return res
        raise SimGateRefused("REFUSED before any motion: " + message(res))
    log(message(res))
    return res


def warn_dry(entry: str, args, program_dir, argv=None, log=print) -> dict:
    res = check(entry, args, program_dir, argv=argv)
    if not res["ok"]:
        log("WARNING (dry run; a live run would be refused): " + message(res))
    else:
        log(message(res))
    return res


# ---------------------------------------------------------------- the sim record
def ops_verdict(ops_path, since: str | None = None) -> tuple[bool, list]:
    """(no abort / jam op, the failing ops) of an adaptive_ops.jsonl written since `since` (ISO, local)"""
    bad = []
    p = pathlib.Path(ops_path) if ops_path else None
    if p is None or not p.is_file():
        return True, bad
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if since and str(r.get("t", "")) < since[:19]:
            continue
        if str(r.get("decision", "")).lower() in FAIL_DECISIONS:
            bad.append({"op": r.get("op"), "decision": r.get("decision"), "round": r.get("round")})
    return not bad, bad


def begin(entry: str, args, program_dir) -> dict:
    """the state at the start of a sim run: the plan (the arguments before the run touches them), the code and the world that run"""
    return {"started": now().isoformat(timespec="seconds"), "plan": plan(entry, args, program_dir), "code": code_state(),
            "world": world_state(program_dir)}


def record(entry: str, args, program_dir, rc: int, start: dict, argv=None, run_dir=None, ops_path=None, extra=None) -> dict:
    """write the sim record of this plan (PASS / FAIL) and return it; the plan and the world are the ones of begin()"""
    p = start.get("plan") or plan(entry, args, program_dir)
    why = []
    if rc != 0:
        why.append(f"rc {rc}")
    if entry == "rounds":
        ok_ops, bad = ops_verdict(ops_path, since=start.get("started"))
        if not ok_ops:
            why.append(f"ops {bad[:5]}")
    rec = {"schema": SCHEMA, "plan_hash": p["hash"], "entry": entry, "program": p["program"], "program_sha256": p["program_sha256"],
           "args": p["args"], "sim_only_flags": p["sim_only_flags"], "argv": list(argv or []), "sim_command": sim_command(entry, argv),
           "code": start.get("code"), "world": start.get("world") or world_state(program_dir), "started": start.get("started"),
           "finished": now().isoformat(timespec="seconds"), "rc": rc, "result": "PASS" if not why else "FAIL", "why": "; ".join(why) or None,
           "sim_run_dir": str(run_dir) if run_dir else None, **(extra or {})}
    d = gate_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{p['hash']}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    tmp.replace(d / f"{p['hash']}.json")
    _log({"t": rec["finished"], "event": "sim_record", "plan": p["hash"], "entry": entry, "result": rec["result"], "why": rec["why"],
          "code": (rec["code"] or {}).get("sha")})
    return rec


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="sim-before-real gate records (KIT-ADR-008 am.22)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list")
    s = sp.add_parser("show")
    s.add_argument("plan_hash")
    a = ap.parse_args(argv)
    d = gate_dir()
    if a.cmd == "list":
        recs = sorted(d.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True) if d.is_dir() else []
        print(f"{d}: {len(recs)} record(s)")
        for f in recs:
            r = json.loads(f.read_text())
            print(f"{r.get('finished')}  {r.get('result'):4s}  {f.stem[:12]}  {r.get('entry'):8s}  {r.get('program')}  code {str((r.get('code') or {}).get('sha'))[:10]}"
                  f"{' DIRTY' if (r.get('code') or {}).get('dirty') else ''}  {r.get('why') or ''}")
        return 0
    m = [f for f in d.glob(f"{a.plan_hash}*.json")] if d.is_dir() else []
    if len(m) != 1:
        print(f"{len(m)} record(s) match {a.plan_hash}")
        return 2
    print(m[0].read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
