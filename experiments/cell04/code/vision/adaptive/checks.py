"""Per-operation checks of the adaptive round (KIT-ADR-008 am.5): code/vision/autorun/op_check.py through its CLI, built-in checks otherwise.

op_check.py (written by another agent) has the sub-commands grab, before_round, after_approach, after_grasp_pull, after_put_back, after_move,
report; exit code 0 proceed, 10 retry, 20 abort, 2 usage / internal error; the last stdout line is the JSON result; it appends to <set>/ops.jsonl
(this package writes its own records to <set>/adaptive_ops.jsonl so that op_check's history of the set stays its own). Measured facts it
documents and this round follows: the Jetson stream frames are up to ~5 s old (grab waits for 2 new frames); Cosmos FULL / EMPTY is right on
the lift_up frames (holder EMPTY) but wrong on lying or upright plugs at the hover, so after the put-back the numeric column test at the hover
(arm out of view) decides and Cosmos is a warning.

    oc = OpCheck(set_dir)                         # OP_CHECK=<path> re-points the script, OP_CHECK_PY the python
    oc.available
    oc.grab(tag, round)                           # -> {"cam1", "cam2", record} (fresh stills)
    oc.check("after_approach", round, attempt, cam2=..., goal=...)   # -> {"decision", "source", "evidence"}
    oc.check("after_grasp_pull", round, attempt, cam1=..., gripper={...})
    oc.check("after_put_back" | "before_round", round, attempt, cam1=...)

An op_check that fails (rc 2, no JSON, timeout) gives decision None with the reason: the built-in decision stands and the record says so.
Built-in fallback when op_check.py is missing: the VLM (Cosmos Reason, http://127.0.0.1:8000/v1) holder FULL / EMPTY question on the cam1
crop (cosmos_check.holder_state, majority of 3) and K1 at the approach as ADVISORY (it can only make a decision stricter; unsure or missing
answers leave the decision to the numbers); the FULL question after the put-back is a warning only (see above).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

from common import VISION

OP_CHECK = pathlib.Path(os.environ.get("OP_CHECK", str(VISION / "autorun" / "op_check.py")))
COSMOS = os.environ.get("COSMOS_ENDPOINT", "http://127.0.0.1:8000/v1")
EXIT = {0: "proceed", 10: "retry", 20: "abort"}


class OpCheck:
    def __init__(self, set_dir, script=None, python=None, timeout_s=90.0, no_cosmos=False, run=subprocess.run):
        self.set = pathlib.Path(set_dir)
        self.script = pathlib.Path(script) if script else OP_CHECK
        self.python = python or os.environ.get("OP_CHECK_PY") or sys.executable
        self.timeout_s, self.no_cosmos, self._run = timeout_s, no_cosmos, run

    @property
    def available(self):
        return self.script.is_file()

    def _call(self, args):
        argv = [self.python, str(self.script), *args]
        try:
            r = self._run(argv, capture_output=True, text=True, timeout=self.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, None, f"{type(e).__name__}: {e}"
        return r.returncode, _last_json(r.stdout), (r.stderr or "")[-400:]

    def grab(self, tag, rnd=None):
        rc, js, err = self._call(["grab", "--set", str(self.set), "--tag", tag] + (["--round", str(rnd)] if rnd else []))
        if rc != 0:
            raise RuntimeError(f"op_check grab rc {rc}: {err}")
        return {"cam1": str(self.set / "cam1" / f"{tag}.jpg"), "cam2": str(self.set / "cam2" / f"{tag}.jpg"), "record": js}

    def check(self, op, rnd, attempt=1, label="", cam1=None, cam2=None, goal=None, gripper=None):
        args = [op, "--set", str(self.set), "--attempt", str(attempt), "--label", label or op]
        if rnd is not None:
            args += ["--round", str(rnd)]
        if cam1:
            args += ["--cam1", str(cam1)]
        if cam2:
            args += ["--cam2", str(cam2)]
        if goal:
            args += ["--goal", str(goal)]
        if gripper is not None:
            args += ["--gripper-json", json.dumps(gripper, default=str)]
        if self.no_cosmos and op in ("after_grasp_pull", "after_put_back", "before_round"):
            args.append("--no-cosmos")  # after_approach asks Cosmos only with --cosmos-fingers
        rc, js, err = self._call(args)
        dec = EXIT.get(rc)
        if dec is None or js is None:
            return {"decision": None, "source": "op_check failed", "evidence": f"rc {rc}: {err}"}
        return {"decision": dec, "source": "op_check", "evidence": js}


def _last_json(text):
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


class CosmosVLM:
    """the real VLM; every call returns None when the server is unreachable (the numbers decide then)"""

    def __init__(self, endpoint=COSMOS, log_path=None):
        sys.path.insert(0, str(VISION / "supervisor"))
        import cosmos_check  # noqa: E402
        self.cc, self.endpoint, self.log_path = cosmos_check, endpoint, log_path

    def holder(self, cam1_path):
        """'FULL' / 'EMPTY' / None"""
        try:
            r = self.cc.holder_state(pathlib.Path(cam1_path).read_bytes(), endpoint=self.endpoint, log_path=self.log_path)
        except Exception as e:  # noqa: BLE001
            return {"state": None, "error": f"{type(e).__name__}: {e}"}
        return r or {"state": None, "error": "no answer"}

    def approach(self, cam2_path, goal_path):
        """K1 advisory: {"decision": ok/retry/abort/None, ...}"""
        try:
            imgs = {"cam2 current": pathlib.Path(cam2_path).read_bytes(), "cam2 goal": pathlib.Path(goal_path).read_bytes()}
            r = self.cc.check("K1", imgs, endpoint=self.endpoint, log_path=self.log_path)
        except Exception as e:  # noqa: BLE001
            return {"decision": None, "error": f"{type(e).__name__}: {e}"}
        return r or {"decision": None, "error": "no answer"}


class NoVLM:
    def holder(self, cam1_path):
        return {"state": None, "error": "VLM off"}

    def approach(self, cam2_path, goal_path):
        return {"decision": None, "error": "VLM off"}


def combine(builtin, op_answer):
    """the stricter of the built-in decision and op_check's (abort > retry > proceed); op_check None = built-in decides"""
    order = {"proceed": 0, "retry": 1, "abort": 2}
    d = builtin
    if op_answer and op_answer.get("decision") in order and order[op_answer["decision"]] > order[d]:
        d = op_answer["decision"]
    return d
