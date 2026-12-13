"""Learning log of the adaptive rounds (KIT-ADR-008 am.6 item 3): one JSON line per round in local-only/vision/adaptive/rounds.jsonl.

A line holds: t, round, set (run folder), estimator, prior_before, looks (per look: cam1 / cam2 paths, tcp_pose, joints, estimator output,
residual, VLM answer, op_check decision), corrections (each applied step), total (applied total correction from the taught pose, from the real
tcp poses), joints_before / joints_after of every move, grip (width, grip_detected), ops (operation -> decision, evidence, source) and the round
outcome ("success" / "soft_fail" / "hard_fail") with the reason.

C1 training samples: every look frame of a SUCCESSFUL round, label = correction(tcp at the look, tcp at the successful grasp) in the
geometry.correction convention (the tool-frame move from where the image was taken to where the grasp worked). The first look is taken at
taught + prior, so "the total correction from taught" would be wrong by the prior; the label is per look. They are stored in the line under
"c1_samples" and read back by c1_samples().
"""
from __future__ import annotations

import datetime
import json
import pathlib

from common import correction_between


def look_labels(looks, tcp_success):
    """[{cam2, cam1, label, look}] for the looks that have a frame and a tcp pose"""
    out = []
    for i, lk in enumerate(looks):
        if lk.get("cam2") and lk.get("tcp_pose") and tcp_success:
            lab = correction_between(lk["tcp_pose"], tcp_success)
            out.append({"look": i, "cam2": lk["cam2"], "cam1": lk.get("cam1"), "stage": "grasp",
                        "label": {k: lab[k] for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}, "tilt_deg": lab["tilt_deg"]})
    return out


def append_round(path, rec):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    import backend  # KIT-ADR-015 am.1: every line records its backend; C1 samples keep a source field
    rec = {"t": datetime.datetime.now().isoformat(timespec="seconds"), "backend": backend.name(), "source": backend.source(), **rec}
    with open(p, "a") as fh:
        fh.write(json.dumps(rec, default=_json_default) + "\n")
    return rec


def _json_default(o):
    if hasattr(o, "ok") and hasattr(o, "reasons"):  # guard.GuardResult
        return {"ok": o.ok, "reasons": o.reasons, "details": o.details}
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def read_rounds(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def c1_samples(rounds):
    """(round index, sample) for every C1 sample of every successful round"""
    for r in rounds:
        if r.get("outcome") == "success":
            for s in r.get("c1_samples", []):
                yield r.get("round_id"), {"source": r.get("source", "real"), **s}
