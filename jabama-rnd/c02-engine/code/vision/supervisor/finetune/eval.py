#!/usr/bin/env python3
"""Compare K0 holder-state deciders on the held-out real frames (KIT-ADR-008 amendment 8).

  (a) base Cosmos-Reason1-7B through the running vLLM (laptop tunnel, http://127.0.0.1:8000/v1)
  (b) the tuned model (a vLLM with the LoRA on the training box, tunnelled, e.g. http://127.0.0.1:8001/v1, model name "holder")
  (c) the numeric nearest-reference check (code/vision/solution/runtime/holder_numeric.py: seg_check.holder_check, d_full_min < d_empty)
Every model call goes through cosmos_check.holder_state itself (refs + crop + HOLDER_FEWSHOT, 5 votes, supermajority 4), so the prompt
is the one the runtime uses. A vote result of None (no supermajority) counts as wrong.

    python3 eval.py --data <dataset dir with eval.jsonl> --out <report dir> \
        [--base http://127.0.0.1:8000/v1] [--tuned http://127.0.0.1:8001/v1 --tuned-model holder --tuned-name v1-synth] ...
--tuned can be given several times (with as many --tuned-model / --tuned-name). Writes <out>/eval_<names>.json and .md.
The calls run one after another (the base vLLM also serves the live robot).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import cv2

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "solution" / "runtime"))
import cosmos_check as cc  # noqa: E402
import seg_check  # noqa: E402

STATES = ("FULL", "EMPTY", None)


def numeric(frame_path):
    r = seg_check.holder_check(cv2.imread(str(frame_path)))
    return ("FULL" if r["d_full_min"] < r["d_empty"] else "EMPTY"), r


def summarize(rows, key):
    conf = collections.Counter((r["label"], r[key]) for r in rows)
    n_ok = sum(r["label"] == r[key] for r in rows)
    return {"accuracy": round(n_ok / max(1, len(rows)), 3), "correct": n_ok, "n": len(rows),
            "confusion": {t: {str(p): conf[(t, p)] for p in STATES} for t in ("FULL", "EMPTY")}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=cc.DEFAULT_ENDPOINT)
    ap.add_argument("--base-model", default="nvidia/Cosmos-Reason1-7B")
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--tuned", action="append", default=[])
    ap.add_argument("--tuned-model", action="append", default=[])
    ap.add_argument("--tuned-name", action="append", default=[])
    ap.add_argument("--timeout", type=float, default=30.0)
    a = ap.parse_args(argv)
    samples = [json.loads(l) for l in open(pathlib.Path(a.data) / "eval.jsonl") if l.strip()]
    deciders = [] if a.no_base else [("base", a.base, a.base_model)]
    for i, ep in enumerate(a.tuned):
        deciders.append((a.tuned_name[i] if i < len(a.tuned_name) else f"tuned{i}", ep, a.tuned_model[i] if i < len(a.tuned_model) else "holder"))
    rows = []
    for s in samples:
        raw = pathlib.Path(s["frame"]).read_bytes()
        row = {"id": s["id"], "label": s["label"], "flag": s.get("flag", "")}
        row["numeric"], nr = numeric(s["frame"])
        row["numeric_d"] = [nr["d_full_min"], nr["d_empty"]]
        for name, ep, model in deciders:
            r = cc.holder_state(raw, endpoint=ep, model=model, timeout=a.timeout)
            row[name] = r["state"] if r else None
            row[name + "_votes"] = r["votes"] if r else "no answer"
            row[name + "_ms"] = r["ms"] if r else None
            row[name + "_raw"] = (r or {}).get("raw", "")[:200]
        rows.append(row)
        print(row["id"], row["label"], {k: row[k] for k in ["numeric"] + [d[0] for d in deciders]}, flush=True)
    keys = ["numeric"] + [d[0] for d in deciders]
    summary = {k: summarize(rows, k) for k in keys}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(keys)
    (out / f"eval_{tag}.json").write_text(json.dumps({"deciders": deciders, "summary": summary, "rows": rows}, indent=1))
    md = [f"# K0 holder state on {len(rows)} held-out real frames", "", "| decider | accuracy | FULL->FULL | FULL->EMPTY | FULL->none | EMPTY->EMPTY | EMPTY->FULL | EMPTY->none |",
          "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        c = summary[k]["confusion"]
        md.append(f"| {k} | {summary[k]['correct']}/{summary[k]['n']} = {summary[k]['accuracy']:.2f} | {c['FULL']['FULL']} | {c['FULL']['EMPTY']} | {c['FULL']['None']} | "
                  f"{c['EMPTY']['EMPTY']} | {c['EMPTY']['FULL']} | {c['EMPTY']['None']} |")
    md += ["", "| frame | truth | flag | " + " | ".join(keys) + " | " + " | ".join(f"{d[0]} votes" for d in deciders) + " |",
           "|---" * (3 + len(keys) + len(deciders)) + "|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['label']} | {r['flag']} | " + " | ".join(str(r[k]) for k in keys) + " | "
                  + " | ".join(str(r[d[0] + '_votes']) for d in deciders) + " |")
    (out / f"eval_{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:3 + len(keys)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
