#!/usr/bin/env python3
"""Bias and spread per method of a run_bench results.jsonl (P.T5): on the real set every gt is 0, so the mean answer is the method's bias at
the taught pose and the standard deviation is its frame-to-frame spread; also the state answers.   python summarize.py <results.jsonl> [source ...]"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

rows = [json.loads(ln) for ln in open(sys.argv[1]) if ln.strip()]
only = set(sys.argv[2:])
by = defaultdict(list)
for r in rows:
    if not only or r["source"] in only:
        by[r["method"]].append(r)
print("| method | n | answered | mean dx mm | mean dy mm | mean yaw deg | sd dx mm | sd dy mm | sd yaw deg | state answers |")
print("|---|---|---|---|---|---|---|---|---|---|")
for m, rs in by.items():
    ok = [r for r in rs if r["answered"]]
    e = np.array([[r["est"]["dx_mm"], r["est"]["dy_mm"], r["est"]["dyaw_deg"]] for r in ok]) if ok else np.zeros((0, 3))
    st = dict(Counter(r.get("state_est") for r in ok if r.get("state_est")))
    f = lambda v: f"{v:+.2f}"  # noqa: E731
    if len(e):
        mu, sd = e.mean(0), e.std(0)
        print(f"| {m} | {len(rs)} | {len(ok)} | {f(mu[0])} | {f(mu[1])} | {f(mu[2])} | {sd[0]:.2f} | {sd[1]:.2f} | {sd[2]:.2f} | {st or '-'} |")
    else:
        print(f"| {m} | {len(rs)} | 0 | - | - | - | - | - | - | - |")
