#!/usr/bin/env python3
"""Numeric second opinion on the cam1 holder state: nearest reference (full vs empty refs of seg_check), no threshold.
2026-12-13: the fixed threshold of seg_check.holder_check said "present" on empty frames; nearest-reference was right on 4/4.
Usage: holder_numeric.py <cam1.jpg>  -> prints FULL|EMPTY and the distances."""
import sys, pathlib, cv2
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_check as s

r = s.holder_check(cv2.imread(sys.argv[1]))
print(("FULL" if r["d_full_min"] < r["d_empty"] else "EMPTY"), r["d_full_min"], r["d_empty"])
