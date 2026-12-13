#!/usr/bin/env python3
"""Numeric second opinion on the cam1 holder state: nearest reference (full vs empty refs of seg_check) with an UNSURE band (F6).
2026-12-13: the fixed threshold of seg_check.holder_check said "present" on empty frames; nearest-reference was right on 4/4.
F6: ratio = d_empty / d_full_min; FULL >= seg_check.RATIO_FULL_MIN, EMPTY < seg_check.RATIO_EMPTY_MAX, else UNSURE. With several frames
(re-grabs, up to 3) the verdict is the majority (seg_check.vote); no majority -> UNSURE. Ops that need FULL treat UNSURE as not FULL.
Usage: holder_numeric.py <cam1.jpg> [<cam1.jpg> ...]  -> prints FULL|EMPTY|UNSURE, then per frame state, ratio, d_full_min, d_empty.
Exit 0 for any verdict (callers read the first word, as before), 3 for an unreadable frame."""
import pathlib, sys
import cv2
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_check as s  # noqa: E402


def main(paths):
    refs = s.load_refs()
    rows = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"UNREADABLE {p}"); return 3
        rows.append(s.holder_check(img, refs))
    verdict = s.vote(r["state"] for r in rows) if len(rows) > 1 else rows[0]["state"]
    print(verdict, " ".join(f"[{r['state']} ratio {r['ratio']} d_full {r['d_full_min']} d_empty {r['d_empty']}]" for r in rows))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(3)
    sys.exit(main(sys.argv[1:]))
