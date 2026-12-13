"""Build and cache Michal's CAD edge templates for OUR cam1 (needs pxr, PyOpenGL, numpy, scipy, cv2; Mesa software EGL, no GPU).
    python build_michal_templates.py [--src <cable-sim dir>] [--cache <dir>]
The cache file is read later by adapters/michal_edge.py in any environment with numpy + scipy + cv2."""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapters"))
sys.path.insert(0, str(HERE.parent))
import michal_edge as me  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(me.DEFAULT_SRC))
ap.add_argument("--cache", default=str(me.TASK / "local-only" / "cache"))
a = ap.parse_args()
mp = me._michal(a.src)
P, size, _ = me.cam1_projection()
for part in ("SFP", "SC"):
    cad, f = me._templates(mp, a.src, P, size, a.cache, part)
    print(part, "holder pts", len(cad.holder), "plug pts", len(cad.plug), "holder height", cad.height, "->", f)
