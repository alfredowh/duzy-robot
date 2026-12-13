"""Render overhead negatives of the simulated cell: both plugs removed, holders empty.

DOPER uses these images as hard negatives (no plug) and as backgrounds for plug
composites. Each board pose is one scene; the split is by scene.
The real preview (media/real_overhead.png) also shows empty holders. It goes into
the train split only.

Run from cable-sim/doper with the DOPER environment and PyOpenGL:
    python scripts/render_backgrounds.py --out work/backgrounds --scenes 48
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

DOPER = Path(__file__).resolve().parents[1]
SIM = DOPER.parent
sys.path.insert(0, str(SIM))

from pxr import Usd  # noqa: E402

from camera_config import MAST, MAST_SIZE, disable_cable  # noqa: E402
from sim_camera import Camera, camera_matrix, cv2  # noqa: E402
from vision_run import offset_board  # noqa: E402

BASE = "/World/Station/Baseplate/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DOPER / "work/backgrounds"))
    ap.add_argument("--scenes", type=int, default=48)
    ap.add_argument("--views", type=int, default=2, help="lighting variants for each scene")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    scenes = {}
    for s in range(args.scenes):
        stage = Usd.Stage.Open(str(SIM / "cable_cell.usda"))
        stage.SetEditTarget(stage.GetSessionLayer())
        disable_cable(stage)
        for name in ("ParkedSFP", "ParkedSC"):
            stage.GetPrimAtPath(BASE + name).SetActive(False)
        # Scene 0 is the team's baseline board position.
        board = (0.0, 0.0, 0.0) if s == 0 else (
            rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-12, 12))
        offset_board(stage, board)
        P = camera_matrix(stage, MAST, *MAST_SIZE)
        camera = Camera(stage, MAST_SIZE)
        names = []
        for v in range(args.views):
            d = np.r_[rng.uniform(-.8, .8, 2), 1.0]
            camera.light_direction = [*d, 0.0]
            rgb = camera.overhead(P)
            name = f"scene{s:03d}_view{v}.png"
            cv2.imwrite(str(out / "images" / name), rgb[:, :, ::-1])
            names.append("images/" + name)
        scenes[s] = {"board_mm_deg": [float(b) for b in board], "images": names}
        camera = None
        print(f"scene {s}: board {np.round(board, 1)}", flush=True)
    order = rng.permutation(args.scenes)
    n_val = max(1, int(round(args.val_fraction * args.scenes)))
    val = {int(i) for i in order[:n_val] if i != 0}
    splits = {"train": [], "val": []}
    for s, rec in scenes.items():
        splits["val" if s in val else "train"] += rec["images"]
    real = SIM / "media/real_overhead.png"
    if real.exists():
        shutil.copy(real, out / "images/real_overhead.png")
        splits["train"].append("images/real_overhead.png")
    (out / "splits.json").write_text(json.dumps(splits, indent=1))
    (out / "scenes.json").write_text(json.dumps(scenes, indent=1))
    print(f"train {len(splits['train'])}, val {len(splits['val'])} images")


if __name__ == "__main__":
    main()
