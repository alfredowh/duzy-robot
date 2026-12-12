"""Render the board view or the three cell views with headless Isaac Sim."""
import argparse
from pathlib import Path
from isaacsim import SimulationApp
from camera_config import MAST, WRIST, MAST_SIZE, WRIST_SIZE, disable_cable

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cell", action="store_true", help="Render the full cell and its two mounted cameras.")
args = parser.parse_args()
root = Path(__file__).resolve().parent
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting"})
try:
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image

    media = root / "media"
    media.mkdir(exist_ok=True)
    scene, cameras = ("cable_cell.usda", [
        ("/World/Cell/CellView", "cell_overview", (900,1000)),
        (MAST, "mast_camera", MAST_SIZE),
        (WRIST, "wrist_camera", WRIST_SIZE),
    ]) if args.cell else ("cable_station.usdc", [
        ("/World/Overhead","overhead",(1024,800)),
    ])
    if not omni.usd.get_context().open_stage(str(root / scene)):
        raise RuntimeError("Cannot open the station.")
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    disable_cable(stage)
    for path, name, size in cameras:
        product = rep.create.render_product(path, size)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=8)
        frame = np.array(rgb.get_data())
        if frame.shape[:2] != size[::-1] or frame[:, :, :3].std() < 5:
            raise RuntimeError(f"Invalid frame from {name}")
        Image.fromarray(frame[:, :, :3]).save(media / (name.lower() + ".png"))
        rgb.detach(product)
        product.destroy()
except BaseException:
    import traceback
    traceback.print_exc()
    app.close(skip_cleanup=True, exit_code=1)
    raise
finally:
    app.close()
