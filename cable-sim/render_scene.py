"""Render still images of the board or the full cell with Isaac Sim."""
import argparse
from pathlib import Path
from isaacsim import SimulationApp
from camera_config import MAST, WRIST, MAST_SIZE, WRIST_SIZE, disable_cable

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cell", action="store_true", help="Render the full cell and its two mounted cameras.")
parser.add_argument("--with-cable", action="store_true", help="Show the cable between the plugs.")
parser.add_argument("--realtime", action="store_true", help="Use the fast RTX renderer for previews.")
args = parser.parse_args()
root = Path(__file__).resolve().parent
app = SimulationApp({
    "headless": True,
    "renderer": "RaytracedLighting" if args.realtime else "PathTracing",
    "samples_per_pixel_per_frame": 64,
    "max_bounces": 6,
    "denoiser": True,
})
try:
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image

    media = root / "media"
    media.mkdir(exist_ok=True)
    scene, cameras = ("cable_cell.usda", [
        ("/World/Cell/CellView", "cell_overview", (900,1000)),
        ("/World/Cell/JawView", "gripper_jaws", (960,720)),
        (MAST, "mast_camera", MAST_SIZE),
        (WRIST, "wrist_camera", WRIST_SIZE),
    ]) if args.cell else ("cable_station.usdc", [
        ("/World/Overview", "board_oblique", (1000,800)),
        ("/World/BoardDetail", "board_detail", (1080,864)),
        ("/World/Overhead","overhead",(1024,800)),
    ])
    if not omni.usd.get_context().open_stage(str(root / scene)):
        raise RuntimeError("Cannot open the station.")
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if not args.with_cable:
        disable_cable(stage)
    if not args.realtime:
        rep.settings.set_render_pathtraced(samples_per_pixel=64)
    for path, name, size in cameras:
        product = rep.create.render_product(path, size)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        rep.orchestrator.step(rt_subframes=8 if args.realtime else 1, delta_time=0.0, pause_timeline=True)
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
