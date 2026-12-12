"""Render a replay of the measured rigid-body poses after the physics run."""
import subprocess

import numpy as np
from pxr import UsdGeom, UsdPhysics


class Replay:
    def __init__(self, stage):
        self.bodies = [UsdGeom.Xformable(p) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.frames = []

    def sample(self):
        # The solver can add rotation ops to links that started with only translation.
        self.frames.append([body.GetLocalTransformation() for body in self.bodies])

    def save(self, path):
        import omni.replicator.core as rep
        ops = []
        for body in self.bodies:
            reset = body.GetResetXformStack()
            ops.append(body.MakeMatrixXform())
            body.SetResetXformStack(reset)
        cameras = ["/World/Cell/CellView", "/World/Overview"]
        products = [rep.create.render_product(p,(640,480)) for p in cameras]
        readers = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in products]
        for reader,product in zip(readers,products):
            reader.attach(product)
        command = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1280x480",
                   "-r","12","-i","pipe:0","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
            for frame in self.frames:
                for op,value in zip(ops,frame):
                    op.Set(value)
                for _ in range(6):
                    rep.orchestrator.step(delta_time=0,rt_subframes=2,pause_timeline=True)
                    images = [np.asarray(reader.get_data()) for reader in readers]
                    if all(im.shape[:2] == (480,640) for im in images):
                        break
                else:
                    raise RuntimeError("The replay cameras returned an empty frame.")
                pixels = np.concatenate([im[:,:,:3] for im in images],axis=1)
                encoder.stdin.write(pixels.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("The video encoder failed.")
        for reader,product in zip(readers,products):
            reader.detach(product)
            product.destroy()
