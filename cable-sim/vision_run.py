"""Connect the mast RGB camera and the pose estimator to the simulation."""
from dataclasses import asdict
import json
import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as R

from parked_pose import cad_templates, estimate
from camera_config import MAST, MAST_SIZE
from sim_camera import Camera, camera_matrix, cv2


def offset_board(stage, offset):
    """Move the board and cable together before the simulation starts."""
    if not any(offset):
        return
    x, y, yaw = offset
    turn = R.from_euler("z", yaw, degrees=True)
    for p in stage.Traverse():
        if p.GetName() == "Baseplate":
            units = 1
        elif str(p.GetPath()).startswith("/World/Station/") and p.HasAPI(UsdPhysics.RigidBodyAPI):
            units = .001
        else:
            continue
        pos = p.GetAttribute("xformOp:translate")
        pos.Set(Gf.Vec3d(*(turn.apply(pos.Get())+np.array([x,y,0])*units)))
        orient = p.GetAttribute("xformOp:orient")
        if orient:
            q = orient.Get()
            rot = turn * R.from_quat([*q.GetImaginary(),q.GetReal()])
        else:
            orient = UsdGeom.Xformable(p).AddOrientOp()
            rot = turn
        i,j,k,w = rot.as_quat()
        orient.Set(Gf.Quatf(w,i,j,k))


def errors(actual, estimated):
    delta = np.linalg.inv(actual) @ estimated
    return (1000*np.linalg.norm(delta[:3,3]),np.degrees(R.from_matrix(delta[:3,:3]).magnitude()))


class Vision:
    def __init__(self, stage, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        size = MAST_SIZE
        self.P = camera_matrix(stage, MAST, *size)
        self.templates = cad_templates(self.P, size)
        self.camera = Camera(stage, size)
        self.holders = {}

    def observe(self, label):
        rgb = self.camera.overhead(self.P)
        if not cv2.imwrite(str(self.folder/(label+".png")), rgb[:,:,::-1]):
            raise RuntimeError("Cannot save the RGB observation.")
        # Measure the fixed SC clamp before the arm can hide it. Refit the
        # dynamic SC plug in the second image after the SFP has moved.
        if label == "SFP":
            initial = estimate(rgb, self.P, self.templates["SC"])
            self.holders["SC"] = initial.holder
            print(f"SC initial holder edge support: {initial.scores[0]:.1%}", flush=True)
        fit = estimate(rgb, self.P, self.templates[label], self.holders.get(label))
        print(f"{label} RGB edge support: holder {fit.scores[0]:.1%}, plug {fit.scores[1]:.1%}", flush=True)
        data = dict(asdict(fit), projection=self.P)
        (self.folder/(label+".json")).write_text(json.dumps(data, default=lambda a:a.tolist(), indent=2))
        return fit


def score(label, fit, holder, model, grip):
    for name, actual, estimated in [("holder",holder,fit.holder),("plug",model,fit.plug),("grasp",grip,fit.pick)]:
        mm, deg = errors(actual, estimated)
        print(f"{label} {name} error: {mm:.3f} mm, {deg:.3f} deg", flush=True)
