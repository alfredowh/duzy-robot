"""Align the plug from cam2. Use nominal CAD dimensions for the axial motion."""
import os
import sys
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
from sim_camera import ROOT, WristCrop, cv2


def offset(x=0, y=0, z=0, yaw=0):
    t = np.eye(4)
    t[:3,:3] = Rotation.from_euler("z",yaw,degrees=True).as_matrix()
    t[:3,3] = np.array([x,y,z])/1000
    return t


class WristServo:
    def __init__(self, vision, weights=None, device="cpu"):
        if os.environ.get("CORRECTION_SITE"):
            sys.path.append(os.environ["CORRECTION_SITE"])
        import torch
        from predict_correction import Predictor
        torch.set_num_threads(4)
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for wrist inference")
        print(f"Wrist CNN device: {device}, weights: {weights or ROOT/'correction_models_cuda'}", flush=True)
        self.models = {k: Predictor(k,"jitter256",weights or ROOT/"correction_models_cuda",device=device)
                       for k in ("SFP","SC")}
        self.vision = vision
        self.cam = WristCrop(vision.camera.stage)
        self.ref = Usd.Stage.Open(str(ROOT/"cable_station.usdc"))

    def nominal(self, label, holder):
        def cad(path):
            prim = self.ref.GetPrimAtPath("/World/Station/Baseplate/"+path)
            return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).RemoveScaleShear()).T
        if label == "SFP":
            port, model = "PortA_NIC/SFPSocketMouth","ParkedSFP/Geometry"
            x,z = [0,1,0],[1,0,0]
        else:
            port, model = "PortB_SC/SCSocketMouth","ParkedSC/Geometry/SC_plug_connector"
            x,z = [0,0,-1],[0,-1,0]
        rim = holder @ np.linalg.inv(cad(label+"Park")) @ cad(port)
        seated = np.eye(4)
        seated[:3,:3] = np.column_stack((x,np.cross(z,x),z))
        # Use the same fixed grasp calibration as the training generator.
        # Only the transform between the plug and hand is retained.
        with np.load(ROOT/"checks/insertion_clearance/motion.npz") as data:
            index = next(int(i) for i,event in data["events"] if event==label+" / Ground truth insertion")
            poses = dict(zip(data["paths"],data["poses"][index].transpose(0,2,1)))
        body = "Parked"+label
        body_to_tip = np.linalg.inv(cad(body)) @ cad(model+"/Tip")
        tip = poses["/World/Station/Baseplate/"+body] @ body_to_tip
        tip_to_tcp = np.linalg.inv(tip) @ poses["/World/Cell/UF850/WSG50"] @ offset(z=-74)
        return rim, seated @ tip_to_tcp

    def insert(self, arm, label, holder, tcp, phase, perturb):
        rim, grip = self.nominal(label,holder)
        phase(label+" / RGB transfer")
        lifted = tcp()
        lifted[2,3] = max(lifted[2,3],rim[2,3]+.14)
        arm.move(lifted)
        arm.move(rim @ offset(z=70) @ grip)
        phase(label+" / Wrist alignment")
        x,y,yaw = perturb
        target = rim @ offset(x,y,15,yaw) @ grip
        arm.move(target)
        def compensate(goal):
            arm.move(goal @ np.linalg.inv(tcp()) @ arm.fk(arm.q))
        compensate(target)
        for i in range(8):
            bgr = self.cam.render(self.vision.camera)[:,:,::-1].copy()
            cv2.imwrite(str(self.vision.folder/f"{label}_wrist_{i}.png"),bgr)
            dx,dy,angle = self.models[label](bgr).astype(float)
            norm = np.hypot(dx,dy)
            print(f"{label} wrist {i}: dx {dx:.3f} dy {dy:.3f} mm, yaw {angle:.3f} deg",flush=True)
            if not np.isfinite(norm+abs(angle)) or norm>11 or abs(angle)>6:
                raise RuntimeError("Wrist correction outside the training range.")
            if norm<.20 and abs(angle)<.22:
                break
            if i==7:
                raise RuntimeError("Wrist alignment did not converge.")
            # Apply the residual to the measured pose, not the last drive target.
            actual = np.linalg.inv(rim) @ tcp() @ np.linalg.inv(grip)
            x,y = 1000*actual[:2,3]
            yaw = Rotation.from_matrix(actual[:3,:3]).as_euler("xyz",degrees=True)[2]
            # Rotate about the estimated tip. Keep the nominal pitch, roll and height.
            gain = min(.85, 3/max(norm,1e-6))
            x += gain*dx
            y += gain*dy
            yaw += .85*angle
            target = rim @ offset(x,y,15,yaw) @ grip
            compensate(target)
        phase(label+" / Axial insertion")
        aligned = tcp() if i else target
        depth = 40 if label=="SFP" else 14
        for height in [10,6,4,2,*range(0,-depth-1,-2)]:
            goal = aligned.copy()
            goal[:3,3] += (height-15)*.001*rim[:3,2]
            compensate(goal)
            lag = rim[:3,:3].T @ (tcp()[:3,3]-goal[:3,3])*1000
            if np.linalg.norm(lag[:2])>2 or lag[2]>3:
                raise RuntimeError(f"TCP tracking limit at {height} mm, lag {lag} mm")
        print(f"{label} completed {depth} mm insertion command",flush=True)
        return True
