"""Align the plug from cam2. Use nominal CAD dimensions for the axial motion."""
import os
from gripper_frames import GRASP_POINT, housing_for_current_grasp, recorded_center
from relative_servo import checkpoint_kind
import sys
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
from relative_servo import apply_relative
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
        weights = weights or ROOT/"correction_models_cuda"
        self.models = {}
        for plug in ("SFP", "SC"):
            kind = checkpoint_kind(weights,plug)
            print(f"{plug} wrist checkpoint: {plug}_{kind}.pt", flush=True)
            self.models[plug] = Predictor(plug,kind,weights,device=device)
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
            housing = housing_for_current_grasp(poses["/World/Cell/UF850/WSG50"], recorded_center(data))
        body = "Parked"+label
        body_to_tip = np.linalg.inv(cad(body)) @ cad(model+"/Tip")
        tip = poses["/World/Station/Baseplate/"+body] @ body_to_tip
        tcp = np.eye(4)
        tcp[:3, 3] = GRASP_POINT
        tip_to_tcp = np.linalg.solve(tip, housing @ tcp)
        return rim, seated @ tip_to_tcp

    def insert(self, arm, label, holder, tcp, phase, perturb, tilt=(0,0)):
        rim, grip = self.nominal(label,holder)
        phase(label+" / RGB transfer")
        lifted = tcp()
        lifted[2,3] = max(lifted[2,3],rim[2,3]+.14)
        arm.move(lifted)
        arm.move(rim @ offset(z=70) @ grip)
        phase(label+" / Wrist alignment")
        x,y,yaw = perturb
        approach = offset(x,y,15,yaw)
        approach[:3,:3] = Rotation.from_euler("xyz",[*tilt,yaw],degrees=True).as_matrix()
        target = rim @ approach @ grip
        arm.move(target)
        def compensate(goal):
            arm.move(goal @ np.linalg.inv(tcp()) @ arm.fk(arm.q))
        compensate(target)
        for i in range(8):
            bgr = self.cam.render(self.vision.camera)[:,:,::-1].copy()
            if label == "SC" and getattr(self,"sc_border",None) is not None:
                cv2.imwrite(str(self.vision.folder/f"SC_raw_{i}.png"),bgr)
                bgr[:,:24] = self.sc_border
            cv2.imwrite(str(self.vision.folder/f"{label}_wrist_{i}.png"),bgr)
            prediction = self.models[label](bgr).astype(float)
            relative = prediction.shape == (6,)
            if relative:
                dx,dy,dz,rx,ry,rz = prediction
                distance = np.linalg.norm(prediction[:3])
                angle = np.linalg.norm(prediction[3:])
                print(f"{label} wrist {i}: dx {dx:.3f} dy {dy:.3f} mm, local dz {dz:.3f} mm, "
                      f"rotvec {rx:.3f} {ry:.3f} {rz:.3f} deg", flush=True)
                if not np.isfinite(prediction).all() or distance>12 or angle>10 or abs(dz)>3:
                    raise RuntimeError("Relative wrist correction outside the training range.")
                if distance<.20 and angle<.22:
                    break
                if i==7:
                    raise RuntimeError("Relative wrist alignment did not converge.")
                gain = min(.8, 3/max(distance,1e-6), 2/max(angle,1e-6))
                target = apply_relative(tcp(), grip, prediction, gain)
                if not 9 < 1000*(np.linalg.inv(rim) @ target @ np.linalg.inv(grip))[2,3] < 21:
                    raise RuntimeError("Wrist correction exceeded the approach height limits.")
                compensate(target)
                continue
            dx,dy,angle = prediction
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
        aligned = tcp() if i or relative else target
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
