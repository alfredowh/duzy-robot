"""Measure the last recorded pre-insertion pose after the controller exits."""
import argparse
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
from vision_run import offset_board
from sim_camera import ROOT


def report(folder):
    stage = Usd.Stage.Open(str(ROOT/"cable_station.usdc"))
    stage.SetEditTarget(stage.GetSessionLayer())
    base = "/World/Station/Baseplate/"
    def frame(name):
        p = stage.GetPrimAtPath(base+name)
        return np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0).RemoveScaleShear()).T

    with np.load(folder/"motion.npz") as data:
        offset_board(stage,data["board"])
        poses = data["poses"]
        for index,event in data["events"]:
            label,phase = event.split(" / ")
            if phase!="Axial insertion":
                continue
            if label=="SFP":
                port,model = "PortA_NIC/SFPSocketMouth","ParkedSFP/Geometry"
                x,z = [0,1,0],[1,0,0]
            else:
                port,model = "PortB_SC/SCSocketMouth","ParkedSC/Geometry/SC_plug_connector"
                x,z = [0,0,-1],[0,-1,0]
            body = "Parked"+label
            col = list(data["paths"]).index(base+body)
            tip = poses[int(index)-1,col].T @ np.linalg.inv(frame(body)) @ frame(model+"/Tip")
            delta = np.linalg.inv(frame(port)) @ tip
            angle = Rotation.from_matrix(delta[:3,:3] @ np.column_stack((x,np.cross(z,x),z)).T)
            roll,pitch,_ = angle.as_euler("xyz",degrees=True)
            print(f"{label} before descent: lateral {np.linalg.norm(delta[:2,3])*1000:.3f} mm, "
                  f"height {delta[2,3]*1000:.3f} mm, yaw {angle.as_euler('xyz',degrees=True)[2]:.3f} deg, "
                  f"roll {roll:.3f} deg, pitch {pitch:.3f} deg, total {angle.magnitude()*180/np.pi:.3f} deg")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    report(parser.parse_args().folder)
