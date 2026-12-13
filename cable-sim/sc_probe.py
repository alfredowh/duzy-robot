"""Probe the frozen SC network at known synthetic offsets, without running a controller."""
import argparse
import csv
import os
import sys
from pathlib import Path
import numpy as np
from pxr import Gf
from generate_corrections import Samples, frame, pose
from sc_coverage import grasp, write_csv
from sim_camera import ROOT, WristCrop, cv2


def probe(trials, weights, out):
    if os.getenv("CORRECTION_SITE"):
        sys.path.append(os.environ["CORRECTION_SITE"])
    from predict_correction import Predictor
    import torch
    torch.set_num_threads(2)
    model = Predictor("SC","relative256",weights)
    out.mkdir(exist_ok=True,parents=True)
    s = Samples()
    s.prepare("SC")
    cam = WristCrop(s.motion.stage)
    def measured(name):
        with np.load(trials/name/"motion.npz") as data:
            i = next(int(i)-1 for i,e in data["events"] if e=="SC / Axial insertion")
            return grasp(data,i)
    inv = np.linalg.inv(frame(s.motion.bodies[s.plug].GetPrim()))
    nominal = inv @ s.reference["WSG50"] @ s.housing_tool
    slips = {"ideal":np.eye(4),"fixed":np.linalg.inv(nominal) @ measured("fixed_1")}
    with (trials/"summary.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["plug"]=="SC" and
                 (r["trial"]=="fixed_1" or r["trial"].startswith("moved_"))]
    rows = []
    for r in cases:
        name = r["trial"]
        b = [float(r[k]) for k in ("board_x_mm","board_y_mm","board_yaw_deg")]
        board = pose([b[0],b[1],0],[0,0,b[2]])
        # Apply the same rigid board displacement to the station and held objects.
        station = s.motion.stage.GetPrimAtPath("/World/Station")
        if not rows:
            from pxr import UsdGeom
            xf = UsdGeom.Xformable(station)
            scale = np.array(xf.GetLocalTransformation()).T
            op = xf.MakeMatrixXform()
        op.Set(Gf.Matrix4d((board @ scale).T.tolist()))
        s.ops["ParkedSFP"].Set(Gf.Matrix4d((board @ s.reference["ParkedSFP"]).T.tolist()))
        rim = frame(s.mouth)
        np.testing.assert_allclose(rim,board @ s.rim,atol=1e-6)
        for label,slip in {**slips,"actual":np.linalg.inv(nominal) @ measured(name)}.items():
            for x in (-1.,-.5,0.,.5,1.):
                target = rim @ pose([x,0,15]) @ s.seated
                hand = target @ s.rel @ slip @ np.linalg.inv(s.rel) @ s.inv_tip
                for body in (s.plug,"WSG50","LeftJaw","RightJaw","link6"):
                    transform = target @ s.inv_tip if body==s.plug else hand
                    s.ops[body].Set(Gf.Matrix4d((transform @ s.reference[body]).T.tolist()))
                np.testing.assert_allclose(frame(s.tip),target,atol=1e-6)
                img = cam.render(s.motion.cam)[:,:,::-1].copy()
                if x==0:
                    cv2.imwrite(str(out/f"{name}_{label}.png"),img)
                a = model(img)
                rows.append(dict(board=name,grasp=label,x_mm=x,dx_mm=a[0],dy_mm=a[1],
                                 translation_mm=np.linalg.norm(a[:3]),rotation_deg=np.linalg.norm(a[3:])))
    write_csv(out/"probe.csv",rows)
    for row in rows:
        if row["x_mm"]==0 and (row["grasp"]=="ideal" or row["board"]=="fixed_1"):
            print(row)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials",type=Path,default=ROOT/"checks/sc_v4_1797128725/trials")
    p.add_argument("--weights",type=Path,default=ROOT/"checks/sc_v4_1797128725/weights")
    p.add_argument("--out",type=Path,default=ROOT/"checks/sc_coverage/probe")
    args=p.parse_args()
    probe(args.trials,args.weights,args.out)
