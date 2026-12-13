"""Audit SC grasps and final wrist crops against the v4 training split."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from vision_run import offset_board
from gripper_frames import CONTROLLER_FROM_REPAIRED_TCP, housing_for_current_grasp, recorded_center
from sim_camera import ROOT

BASE = "/World/Station/Baseplate/"
BODY = BASE+"ParkedSC"
HAND = "/World/Cell/UF850/WSG50"
TOOL = np.diag([1.,-1.,-1.,1.])
TOOL[2,3] = -.0755
TOOL = TOOL @ CONTROLLER_FROM_REPAIRED_TCP
BOUNDS = np.array([.35,2.5,2.5,5.,4.,4.])
FIELDS = "x_mm y_mm z_mm roll_deg pitch_deg yaw_deg".split()


def grasp(data, index):
    paths = list(data["paths"])
    poses = data["poses"][index].transpose(0,2,1)
    housing = housing_for_current_grasp(poses[paths.index(HAND)], recorded_center(data))
    return np.linalg.solve(poses[paths.index(BODY)], housing @ TOOL)


def reference():
    with np.load(ROOT/"checks/insertion_clearance/motion.npz") as data:
        i = next(int(i) for i,event in data["events"] if event=="SC / Ground truth insertion")
        return grasp(data,i)


def measure(folder, ref):
    with np.load(folder/"motion.npz") as data:
        i = next(int(i)-1 for i,event in data["events"] if event in ("SC / Axial insertion","SC / Release"))
        slip = np.linalg.inv(ref) @ grasp(data,i)
        values = np.r_[1000*slip[:3,3],Rotation.from_matrix(slip[:3,:3]).as_euler("xyz",degrees=True)]
        stage = Usd.Stage.Open(str(ROOT/"cable_station.usdc"))
        stage.SetEditTarget(stage.GetSessionLayer())
        offset_board(stage,data["board"])
        def frame(path):
            return np.array(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0).RemoveScaleShear()).T
        body = data["poses"][i,list(data["paths"]).index(BODY)].T
        tip = body @ np.linalg.inv(frame(BODY)) @ frame(BODY+"/Geometry/SC_plug_connector/Tip")
        delta = np.linalg.inv(frame(BASE+"PortB_SC/SCSocketMouth")) @ tip
        angle = Rotation.from_matrix(delta[:3,:3] @ np.column_stack(([0,0,-1],[1,0,0],[0,-1,0])).T)
        return values, np.r_[1000*delta[:3,3],angle.as_euler("xyz",degrees=True)]


def image_vector(path):
    img = cv2.imread(str(path))
    if img is None or img.shape != (256,256,3):
        raise ValueError(path)
    x = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32).reshape(-1)
    x -= x.mean()
    return x / max(np.linalg.norm(x),1e-8)


def write_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def audit(trials, dataset, out):
    out.mkdir(exist_ok=True,parents=True)
    ref = reference()
    with (trials/"summary.csv").open() as f:
        runs = [r for r in csv.DictReader(f) if r["plug"]=="SC" and r["corrections"]!=""]
    with (dataset/"labels.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["plug"]=="SC"]
    train = [r for r in rows if r["split"]=="train"]
    val = [r for r in rows if r["split"]=="val"][::100]
    groups = sorted({Path(r["image"]).parent for r in train})
    meta = [json.loads((dataset/g/"domain.json").read_text()) for g in groups]
    grasps = np.array([m["grasp_mm_deg"] for m in meta])
    boards = np.array([m["board_mm_deg"] for m in meta])
    print("Training groups",len(groups),"images",len(train),flush=True)
    print("Board |X|, |Y| <2 mm and |yaw| <1 deg:",sum((abs(boards)<[2,2,1]).all(axis=1)))
    print("Grasp min/max",grasps.min(0),grasps.max(0))
    paths = [trials/r["trial"]/("SC_wrist_"+r["corrections"]+".png") for r in runs]
    queries = np.stack([image_vector(p) for p in paths+[dataset/r["image"] for r in val]])
    # Cosine similarity after mean subtraction equals normalized cross-correlation.
    cv2.setNumThreads(1)
    scores = []
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(train),256):
            block = np.stack(list(pool.map(image_vector,[dataset/r["image"] for r in train[i:i+256]])))
            scores.append(queries @ block.T)
            if i%4096==0:
                print(f"Compared {i+len(block)} / {len(train)} training images",flush=True)
    scores = np.concatenate(scores,axis=1)
    baseline = scores[len(runs):].max(1)
    print("Validation nearest NCC, p05/median/p95",np.percentile(baseline,[5,50,95]))
    labels = "dx_mm dy_mm height_mm roll_deg pitch_deg dyaw_deg".split()
    geometry = np.array([[float(r[k]) for k in labels] for r in train])*[-1,-1,1,1,1,-1]
    result = []
    for i,r in enumerate(runs):
        g,tip = measure(paths[i].parent,ref)
        if r["pre_xy_mm"]:
            np.testing.assert_allclose(np.linalg.norm(tip[:2]),float(r["pre_xy_mm"]),atol=.00051)
        distances = cdist([g/BOUNDS],grasps/BOUNDS)[0]
        closest = scores[i].argmax()
        # Count support in a local window, using the true pose for analysis only.
        close = (abs(grasps-g)<[.15,.75,.75,1,1,1]).all(axis=1)
        nearby = (abs(geometry-tip)<[.5,.5,1.5,1,1,1]).all(axis=1)
        result.append(dict(trial=r["trial"],seated=r["seated"],**dict(zip(FIELDS,g)),
            **dict(zip(["tip_"+k for k in FIELDS],tip)),inside_grasp_bounds=int((abs(g)<=BOUNDS).all()),
            nearby_grasp_groups=int(close.sum()),nearby_tip_images=int(nearby.sum()),
            nearest_grasp=str(groups[distances.argmin()]),scaled_distance=distances.min(),
            nearest_image=train[closest]["image"],ncc=scores[i,closest],
            neighbor_x_mm=geometry[closest,0],neighbor_y_mm=geometry[closest,1]))
    write_csv(out/"coverage.csv",result)
    for key in ["fixed_", "moved_"]:
        subset = [r for r in result if r["trial"].startswith(key)]
        if subset:
            print(key,"median", {k:round(float(np.median([r[k] for r in subset])),4)
                  for k in FIELDS+["nearby_grasp_groups","nearby_tip_images","scaled_distance","ncc"]})
    for i in range(len(runs)):
        if runs[i]["trial"] in ("fixed_1","moved_1","fixed_7","moved_7"):
            print(result[i])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials",type=Path,default=ROOT/"checks/sc_v4_1797128725/trials")
    p.add_argument("--data",type=Path,default=ROOT/"correction_data/v4")
    p.add_argument("--out",type=Path,default=ROOT/"checks/sc_coverage")
    args=p.parse_args()
    audit(args.trials,args.data,args.out)
