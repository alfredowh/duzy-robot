"""Measure the achieved SC grasp after PhysX has applied the joint constraint."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sc_coverage import measure, reference, write_csv


def summarize(folder):
    ref = reference()
    with (folder/"summary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["plug"]=="SC"]
    for row in rows:
        path = folder/row["trial"]
        row["grasp"] = row["trial"].split("_")[0]
        row["border_probe"] = int("--sc-border-probe" in (path/"args.txt").read_text())
        row["completed"] = int(row["seated"]=="1" and not row["stop"])
        row.update({k:None for k in ["grasp_mm","grasp_deg","tip_x_mm","tip_y_mm"]})
        if row["pre_xy_mm"]:
            g,tip = measure(path,ref)
            row.update(grasp_mm=np.linalg.norm(g[:3]),grasp_deg=np.rad2deg(Rotation.from_euler("xyz",g[3:],degrees=True).magnitude()),
                       tip_x_mm=tip[0],tip_y_mm=tip[1])
            np.testing.assert_allclose(np.linalg.norm(tip[:2]),float(row["pre_xy_mm"]),atol=.00051)
    write_csv(folder/"sc.csv",rows)
    for k in ("ideal","recorded"):
        group = [r for r in rows if r["grasp"]==k]
        values = [r for r in group if r["pre_xy_mm"]]
        print(folder,k,sum(r["completed"] for r in group),"/",len(group),"seated without stop,",len(values),"descents")
        for field in ("grasp_mm","grasp_deg","pre_xy_mm","pre_angle_deg","tip_x_mm","tip_y_mm"):
            if values:
                print(field, "median / max", np.round(np.percentile([float(r[field]) for r in values],[50,100]),4))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    for folder in p.parse_args().folders:
        summarize(folder)
