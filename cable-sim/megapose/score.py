"""Score MegaPose RGB estimates in the simulator world frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent


def read_prediction(objects, meta):
    if len(objects) != 1 or objects[0]["label"] != meta["label"]:
        raise ValueError(f"Expected one prediction for {meta['label']}")
    quat, xyz = map(np.asarray, objects[0]["TWO"])
    if (quat.shape != (4,) or xyz.shape != (3,) or not np.isfinite(xyz).all()
            or xyz[2] <= 0 or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4)):
        raise ValueError("Invalid camera pose")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat).as_matrix()
    T[:3, 3] = xyz
    return np.array(meta["world_from_camera"]) @ T @ np.linalg.inv(meta["model_from_mesh"])


def error(truth, estimate):
    delta = np.linalg.inv(truth) @ estimate
    mm = np.linalg.norm(delta[:3, 3])*1000
    deg = np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())
    return float(mm), float(deg)


def score(meta, estimate):
    truth = np.array(meta["world_from_model"])
    mm, deg = error(truth, estimate)
    result = dict(world_from_model=estimate.tolist(), position_mm=mm, angle_deg=deg)
    if meta["model_from_grip"] is not None:
        grip = np.array(meta["model_from_grip"])
        result["world_from_grip"] = (estimate @ grip).tolist()
        result["grasp_mm"] = error(truth @ grip, estimate @ grip)[0]
    return result


def check(reference):
    """Use saved classical estimates as test fixtures. Never write model results."""
    checks = HERE.parent/"checks"
    logs = {"base": (checks/"insertion_clearance.txt").read_text(),
            "offset": (checks/"wrist_servo.txt").read_text().rsplit("servo_offset_final", 1)[-1]}
    count = 0
    for name, meta in reference.items():
        label, kind = meta["label"].split("-")
        log = logs[name.split("-")[0]]
        saved = json.loads((checks/meta["run"]/(label.upper()+".json")).read_text())
        model = np.array(saved[kind])
        camera = np.linalg.inv(meta["world_from_camera"]) @ model @ meta["model_from_mesh"]
        raw = [Rotation.from_matrix(camera[:3, :3]).as_quat(), camera[:3, 3]]
        recovered = read_prediction([dict(label=meta["label"], TWO=raw)], meta)
        np.testing.assert_allclose(recovered, model, atol=1e-6)
        result = score(meta, recovered)
        metrics = {kind: result["position_mm"]}
        if "grasp_mm" in result:
            np.testing.assert_allclose(result["world_from_grip"], saved["pick"], atol=1e-6)
            metrics["grasp"] = result["grasp_mm"]
        for what, mm in metrics.items():
            entry = f"{label.upper()} {what} error: {mm:.3f} mm, {result['angle_deg']:.3f} deg"
            if entry not in log:
                raise ValueError(f"{name} did not match the saved log: {entry}")
            count += 1
    print(f"Offline check passed. {count} pose and grasp errors match the classical logs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE/"data")
    parser.add_argument("--predictions", type=Path, help="Combined predictions from Brev")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    reference = json.loads((args.data/"reference.json").read_text())
    if args.check:
        check(reference)
        return
    remote = None
    if args.predictions:
        remote = json.loads(args.predictions.read_text())
        if set(remote) != set(reference):
            raise SystemExit("Brev returned the wrong set of cases")
    results = {}
    print("case                  position_mm  angle_deg  grasp_mm")
    for name in args.cases or reference:
        meta = reference[name]
        file = args.data/"examples"/name/"outputs/object_data.json"
        if remote is None and not file.is_file():
            raise SystemExit(f"Missing MegaPose output: {file}")
        pose = read_prediction(remote[name] if remote is not None else json.loads(file.read_text()), meta)
        r = results[name] = score(meta, pose)
        grip = f"{r['grasp_mm']:.3f}" if "grasp_mm" in r else "-"
        print(f"{name:22} {r['position_mm']:10.3f} {r['angle_deg']:10.3f} {grip:>9}")
    (args.data/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
