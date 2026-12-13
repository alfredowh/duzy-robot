"""Render a fused cam1 + cam2 dataset for the insertion-correction network.

    python fusion_generate.py OUT --stage fine --plugs SFP SC --groups 250 --per-group 20 --workers 4 [--gpu]

Layout: OUT/settings.json, OUT/labels.csv, OUT/<plug>/<group>/{NN_cam1.jpg, NN_cam2.jpg, domain.json}.
A group shares board pose, cameras, grasp and label texture; images vary the plug offset, lighting, cable, exposure
and stream resolution. Split by group: group % 10 == 0 test, == 1 val, else train.
Stored images are the network crops BEFORE fusion_prep.prep() (CLAHE runs at training and on the robot).
"""
import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "PXR_WORK_THREAD_LIMIT"):
    os.environ[key] = "1"

FIELDS = ("cam1 cam2 plug stage split group dx_mm dy_mm rx_deg ry_deg rz_deg height_mm vis1 vis2 "
          "scale1 scale2 cam1_cx cam1_cy cam1_box cam2_box ik_err_mm tries target mode").split()
def worker(job):
    out, plug, stage, start, stop, per, seed, gpu, min_free, cal1, board = job
    if not gpu:
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    import cv2
    import numpy as np
    import fusion_render as fr
    from OpenGL import GL as gl
    scene = fr.FusionScene(seed, cam1_calibration=cal1, board_centre=board)
    scene.cam.activate()   # the renderer name exists only once a GL context is current
    renderer = (gl.glGetString(gl.GL_RENDERER) or b"").lower()
    if gpu and not any(n in renderer for n in (b"nvidia", b"geforce", b"quadro", b"tesla")):
        raise RuntimeError(f"No NVIDIA OpenGL renderer ({renderer!r}). Omit --gpu to use Mesa.")
    scene.prepare(plug)
    rows, skipped = [], 0
    for g in range(start, stop):
        if shutil.disk_usage(out).free < min_free * 1024 ** 3:
            raise RuntimeError(f"less than {min_free} GiB free")
        rng = np.random.default_rng([seed, 0 if plug == "SFP" else 1, g, 0 if stage == "fine" else 1])
        domain = scene.randomize(rng)
        split = "test" if g % 10 == 0 else "val" if g % 10 == 1 else "train"
        folder = out / plug / f"{g:05}"
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per):
            got = scene.sample(rng, stage)
            if got is None:
                skipped += 1
                continue
            img1, img2, r = got
            n1, n2 = f"{plug}/{g:05}/{i:02}_cam1.jpg", f"{plug}/{g:05}/{i:02}_cam2.jpg"
            cv2.imwrite(str(out / n1), img1[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / n2), img2[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append([n1, n2, plug, stage, split, g, *np.round(r["d_mm"], 5), *np.round(r["phi_deg"], 5),
                         round(r["height_mm"], 4), round(r["vis1"], 4), round(r["vis2"], 4), round(r["scale1"], 4),
                         round(r["scale2"], 4), *np.round(r["cam1_centre"], 2), r["cam1_box"], r["cam2_box"],
                         round(r["ik_err_mm"], 5), r["tries"], r["target"], r["mode"]])
        (folder / "domain.json").write_text(json.dumps(domain, indent=1))
    if skipped:
        print(f"{plug} groups {start}-{stop}: {skipped} samples skipped (unreachable or plug hidden)", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--stage", choices=("fine", "coarse"), default="fine")
    p.add_argument("--plugs", nargs="+", default=["SFP", "SC"])
    p.add_argument("--groups", type=int, default=250)
    p.add_argument("--per-group", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=261213)
    p.add_argument("--gpu", action="store_true", help="use the NVIDIA EGL renderer")
    p.add_argument("--cam1-calibration", help="cam1 calibration JSON (format of overhead_camera_calibration.json)")
    p.add_argument("--board-centre", default="0,0,0", help="measured board pose vs the model: x_mm,y_mm,yaw_deg")
    p.add_argument("--min-free-gb", type=float, default=2.0, help="stop when the disk has less free space")
    p.add_argument("--part-jitter", default="0,0,0", help="run B: per-part offsets mm,yaw_deg,tilt_deg (e.g. 10,5,2)")
    a = p.parse_args()
    if a.gpu:
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "0"
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "settings.json").write_text(json.dumps({**vars(a), "out": str(a.out)}, indent=2))
    os.environ["FUSION_PART_JITTER"] = a.part_jitter   # read by fusion_render in the workers
    jobs = []
    for plug in a.plugs:
        n = max(1, min(a.workers, a.groups))
        edges = [round(a.groups * k / n) for k in range(n + 1)]
        jobs += [(a.out, plug, a.stage, l, r, a.per_group, a.seed, a.gpu, a.min_free_gb, a.cam1_calibration,
                 tuple(float(v) for v in a.board_centre.split(","))) for l, r in zip(edges, edges[1:]) if r > l]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(worker, jobs):
            rows += r
    with (a.out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    print(f"{len(rows)} pairs -> {a.out}")


if __name__ == "__main__":
    main()
