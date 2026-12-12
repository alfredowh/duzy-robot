"""Record frames from a cell camera into a sequence m3t_port_tracker reads (LoaderColorCamera). Moves nothing.

    uv run --project $CELLAPI python record_cell_sequence.py --out $WS/cell_seq1 \
        --body-dir $WS/meshes_sfp --body SFP_module_connector --frames 60

Writes into --out:
    images/frame_<i>.png   undistorted (pinhole, same K as the calibration)
    camera.yaml            M3T LoaderColorCamera metafile
    frames.csv             i, gateway stamp, call time, and the robot's tcp_pose read right after the frame
    config.yaml            for m3t_port_tracker: mesh_directory = --body-dir (the mesh is not copied, so all runs share
                           its region models in <body-dir>/m3t_models); model_sphere_radius: set by align_init_pose.py
Then: align_init_pose.py --seq <out>   (writes <body>_detector.yaml), then run the tracker.
"""
import argparse
import pathlib
import time

import cv2

import cell_cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", default="cam1")
    ap.add_argument("--intrinsics", help="default: tools/<camera>_intrinsics.json")
    ap.add_argument("--body-dir", required=True, help="prep_meshes.py output folder")
    ap.add_argument("--body", required=True, help="body name, e.g. SFP_module_connector")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--period", type=float, default=0.0, help="min seconds between frames (0 = as fast as it goes)")
    ap.add_argument("--no-state", action="store_true", help="skip state() after each frame (faster)")
    ap.add_argument("--sphere-radius", type=float, default=0.8,
                    help="camera-object distance [m] for the region model; align_init_pose.py overwrites it")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    intr = cell_cam.Intrinsics(cell_cam.intrinsics_path(a.camera, a.intrinsics))
    mesh_dir = cell_cam.mesh_directory(a.body_dir, a.body)  # checked before connecting
    cell = cell_cam.connect()
    cell_cam.write_loader_camera(out / "camera.yaml", intr.K, intr.width, intr.height)
    (out / "config.yaml").write_text(
        "%YAML:1.0\n"
        'camera_mode: "loader"\n'
        'camera_metafile: "camera.yaml"\n'
        'data_directory: "."\n'
        f'mesh_directory: "{mesh_dir}"\n'
        'output_directory: "out"\n'
        f'bodies: [ "{a.body}" ]\n'
        f"model_sphere_radius: {a.sphere_radius:.3f}\n"
        "n_corr_iterations: 5\n"
        "save_overlays: 1\n"
        "max_frames: -1\n"
    )
    print(f"recording {a.frames} frames of {a.camera} into {out}   intrinsics: {intr.source[:80]}...")
    with open(out / "frames.csv", "w") as csv:
        csv.write("frame,stamp,call_ms,state_stamp,tcp_x,tcp_y,tcp_z,tcp_qx,tcp_qy,tcp_qz,tcp_qw\n")
        t_start = time.perf_counter()
        for i in range(a.frames):
            t0 = time.perf_counter()
            img, meta, _ = cell_cam.grab(cell, a.camera)
            und = intr.undistort(img)  # stops with a clear message if the frame size changed
            cv2.imwrite(str(out / "images" / f"frame_{i}.png"), und)
            pose, st_stamp = [float("nan")] * 7, float("nan")
            if not a.no_state:
                st = cell.state()
                pose, st_stamp = st.get("tcp_pose", pose), st.get("stamp", st_stamp)
            csv.write(f"{i},{meta.get('stamp')},{meta['call_ms']:.1f},{st_stamp},"
                      + ",".join(f"{v:.6f}" for v in pose) + "\n")
            if i % 10 == 0:
                print(f"  frame {i}: {img.shape[1]}x{img.shape[0]}, image call {meta['call_ms']:.0f} ms")
            if a.period > 0:
                time.sleep(max(0.0, a.period - (time.perf_counter() - t0)))
        dt = time.perf_counter() - t_start
    print(f"done: {a.frames} frames in {dt:.1f} s ({a.frames / dt:.1f} fps)")
    print(f"next: python align_init_pose.py --seq {out}")


if __name__ == "__main__":
    main()
