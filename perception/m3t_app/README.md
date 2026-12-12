# m3t_port_tracker

Region-based 6DoF tracking of CAD bodies (ports, connectors, board) with
[M3T](https://github.com/DLR-RM/3DObjectTracking/tree/master/M3T), headless,
with poses + approximate uncertainty written to CSV.

Tested on Ubuntu 24.04 (x86_64) with a synthetic sequence. Not yet tested on
the Jetson Orin Nano or with the real Lucid camera.

## 1. Build (laptop or Orin)

```bash
# dependencies (Ubuntu / JetPack)
sudo apt install cmake g++ libeigen3-dev libglew-dev libglfw3-dev libopencv-dev xvfb
#   on a desktop Ubuntu also: libopencv-contrib-dev  (JetPack: keep NVIDIA's OpenCV)

# M3T next to this folder
git clone --depth 1 https://github.com/DLR-RM/3DObjectTracking.git
cd 3DObjectTracking && git apply ../m3t_app/m3t_no_xfeatures2d.patch && cd ..
#   the patch makes OpenCV's contrib module xfeatures2d optional; JetPack's and
#   Ubuntu 24.04's OpenCV builds lack it and M3T otherwise refuses to configure

cd m3t_app && mkdir -p build && cd build
cmake .. -DM3T_DIR=$PWD/../../3DObjectTracking/M3T
make -j$(nproc) m3t_port_tracker
```

Folder layout assumed above:
```
3DObjectTracking/     (clone)
m3t_app/              (this folder)
```

### Windows

Easiest: WSL2 (Ubuntu 24.04) on Windows 11 and follow the Linux steps above
unchanged; xvfb-run works inside WSL. Native Windows (untested): M3T's CMake has
Windows support; install the dependencies with vcpkg
(`vcpkg install eigen3 glew glfw3 opencv4`), then configure with
`-DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake`, build in
Release with Visual Studio, and run `m3t_port_tracker.exe config.yaml` directly
(no xvfb needed). Python tools run as-is.

## 2. Smoke test on synthetic data (5 min)

```bash
pip install trimesh fast_simplification pyyaml numpy scipy pandas opencv-python
# meshes from your CAD (see prep_meshes.py)
python tools/prep_meshes.py board.glb --map tools/bodies_map.yaml --out meshes
# render 100 frames with ground truth at f = 400 px, ~11 cm, 30 deg oblique view
python tools/make_synthetic_sequence.py --body-dir meshes --body portB_assembly \
       --out synth --tilt-deg 30
cd synth && xvfb-run -a ../build/m3t_port_tracker config.yaml && cd ..
python tools/evaluate_poses.py synth/gt_poses.csv synth/out/poses.csv
```
`synth/out/overlays/` shows the model overlaid on every frame.
The first run generates `out/models/<body>_region_model.bin` (~10-40 s);
later runs reuse it - delete it whenever the mesh or `model_sphere_radius` changes.

## 2b. Test in Isaac Sim / Isaac Lab (browser workstation)

Copy `meshes/` and `tools/render_m3t_sequence_isaac.py` to the Isaac machine and
run from its terminal (not the GUI Script Editor):

```bash
./isaaclab.sh -p render_m3t_sequence_isaac.py --meshes meshes \
    --target portB_assembly --out sim_portB --frames 120 --standoff 0.11 --tilt-deg 25
```
Download `sim_portB/`, then on the laptop:
```bash
cd sim_portB && xvfb-run -a ../m3t_app/build/m3t_port_tracker config.yaml && cd ..
python m3t_app/tools/evaluate_poses.py sim_portB/gt_poses.csv sim_portB/out/poses.csv
```
`--dry-run` writes only the poses/metadata (no Isaac needed) to check geometry.
Untested inside Isaac Sim (written for the 4.5-6.x Python APIs).

## 3. Real data

Per body, put in `data_directory`:
- `<body>.obj`, `<body>.yaml`  - from `prep_meshes.py`
- `<body>_detector.yaml`       - initial pose in the camera frame:
  ```bash
  python tools/make_detector_yaml.py --body portB_assembly \
      --base-flange flange.npy --flange-cam handeye.npy \
      --base-board board.npy --board-body-yaml meshes/bodies.yaml --out data/
  ```
  The colour histograms are learned from this pose: start with the robot
  standing still and an initial error of a few mm / degrees at most.

Recorded images (most reliable for a first test): save undistorted frames as
`images/frame_0.png, frame_1.png, ...`, write a `camera.yaml` like the one
`make_synthetic_sequence.py` creates (intrinsics of the undistorted images)
and use `camera_mode: "loader"`.

Live camera: `config_live_example.yaml` (`camera_mode: "opencv"`) - reads
from OpenCV VideoCapture (device, file or GStreamer pipeline), debayers and
undistorts. Untested with the Lucid camera.

Run: `xvfb-run -a ./build/m3t_port_tracker config.yaml`
(if a monitor is attached to the Orin, plain `./build/m3t_port_tracker` works).

## 4. Output: `out/poses.csv`

| column | meaning |
|---|---|
| frame, body | frame index, body name |
| tx_m, ty_m, tz_m | body origin in the camera frame [m] (x right, y down, z forward) |
| qw, qx, qy, qz | body orientation in the camera frame |
| sig_r*_deg, sig_t*_mm | 1-sigma from the last Gauss-Newton Hessian, Sigma ~ (-H)^-1, body-frame axes |
| time_ms | camera read + tracking time for the frame |

The sigmas are a model-based approximation: in the synthetic test they were
~2x too optimistic laterally. Scale them against the spread of repeated static
measurements before using them for fusion or gating. They do reliably show
*which* directions are poorly observed (large sig values).

## 5. Synthetic results (f = 400 px, 13 x 30 x 25 mm box at ~11 cm, single view, 2 vCPU)

| view | lateral std | depth bias / std | rotation error mean / max | 1-sigma said |
|---|---|---|---|---|
| head-on | 0.14 / 0.19 mm | -0.4 / 0.4 mm | 1.4 / 4.3 deg | rx, ry 4.8 / 6.6 deg, rz 0.3 deg |
| 30 deg oblique | 0.12 / 0.27 mm | -1.3 / 0.6 mm | 0.9 / 3.2 deg | rx 1.4 deg, ry 0.4 deg, rz 0.3 deg |

~30 ms per frame. Head-on, tilt of a small box is barely observable; view
obliquely, track larger structure, or fuse several views.
