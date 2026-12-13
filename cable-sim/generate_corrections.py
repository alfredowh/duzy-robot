"""Render pre-contact wrist crops from recorded Isaac Sim grasps."""
import argparse
import csv
import fcntl
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS", "PXR_WORK_THREAD_LIMIT"):
    os.environ[key] = "1"

import cv2
import numpy as np
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation
from gripper_frames import (CONTROLLER_FROM_REPAIRED_TCP, REPAIRED_TCP_FROM_CONTROLLER,
                            housing_for_current_grasp)
from camera_config import WRIST, load_calibration
from sim_camera import ROOT, gl
from vision_video import Motion
from relative_servo import relative_label, apply_relative

REL_FIELDS = "local_x_mm local_y_mm local_z_mm rx_deg ry_deg rz_deg".split()

BASE = "/World/Station/Baseplate/"
CROP = (384, 152, 256, 256)
FIELDS = "image plug split group dx_mm dy_mm dyaw_deg height_mm tool_dx_mm tool_dy_mm tool_dz_mm".split()


def pose(xyz_mm, degrees=(0, 0, 0)):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", degrees, degrees=True).as_matrix()
    t[:3, 3] = np.asarray(xyz_mm) / 1000
    return t


def frame(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).RemoveScaleShear()).T


class Samples:
    def __init__(self):
        cv2.setNumThreads(1)
        m = self.motion = Motion(ROOT / "checks/insertion_clearance")
        print(gl.glGetString(gl.GL_RENDERER).decode(), flush=True)
        cal = load_calibration("wrist_camera_calibration.json")
        lens = cal["intrinsics"]
        cam = m.stage.GetPrimAtPath(WRIST)
        def attr(key):
            return cam.GetAttribute("omni:lensdistortion:opencvFisheye:" + key).Get()
        k = np.array(lens["K"])
        d = np.array(lens["D"])
        np.testing.assert_allclose([attr(key) for key in ("fx","fy","cx","cy")],
                                   [k[0,0], k[1,1], k[0,2], k[1,2]], atol=.0001)
        np.testing.assert_allclose([attr(f"k{i}") for i in range(1,5)], d, atol=1e-8)
        assert tuple(attr("imageSize")) == (1024, 768)
        self.camera = cam
        self.tool_camera = REPAIRED_TCP_FROM_CONTROLLER @ np.array(cal["tool_from_camera"]["matrix"])
        self.flip = np.diag([1,-1,-1,1])
        self.housing_tool = pose([0,0,-75.5]) @ self.flip @ CONTROLLER_FROM_REPAIRED_TCP
        actual = np.linalg.inv(frame(m.bodies["WSG50"].GetPrim()) @ self.housing_tool) @ frame(cam) @ self.flip
        np.testing.assert_allclose(actual, self.tool_camera, atol=2e-6)
        self.lens_k, self.lens_d = k,d
        self.set_lens(k,d)
        self.ops = dict(zip(m.bodies,m.ops))
        self.domain = None
        self.camera_delta = np.eye(4)
        self.tilt = [0.,0.]

    def set_lens(self, k, d):
        # Render only the pinhole area needed to sample the fixed fisheye crop.
        x,y,w,h = CROP
        pixels = np.mgrid[y:y+h, x:x+w][::-1].transpose(1,2,0).astype(float)
        rays = cv2.fisheye.undistortPoints(pixels.reshape(-1,1,2), k, d).reshape(h,w,2)
        uv = rays * 500
        origin = np.floor(uv.min((0,1))) - 2
        self.map = (uv-origin).astype(np.float32)
        self.size = tuple(np.ceil(self.map.max((0,1))+3).astype(int))
        self.k = np.array([[500,0,-origin[0]], [0,500,-origin[1]], [0,0,1]])

    def prepare(self, plug):
        m = self.motion
        index = next(i for i,event in m.events.items() if event == plug+" / Ground truth insertion")
        m.set_frame(index)
        self.plug = "Parked"+plug
        if plug == "SFP":
            port, suffix = "PortA_NIC/SFPSocketMouth", "/Geometry/Tip"
            x, z = [0,1,0], [1,0,0]
        else:
            port, suffix = "PortB_SC/SCSocketMouth", "/Geometry/SC_plug_connector/Tip"
            x, z = [0,0,-1], [0,-1,0]
        self.mouth = m.stage.GetPrimAtPath(BASE+port)
        self.rim = frame(self.mouth)
        self.tip = m.stage.GetPrimAtPath(BASE+self.plug+suffix)
        self.seated = np.eye(4)
        self.seated[:3,:3] = np.column_stack((x,np.cross(z,x),z))
        self.reference = dict(zip(m.bodies, m.frames[index].transpose(0,2,1)))
        # Register the old grasp to the repaired housing. The fingers and plug keep their poses.
        housing = self.reference["WSG50"]
        repaired = housing_for_current_grasp(housing, m.jaw_center_x)
        delta = repaired[:3, 3] - housing[:3, 3]
        for name in ("WSG50", "link6"):
            value = self.reference[name].copy()
            value[:3, 3] += delta
            self.reference[name] = value
            self.ops[name].Set(Gf.Matrix4d(value.T.tolist()))
        self.inv_tip = np.linalg.inv(frame(self.tip))
        self.rel = self.inv_tip @ self.reference["WSG50"] @ self.housing_tool

    def randomize(self, rng, relative):
        # The parked plugs reset their USD transform stacks. Move the other one explicitly.
        yaw = rng.uniform(-12,12)
        bx = rng.uniform(-25,25)
        by = rng.uniform(-36,-106.25*abs(np.sin(np.deg2rad(yaw))))
        board = pose([bx,by,0],[0,0,yaw])
        self.station.Set(Gf.Matrix4d((board @ self.station_scale).T.tolist()))
        other = "ParkedSC" if self.plug=="ParkedSFP" else "ParkedSFP"
        self.ops[other].Set(Gf.Matrix4d((board @ self.reference[other]).T.tolist()))
        self.rim = frame(self.mouth)
        np.testing.assert_allclose(self.rim,board @ self.base_rim,atol=1e-6)

        strength = .15 if rng.random()<.2 else 1.
        def jitter(bounds):
            return rng.uniform(-1.,1.,len(bounds))*bounds*strength
        k = self.lens_k.copy()
        k[0,0], k[1,1] = k.diagonal()[:2]*(1+jitter([.012,.012]))
        k[:2,2] += jitter([3,3])
        d = self.lens_d + jitter([.004,.003,.001,.001])
        self.set_lens(k,d)
        mount = jitter([1.5,1.5,1.5,.65,.65,.65])
        self.camera_delta = pose(mount[:3],mount[3:])
        self.relative = relative
        bounds = [.35,2.5,2.5,5.,4.,4.] if relative else [.2,.9,1.2,1.6,.8,1.2]
        grasp = jitter(bounds)
        self.tilt = jitter([.65,.65]) if not relative else np.zeros(2)
        light = [*rng.uniform(-1,1,2),rng.uniform(.45,1.5),0.]
        self.motion.cam.light_direction = light
        ambient = rng.uniform(.32,.68)
        gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT,[ambient]*3+[1.])
        self.domain = dict(board_mm_deg=[bx,by,yaw],strength=strength,K=k.tolist(),D=d.tolist(),
                           mount_mm_deg=mount.tolist(),grasp_mm_deg=grasp.tolist(),
                           tilt_deg=self.tilt.tolist(),light=light,ambient=ambient)
        if relative:
            self.domain.pop("tilt_deg")  # Tilt varies per image in the CSV.
        return pose(grasp[:3],grasp[3:])

    def sample(self, rng, slip, appearance=None, texture=False):
        span = rng.choice([.5,2.,7.], p=[.4,.3,.3])
        x,y = rng.uniform(-span,span,2)
        height = rng.uniform(5,25)
        yaw = rng.uniform(-4,4)
        relative = getattr(self, "relative", False)
        if relative:
            # One grasp per group. Include both approach and near-aligned views.
            span_deg = rng.choice([.5,2.,5.], p=[.35,.3,.35])
            self.tilt = rng.uniform(-span_deg, span_deg, 2)
            yaw = rng.uniform(-span_deg, span_deg)
            height = rng.uniform(12,18)
        if appearance is not None:
            if rng.random() < .35:
                x,y = rng.uniform(-.35,.35,2)
                self.tilt = rng.uniform(-.35,.35,2)
                yaw = rng.uniform(-.35,.35)
                height = rng.uniform(14,16)
            rng = appearance
        target = self.rim @ pose([x,y,height], [*self.tilt,yaw]) @ self.seated
        shift = target @ self.inv_tip
        hand = target @ self.rel @ slip @ np.linalg.inv(self.rel) @ self.inv_tip
        for name in (self.plug,"WSG50","LeftJaw","RightJaw","link6"):
            value = (shift if name == self.plug else hand) @ self.reference[name]
            self.ops[name].Set(Gf.Matrix4d(value.T.tolist()))
        measured = np.linalg.inv(self.rim) @ frame(self.tip)
        np.testing.assert_allclose(measured[:3,3]*1000, [x,y,height], atol=1e-4)
        delta = -measured[:2,3]*1000
        camera = frame(self.camera) @ self.flip
        tool = camera @ np.linalg.inv(self.tool_camera)
        camera = camera @ self.camera_delta
        if self.domain:
            angles = Rotation.from_matrix(measured[:3,:3] @ self.seated[:3,:3].T)
            np.testing.assert_allclose(angles.as_euler("xyz",degrees=True),[*self.tilt,yaw],atol=1e-4)
        tool_delta = tool[:3,:3].T @ self.rim[:3,:2] @ delta
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, [rng.uniform(.36,.75)]*3+[1.])
        src = self.motion.cam.render(self.k @ np.linalg.inv(camera)[:3], self.size,
                                     clipping_range=self.motion.wrist.clipping_range)
        if texture:
            from wrist_layout import vary_background
            src = vary_background(self,src,self.k @ np.linalg.inv(camera)[:3],rng)
        rgb = cv2.remap(src,self.map,None,cv2.INTER_LINEAR)
        rgb = cv2.GaussianBlur(rgb,(5,5),rng.uniform(.4,1.2))
        gain = rng.uniform(.87,1.45)*rng.uniform(.9,1.1,3)
        rgb = cv2.multiply(rgb,(*gain,0.),dtype=cv2.CV_16S)
        noise = rng.normal(0,rng.uniform(1,5),rgb.shape[:2]).astype(np.int16)
        rgb = cv2.add(rgb,cv2.merge([noise]*3),dtype=cv2.CV_8U)
        if self.domain:
            gamma = rng.uniform(.8,1.25)
            rgb = cv2.LUT(rgb,np.round(255*(np.arange(256)/255)**gamma).astype(np.uint8))
            if rng.random()<.35:
                # A soft shadow across the parts. Keep the geometry and labels unchanged.
                a,b = rng.normal(size=2)
                yy,xx = np.ogrid[-128:128,-128:128]
                mask = 1-rng.uniform(.1,.45)*np.clip((a*xx+b*yy+rng.uniform(-90,90))/65,0,1)
                rgb = (rgb*mask[:,:,None]).astype(np.uint8)
        label = [*delta,-yaw,height,*tool_delta]
        if relative:
            grip = self.seated @ self.rel
            virtual = tool @ np.linalg.inv(grip)
            desired = self.rim @ pose([0,0,height]) @ self.seated
            tip = frame(self.tip)
            action = relative_label(virtual, tip, desired)
            corrected = apply_relative(tool, grip, action) @ np.linalg.inv(tool) @ tip
            np.testing.assert_allclose(corrected, desired, atol=1e-7)
            label.extend([*action, *self.tilt])
        return rgb, label


def complete_group(folder, out, plug, group, split, randomize, relative):
    try:
        if randomize:
            json.loads((folder/"domain.json").read_text())
        with (folder/"labels.csv").open() as f:
            rows = list(csv.reader(f))
        if len(rows) != 20:
            return False
        for i, row in enumerate(rows):
            path = folder/f"{i:02}.jpg"
            if (row[:4] != [str(path.relative_to(out)), plug, split, str(group)]
                    or len(row) != len(FIELDS) + (8 if relative else 0)
                    or not np.isfinite(np.asarray(row[4:], dtype=float)).all()
                    or not path.read_bytes().endswith(b"\xff\xd9")):
                return False
        return True
    except (FileNotFoundError, ValueError, csv.Error):
        return False


def worker(args):
    out, start, stop, seed, randomize, gpu, relative, resume, paired = args
    s = Samples()
    if paired:
        from wrist_layout import Layout, layout
        fixtures = Layout(s.motion.stage)
        # Exclude the arm chain. Its recorded joint poses do not follow a displaced gripper.
        s.motion.cam.objects = [(p,k) for p,k in s.motion.cam.objects
                                if "/UF850/Arm/" not in str(p.GetPath())]
    if gpu and not any(gpu_name in gl.glGetString(gl.GL_RENDERER).lower()
                       for gpu_name in (b"nvidia",b"geforce",b"quadro",b"tesla")):
        raise RuntimeError("No NVIDIA OpenGL renderer. Omit --gpu to use Mesa.")
    if randomize:
        station = s.motion.stage.GetPrimAtPath("/World/Station")
        xf = UsdGeom.Xformable(station)
        s.station_scale = np.array(xf.GetLocalTransformation()).T
        s.station = xf.MakeMatrixXform()
    for plug in ("SFP","SC"):
        if randomize:
            s.station.Set(Gf.Matrix4d(s.station_scale.T.tolist()))
        if paired:
            fixtures.reset()
        s.prepare(plug)
        s.base_rim = s.rim.copy()
        assert np.linalg.norm(s.base_rim[:3,3]) < .3, "Check the USD station scale"
        for group in range(start,stop):
            if shutil.disk_usage(out).free < 10*1024**3:
                raise RuntimeError("Less than 10 GiB free")
            split = "test" if group%10==0 else "val" if group%10==1 else "train"
            folder = out/plug/f"{group:05}"
            if resume and folder.is_dir() and complete_group(folder,out,plug,group,split,randomize,relative):
                continue
            folder.mkdir(parents=True,exist_ok=True)
            rng = np.random.default_rng([seed, int(plug=="SC"),group])
            if randomize:
                if paired:
                    fixtures.reset()
                slip = s.randomize(rng, relative)
                if paired:
                    layouts = [layout(rng,rng.random()<.5),layout(rng)]
                    s.domain["layouts"] = layouts
                    s.domain["board_mm_deg"] = layouts[0]["board_mm_deg"]
                (folder/"domain.json").write_text(json.dumps(s.domain,indent=2))
            else:
                slip = pose(rng.uniform(-1,1,3)*[.15,.85,1.2], [0,0,rng.uniform(-1,1)])
            with (folder/"labels.csv").open("w") as f:
                writer = csv.writer(f)
                for i in range(20):
                    if paired:
                        for retry in range(10):
                            views = []
                            pose_seed = [seed,int(plug=="SC"),group,i,5] + ([retry] if retry else [])
                            for index,spec in enumerate(layouts):
                                fixtures.apply(s,spec)
                                view, action = s.sample(np.random.default_rng(pose_seed),slip,rng,
                                                        texture=(index==1 or rng.random()<.25))
                                if index:
                                    np.testing.assert_allclose(action,label,atol=2e-4)
                                else:
                                    label = action
                                views.append(view[48:240,32:224])
                            rgb = np.hstack(views)
                            # Test the actual encoded views before committing a pair.
                            ok, encoded = cv2.imencode(".jpg",rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
                            if not ok:
                                raise IOError(folder)
                            left,right = np.hsplit(cv2.imdecode(encoded,cv2.IMREAD_COLOR),2)
                            if min(np.ptp(left),np.ptp(right))>30 and not np.array_equal(left,right):
                                break
                        else:
                            raise RuntimeError(f"No valid paired observation in {folder}, sample {i}")
                    else:
                        rgb, label = s.sample(rng,slip)
                    path = folder/f"{i:02}.jpg"
                    if paired:
                        path.write_bytes(encoded.tobytes())
                    elif not cv2.imwrite(str(path),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96]):
                        raise IOError(path)
                    writer.writerow([path.relative_to(out),plug,split,group,*np.round(label,7)])
            if group%50==0:
                print(plug,group,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--groups",type=int,default=500)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--seed",type=int,default=261212)
    p.add_argument("--randomize",action="store_true",help="Randomize the scene, grasp, camera and lighting.")
    p.add_argument("--paired",action="store_true",help="v5 paired layouts with shared local action")
    p.add_argument("--relative",action="store_true",help="Randomize grasp and tilt for relative wrist corrections.")
    p.add_argument("--resume",action="store_true",help="Keep complete groups and rebuild partial groups with the same seed.")
    p.add_argument("--gpu",action="store_true",help="Require an NVIDIA EGL renderer.")
    a = p.parse_args()
    if a.paired:
        a.relative = True
    if a.relative:
        a.randomize = True
    if a.gpu:
        os.environ["LIBGL_ALWAYS_SOFTWARE"]="0"
    if min(a.workers,a.groups)<1:
        p.error("Use positive counts")
    if (a.out.parent.absolute() == ROOT / "correction_data" and (a.resume or not a.out.exists())
            and a.out.parent.resolve() == Path("/mnt/Data/forgis_hackathon_2026/duzy-robot/cable-sim/correction_data")):
        from move_data import relocate_corrections
        relocate_corrections()
    a.out = a.out.resolve()
    print(f"Dataset directory: {a.out}",flush=True)
    if a.out.exists() and not a.resume:
        p.error(f"{a.out} exists. Add --resume with the same generation options.")
    a.out.mkdir(parents=True,exist_ok=a.resume)
    lock = (a.out/".generation.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error(f"A generator is already running in {a.out}")
    settings = a.out/"settings.json"
    if a.resume and settings.exists():
        previous = json.loads(settings.read_text())
        for key in ("seed","groups","randomize","relative","gpu","paired"):
            if previous.get(key,False) != getattr(a,key):
                p.error(f"{key} must match {settings}: {previous.get(key,False)}")
        print("Resuming. Only incomplete groups will be rendered.",flush=True)
    elif any(path != a.out/".generation.lock" for path in a.out.iterdir()):
        p.error("Missing settings.json in a non-empty dataset")
    else:
        settings.write_text(json.dumps(vars(a),default=str,indent=2))
    bounds = np.linspace(0,a.groups,min(a.workers,a.groups)+1,dtype=int).tolist()
    jobs = [(a.out,l,r,a.seed,a.randomize,a.gpu,a.relative,a.resume,a.paired) for l,r in zip(bounds,bounds[1:])]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(worker,jobs))
    with (a.out/"labels.csv.tmp").open("w") as f:
        csv.writer(f).writerow(FIELDS + (REL_FIELDS + ["roll_deg","pitch_deg"] if a.relative else []))
        for path in sorted(a.out.glob("*/*/labels.csv")):
            f.write(path.read_text())
    (a.out/"labels.csv.tmp").replace(a.out/"labels.csv")
