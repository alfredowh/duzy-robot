"""Live digital twin of the UF850 cell in Isaac Sim (headless).

Reads joint states from UDP (127.0.0.1:5570), applies them to the simulated UF850 in the team's measured
cell (local-only/sim/team-setup/cable-sim/cable_cell.usda, opened read-only: all edits go to the session
layer), renders one camera and serves the newest frame as MJPEG.

    ~/isaac-sim-6.0.0/python.sh code/twin/isaac_twin.py            # UDP input, kinematic arm
    ~/isaac-sim-6.0.0/python.sh code/twin/isaac_twin.py --demo     # no UDP, slow sweep around home
    ~/isaac-sim-6.0.0/python.sh code/twin/isaac_twin.py --drive    # joint drive targets + physics

UDP message (JSON, one per datagram). Each field is optional; a missing or null field keeps its last value,
and each field keeps its own newest value (different senders may send different fields):
    {"t": 1765560000.12,                      # sender time (s); epoch time gives a true message age
     "leader": [q1..q6],                      # rad, cell joint order joint1..joint6 -> twin arm
     "ghost":  [q1..q6],                      # rad, measured real arm -> translucent ghost arm
     "gripper": 0.044,                        # jaw opening in metres -> slides at -w/2, +w/2
     "objects": {"/World/Station/Baseplate/ParkedSC": [x, y, z, qx, qy, qz, qw]}}   # world frame, m

Output: local-only/sim/twin/frame.jpg (atomic), http://127.0.0.1:8080/stream (MJPEG), /frame.jpg, /stats.
"""

import argparse
import json
import math
import os
import pathlib
import socket
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scene", default=str(REPO / "local-only/sim/team-setup/cable-sim/cable_cell.usda"))
ap.add_argument("--cam", default="/World/Cell/CellView", help="camera prim to render")
ap.add_argument("--res", default="800x600", help="render resolution WxH")
ap.add_argument("--fps", type=float, default=4.0, help="render rate")
ap.add_argument("--physics-hz", type=float, default=None,
                help="physics rate; default 240 (scene's rate) in kinematic mode, 60 with --drive")
ap.add_argument("--kin-steps", type=int, default=1,
                help="kinematic mode: physics steps per rendered frame (physics runs only to move the arm)")
ap.add_argument("--subframes", type=int, default=2, help="RTX subframes per render (1: faster, more motion ghosting)")
ap.add_argument("--gpu-dynamics", action="store_true",
                help="keep the scene's GPU dynamics (default: CPU dynamics in the session layer, faster for this scene)")
ap.add_argument("--drive", action="store_true", help="use joint drive targets with physics (default: kinematic teleport)")
ap.add_argument("--demo", action="store_true", help="no UDP; sweep the joints slowly around the home pose")
ap.add_argument("--no-ghost", action="store_true", help="do not add the translucent ghost arm")
ap.add_argument("--udp", default="127.0.0.1:5570")
ap.add_argument("--http", default="127.0.0.1:8080", help="MJPEG server address ('' to disable)")
ap.add_argument("--out", default=str(REPO / "local-only/sim/twin"))
ap.add_argument("--quality", type=int, default=80, help="JPEG quality")
ap.add_argument("--seconds", type=float, default=0.0, help="quit after this many seconds (0: run until Ctrl-C)")
ap.add_argument("--snap", action="append", default=[], metavar="SEC=NAME",
                help="save a copy of the frame at this time, e.g. 10=demo_1.jpg (repeatable)")
ap.add_argument("--check-fk", action="store_true", help="compare twin link6 poses with the cell URDF's FK, then quit")
ap.add_argument("--gui", action="store_true", help="show the Isaac Sim window (debug)")
args = ap.parse_args()
if args.physics_hz is None:
    args.physics_hz = 60.0 if args.drive else 240.0
args.scene = str(pathlib.Path(args.scene).resolve())  # relative paths break the scene's relative references
OUT = pathlib.Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
W, H = (int(v) for v in args.res.lower().split("x"))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.gui, "width": W, "height": H})

import io  # noqa: E402

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from omni.physx import get_physx_simulation_interface  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils  # noqa: E402

CELL_JOINTS = [f"joint{i}" for i in range(1, 7)]  # real cell's names (URDF J1..J6), rad
ARM = "/World/Cell/UF850/Arm"
GHOST = "/World/Twin/Ghost"
SLIDES = ("LeftSlide", "RightSlide")  # prismatic, metres; left = -w/2, right = +w/2


def log(*a):
    print("[twin]", *a, flush=True)


# ---------------------------------------------------------------- stage
ctx = omni.usd.get_context()
if not ctx.open_stage(args.scene):
    raise SystemExit(f"cannot open {args.scene}")
while ctx.get_stage_loading_status()[2] > 0:
    app.update()
stage = ctx.get_stage()
stage.SetEditTarget(stage.GetSessionLayer())  # never write to the team's files
log("opened", args.scene)


def describe_arm(root):
    """Articulation root, the six revolute joints (name -> path, limits in deg)."""
    roots = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    joints = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            joints[p.GetName()] = (p.GetPath().pathString, j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get())
    return [r.GetPath().pathString for r in roots], joints


roots, joints = describe_arm(ARM)
log("articulation root(s):", roots)
for name, (path, lo, hi) in joints.items():
    log(f"  revolute {name:8s} {path}  limits [{lo:.1f}, {hi:.1f}] deg")
missing = [n for n in CELL_JOINTS if n not in joints]
if missing:
    raise SystemExit(f"joints {missing} not found under {ARM}")
HOME = np.deg2rad([stage.GetPrimAtPath(joints[n][0]).GetAttribute("state:angular:physics:position").Get()
                   for n in CELL_JOINTS])
LIMITS = np.deg2rad([[joints[n][1], joints[n][2]] for n in CELL_JOINTS])
log("home (rad):", np.round(HOME, 4).tolist())


def world_matrix(path):
    return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def add_ghost():
    """A second UF850 (same asset, same base pose): no collisions, no gravity, translucent, set kinematically."""
    arm = stage.GetPrimAtPath(ARM)
    ref = [r for r in arm.GetMetadata("references").GetAddedOrExplicitItems()][0]
    asset = ref.assetPath
    if not os.path.isabs(asset):  # relative to the layer that authored it
        asset = str((pathlib.Path(args.scene).parent / asset).resolve())
    UsdGeom.Xform.Define(stage, "/World/Twin")
    g = UsdGeom.Xform.Define(stage, GHOST)
    g.GetPrim().GetReferences().AddReference(asset)
    m = world_matrix(ARM)
    xf = UsdGeom.Xformable(g)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)
    # The asset's link visuals and colliders are instanceable: edits inside them are not allowed. So the ghost's
    # "collisions" instances are deactivated (no contacts with the twin) and its "visuals" are un-instanced
    # (so the translucent material can be bound).
    visuals = []
    for p in list(Usd.PrimRange(g.GetPrim())):
        if p.GetName() == "collisions" and p.IsInstance():
            p.SetActive(False)
        elif p.GetName() == "visuals" and p.IsInstance():
            p.SetInstanceable(False)
            visuals.append(p.GetPath())
    for p in Usd.PrimRange(g.GetPrim()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            p.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
    # translucent cyan material, stronger than the asset's own bindings
    mat = UsdShade.Material.Define(stage, "/World/Twin/GhostLook")
    sh = UsdShade.Shader.Define(stage, "/World/Twin/GhostLook/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1, 0.85, 1.0))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.25, 0.35))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.35)
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    for path in visuals:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    log("ghost arm added at", GHOST, "from", asset)


if not args.no_ghost:
    add_ghost()

# ---------------------------------------------------------------- physics (manual stepping, timeline stays stopped)
if not args.gpu_dynamics:  # measured: CPU 14 ms/step vs GPU 17 ms/step for this 42-body scene (USD write-back on)
    for p in stage.Traverse():
        if p.HasAPI("PhysxSceneAPI") or p.IsA(UsdPhysics.Scene):
            if p.GetAttribute("physxScene:enableGPUDynamics"):
                p.GetAttribute("physxScene:enableGPUDynamics").Set(False)
                p.GetAttribute("physxScene:broadphaseType").Set("MBP")
                log("CPU dynamics for", p.GetPath())
sim = get_physx_simulation_interface()
stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
if stage_id < 0:
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
sim.attach_stage(stage_id)
DT = 1.0 / args.physics_hz
sim_time = 0.0


def step(n=1):
    global sim_time
    for _ in range(n):
        sim.simulate(DT, sim_time)
        sim.fetch_results()
        sim_time += DT


step(1)
import omni.physics.tensors as tensors  # noqa: E402

view = tensors.create_simulation_view("numpy", stage_id)


def arm_view(root):
    v = view.create_articulation_view(root + "/*")
    if v.count != 1:
        v = view.create_articulation_view(root)
    assert v.count == 1, f"articulation under {root}: count {v.count}"
    names = list(v.shared_metatype.dof_names)
    return v, names, np.array([names.index(n) for n in CELL_JOINTS])


arm, dof_names, arm_idx = arm_view(ARM)
log("twin articulation DOFs:", dof_names)
slide_idx = [dof_names.index(s) if s in dof_names else None for s in SLIDES]
if None in slide_idx:
    log("gripper slides are not articulation DOFs: using USD drive targets for", SLIDES)
ghost = None
if not args.no_ghost:
    ghost, gnames, ghost_idx = arm_view(GHOST)
    log("ghost articulation DOFs:", gnames)
ONE = np.array([0], dtype=np.int32)

q_full = arm.get_dof_positions().copy()


def apply_arm(q, width):
    """q: 6 joint angles (rad) in cell order; width: jaw opening (m) or None."""
    target = q_full.copy()
    target[0, arm_idx] = np.clip(q, LIMITS[:, 0], LIMITS[:, 1])
    if width is not None:
        w = float(np.clip(width, 0.0, 0.11))
        for i, s in zip(slide_idx, (-0.5, 0.5)):
            if i is not None:
                target[0, i] = s * w
        if None in slide_idx:
            for name, s in zip(SLIDES, (-0.5, 0.5)):
                UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"/World/Cell/UF850/{name}"), "linear") \
                    .GetTargetPositionAttr().Set(s * w)
    q_full[:] = target
    arm.set_dof_position_targets(target, ONE)
    if not args.drive:
        arm.set_dof_positions(target, ONE)
        arm.set_dof_velocities(np.zeros_like(target), ONE)


def apply_ghost(q):
    if ghost is None:
        return
    g = ghost.get_dof_positions().copy()
    g[0, ghost_idx] = q
    ghost.set_dof_positions(g, ONE)
    ghost.set_dof_position_targets(g, ONE)
    ghost.set_dof_velocities(np.zeros_like(g), ONE)


xcache = UsdGeom.XformCache()


def set_world_pose(path, pose7):
    """Teleport a prim to a world pose [x,y,z,qx,qy,qz,qw] with USD xformOps (session layer)."""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return False
    x, y, z, qx, qy, qz, qw = (float(v) for v in pose7)
    world = Gf.Matrix4d().SetRotate(Gf.Quatd(qw, qx, qy, qz)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z))
    xf = UsdGeom.Xformable(prim)
    if xf.GetResetXformStack():  # ops are already world-space (the plugs use this)
        local = world
    else:
        xcache.Clear()
        local = world * xcache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
    ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
    t = ops.get("xformOp:translate") or xf.AddTranslateOp()
    o = ops.get("xformOp:orient") or xf.AddOrientOp()
    if set(ops) - {"xformOp:translate", "xformOp:orient", "xformOp:scale"}:
        reset = xf.GetResetXformStack()
        xf.ClearXformOpOrder()
        t, o = xf.AddTranslateOp(), xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        xf.SetResetXformStack(reset)
    ttype = Gf.Vec3f if t.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else Gf.Vec3d
    t.Set(ttype(*local.ExtractTranslation()))
    r = local.RemoveScaleShear().ExtractRotationQuat()
    qtype = Gf.Quatf if o.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else Gf.Quatd
    o.Set(qtype(r.GetReal(), *r.GetImaginary()))
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        # A synced body follows the measured pose: kinematic, so it cannot fall or fight its joints (the plugs are
        # chained to the 30-link cable; a dynamic teleport made the chain explode). Kinematic bodies still pull the cable.
        rb = UsdPhysics.RigidBodyAPI(prim)
        if not rb.GetKinematicEnabledAttr().Get():
            rb.CreateKinematicEnabledAttr(True)
            log("objects: made kinematic", path)
    return True


# ---------------------------------------------------------------- FK check against the cell URDF
URDF = REPO / "code/cell/forgisx-december-docs/ros2_ws/src/robot/robot_sdk/test/data/models/uf850.urdf"


def urdf_fk(q):
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation as R
    m = np.eye(4)
    js = {j.get("name"): j for j in ET.parse(URDF).getroot().iter("joint")}
    for k, name in enumerate(["J1", "J2", "J3", "J4", "J5", "J6"]):
        o = js[name].find("origin")
        t = np.eye(4)
        t[:3, :3] = R.from_euler("xyz", [float(v) for v in o.get("rpy").split()]).as_matrix()
        t[:3, 3] = [float(v) for v in o.get("xyz").split()]
        rz = np.eye(4)
        rz[:3, :3] = R.from_rotvec([0, 0, q[k]]).as_matrix()
        m = m @ t @ rz
    return m


def check_fk():
    link_names = list(arm.shared_metatype.link_names)
    log("links:", link_names)
    base_name = [n for n in link_names if n in ("link_base", "base_link", "base", "link0", "world")]
    rng = np.random.default_rng(0)
    worst = 0.0
    for k in range(6):
        q = HOME if k == 0 else np.clip(HOME + rng.uniform(-0.6, 0.6, 6), LIMITS[:, 0], LIMITS[:, 1])
        apply_arm(q, None)
        step(2)
        tr = arm.get_link_transforms()[0]  # (links, 7) x y z qx qy qz qw, world

        def mat(i):
            from scipy.spatial.transform import Rotation as R
            m = np.eye(4)
            m[:3, :3] = R.from_quat(tr[i, 3:]).as_matrix()
            m[:3, 3] = tr[i, :3]
            return m
        b = mat(link_names.index(base_name[0]))
        l6 = mat(link_names.index("link6"))
        rel = np.linalg.inv(b) @ l6
        ref = urdf_fk(q)
        dp = np.linalg.norm(rel[:3, 3] - ref[:3, 3]) * 1000
        from scipy.spatial.transform import Rotation as R
        da = np.rad2deg(R.from_matrix(rel[:3, :3].T @ ref[:3, :3]).magnitude())
        worst = max(worst, dp)
        log(f"FK q={np.round(q, 3).tolist()}  link6 vs URDF: {dp:.2f} mm, {da:.2f} deg  (twin q read back "
            f"{np.round(arm.get_dof_positions()[0, arm_idx], 3).tolist()})")
    log(f"FK check worst position error {worst:.2f} mm (base link '{base_name[0]}')")


# ---------------------------------------------------------------- UDP input (newest value per field)
class Inbox:
    def __init__(self, addr):
        host, port = addr.rsplit(":", 1)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # no SO_REUSEADDR: a second twin on the same port must fail, not silently steal the datagrams
        self.sock.bind((host, int(port)))
        self.sock.setblocking(False)
        self.value = {}  # field -> newest value
        self.recv = {}  # field -> receive wall time
        self.sent = {}  # field -> sender "t"
        self.count = 0
        self.bad = 0
        self.objects = {}  # prim path -> pose (pending)

    def poll(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (BlockingIOError, InterruptedError):
                return
            now = time.time()
            try:
                msg = json.loads(data)
                t = msg.get("t")
                for f in ("leader", "ghost", "gripper"):
                    v = msg.get(f)
                    if v is None:
                        continue
                    if f != "gripper" and len(v) != 6:
                        raise ValueError(f"{f} needs 6 values")
                    self.value[f] = np.asarray(v, dtype=float) if f != "gripper" else float(v)
                    self.recv[f], self.sent[f] = now, t
                if msg.get("objects"):
                    self.objects.update(msg["objects"])
                    self.recv["objects"], self.sent["objects"] = now, t
                self.count += 1
            except (ValueError, TypeError, AttributeError) as e:
                self.bad += 1
                if self.bad < 5:
                    log("bad message:", e, data[:120])

    def age_ms(self, f):
        """Message age: now - sender t when t looks like epoch time, else now - receive time."""
        if f not in self.recv:
            return None
        now = time.time()
        t = self.sent.get(f)
        if isinstance(t, (int, float)) and abs(now - t) < 3600:
            return (now - t) * 1000
        return (now - self.recv[f]) * 1000


# ---------------------------------------------------------------- frame output: file + HTTP MJPEG
class Frames:
    def __init__(self):
        self.jpeg = None
        self.seq = 0
        self.cond = threading.Condition()
        self.stats = {}

    def put(self, jpeg):
        with self.cond:
            self.jpeg, self.seq = jpeg, self.seq + 1
            self.cond.notify_all()

    def wait(self, seq, timeout=5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout)
            return self.jpeg, self.seq


frames = Frames()


def serve_http(addr):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/frame.jpg":
                jpeg = frames.jpeg
                if jpeg is None:
                    self.send_error(503, "no frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(jpeg)
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                seq = -1
                try:
                    while True:
                        jpeg, seq = frames.wait(seq)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif path == "/stats":
                body = json.dumps(frames.stats).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            else:
                body = b'<html><body style="margin:0;background:#111"><img src="/stream" style="width:100%"></body></html>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body)

    host, port = addr.rsplit(":", 1)
    srv = ThreadingHTTPServer((host, int(port)), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"MJPEG on http://{host}:{port}/stream , single frame /frame.jpg , stats /stats")
    return srv


# ---------------------------------------------------------------- camera
if not stage.GetPrimAtPath(args.cam).IsValid():
    raise SystemExit(f"camera {args.cam} not found")
product = rep.create.render_product(args.cam, (W, H))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach(product)


def render():
    """One render of the current state; returns an HxWx3 uint8 array or None.
    app.update() alone leaves the rgb annotator empty here; the orchestrator step fills it."""
    rep.orchestrator.step(delta_time=0, rt_subframes=args.subframes, pause_timeline=True)
    img = np.asarray(rgb.get_data())
    if img.ndim != 3 or img.shape[0] != H:
        return None
    return img[:, :, :3]


def write_frame(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=args.quality)
    jpeg = buf.getvalue()
    tmp = OUT / "frame.jpg.tmp"
    tmp.write_bytes(jpeg)
    os.replace(tmp, OUT / "frame.jpg")
    frames.put(jpeg)
    return jpeg


# ---------------------------------------------------------------- main loop
def demo_pose(t):
    amp = np.array([0.35, 0.20, 0.20, 0.50, 0.35, 0.60])
    per = np.array([12.0, 9.0, 7.0, 10.0, 8.0, 6.0])
    return HOME + amp * np.sin(2 * math.pi * t / per)


try:
    apply_arm(HOME, 0.044)
    apply_ghost(HOME)
    step(4)
    if ghost is not None:  # both arms at home: their flanges must coincide
        l6 = list(arm.shared_metatype.link_names).index("link6")
        g6 = list(ghost.shared_metatype.link_names).index("link6")
        d = np.linalg.norm(arm.get_link_transforms()[0, l6, :3] - ghost.get_link_transforms()[0, g6, :3]) * 1000
        log(f"ghost vs twin link6 at home: {d:.2f} mm")
    if args.check_fk:
        check_fk()
        raise SystemExit(0)
    for _ in range(20):  # warm up the renderer (first frames are empty)
        img = render()
        if img is not None and img.std() > 3:
            write_frame(img)
            break
    inbox = None if args.demo else Inbox(args.udp)
    if inbox:
        log("listening on udp", args.udp)
    if args.http:
        serve_http(args.http)
    snaps = sorted((float(s.split("=")[0]), s.split("=")[1]) for s in args.snap)
    log(f"mode: {'drive targets + physics' if args.drive else 'kinematic teleport'}"
        f"{' + demo sweep' if args.demo else ''}, physics {args.physics_hz:.0f} Hz, render {args.fps} fps "
        f"{W}x{H} from {args.cam}")

    t0 = time.perf_counter()
    next_render = t0
    next_stat = t0 + 1.0
    sim_clock = 0.0  # simulated seconds since t0
    acc = {"phys_ms": 0.0, "steps": 0, "render_ms": 0.0, "jpeg_ms": 0.0, "renders": 0, "apply_ms": 0.0, "loops": 0, "age_ms": 0.0, "aged": 0}
    ghost_q = None
    last_obj = None
    leader_q, width = HOME, 0.044
    while app.is_running():
        now = time.perf_counter()
        el = now - t0
        if args.seconds and el > args.seconds:
            break
        # ---- input
        ta = time.perf_counter()
        if args.demo:
            leader_q = demo_pose(el)
            width = 0.05 + 0.03 * math.sin(2 * math.pi * el / 5.0)
            ghost_q = demo_pose(max(0.0, el - 0.6)) if ghost is not None else None  # lagging "real arm"
        else:
            inbox.poll()
            leader_q = inbox.value.get("leader", leader_q)
            width = inbox.value.get("gripper", width)
            ghost_q = inbox.value.get("ghost")
            if inbox.objects:
                for path, pose in list(inbox.objects.items()):
                    try:
                        if set_world_pose(path, pose):
                            last_obj = path
                        else:
                            log("objects: no prim", path)
                    except Exception as e:  # a bad pose must not stop the twin
                        log("objects: cannot set", path, repr(e))
                inbox.objects.clear()
        render_due = now >= next_render
        if args.drive or render_due:  # kinematic: only the state at render time matters
            apply_arm(leader_q, width)
            if ghost_q is not None:
                apply_ghost(ghost_q)
            if render_due and inbox and inbox.age_ms("leader") is not None:  # age of the leader state in this frame
                acc["age_ms"] += inbox.age_ms("leader")
                acc["aged"] += 1
            acc["apply_ms"] += (time.perf_counter() - ta) * 1000
            acc["loops"] += 1
        # ---- physics. drive: real time (catch up, at most 8 steps per loop, drop what cannot be caught up).
        # kinematic: only --kin-steps steps before each render (the teleport needs one step to show).
        n = min(8, max(1, int((el - sim_clock) / DT))) if args.drive else (args.kin_steps if render_due else 0)
        if n:
            tp = time.perf_counter()
            step(n)
            acc["phys_ms"] += (time.perf_counter() - tp) * 1000
            acc["steps"] += n
        sim_clock = max(sim_clock + n * DT, el - 0.1) if args.drive else el
        # ---- render
        if render_due:
            next_render = max(next_render + 1.0 / args.fps, now)
            tr = time.perf_counter()
            img = render()
            tj = time.perf_counter()
            if img is not None:
                write_frame(img)
                while snaps and el >= snaps[0][0]:
                    (OUT / snaps[0][1]).write_bytes(frames.jpeg)
                    log("saved", OUT / snaps[0][1])
                    snaps.pop(0)
            acc["render_ms"] += (tj - tr) * 1000
            acc["jpeg_ms"] += (time.perf_counter() - tj) * 1000
            acc["renders"] += 1
        # ---- stats
        if now >= next_stat:
            next_stat += 1.0
            s = {
                "t": round(el, 1),
                "physics_step_ms": round(acc["phys_ms"] / max(1, acc["steps"]), 3),
                "steps_per_s": acc["steps"],
                "render_ms": round(acc["render_ms"] / max(1, acc["renders"]), 1),
                "jpeg_ms": round(acc["jpeg_ms"] / max(1, acc["renders"]), 1),
                "renders_per_s": acc["renders"],
                "apply_ms": round(acc["apply_ms"] / max(1, acc["loops"]), 3),
            }
            if args.drive:
                s["realtime_lag_s"] = round(el - sim_clock, 2)
            if acc["aged"]:
                s["leader_age_at_render_ms"] = round(acc["age_ms"] / acc["aged"], 1)
            if inbox:
                for f in ("leader", "ghost", "gripper"):
                    a = inbox.age_ms(f)
                    s[f"{f}_age_ms"] = None if a is None else round(a, 1)
                s["msgs"] = inbox.count
            s["q_twin"] = np.round(arm.get_dof_positions()[0, arm_idx], 3).tolist()
            if last_obj:  # read back the last teleported prim (after physics) to show the object sync works
                s["last_object"] = {last_obj: np.round(np.array(world_matrix(last_obj).ExtractTranslation()), 4).tolist()}
            frames.stats = s
            log(json.dumps(s))
            acc = {k: 0 for k in acc}
        # pace the loop: no busy spin when we are ahead of wall time
        if args.drive:
            ahead = sim_clock - (time.perf_counter() - t0)
            if ahead > 0.002:
                time.sleep(min(ahead, 0.01))
        else:
            time.sleep(max(0.0, min(0.005, next_render - time.perf_counter())))
except KeyboardInterrupt:
    pass
except SystemExit:
    pass
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    log("closing")
    try:
        sim.detach_stage()
    except Exception:
        pass
    app.close()
