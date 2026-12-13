"""Paired cam1 + cam2 renders of a plug near its socket, with exact correction labels (fused insertion network).

Built on generate_corrections.Samples (Michał): the same scene, grasp and socket frames. Changes for this model:
- the inside of both SFP cages on the NIC is dark, as on the real card (flat lighting rendered it as bright as the bracket);
- the arm follows the hand: inverse kinematics of the UF850 joints in the USD (arm_ik.py), started from the nearest
  recorded insertion frame, places every link (no gap between links; exact to the solver tolerance);
- the SFP label is replaced by random white labels with dark text and a CE mark (the real module), sometimes the original;
- random lighting: two directional lights, ambient, specular highlights; image-level exposure with clipping, colour
  cast, gamma, vignetting, shadow, blur, noise and JPEG at a random stream resolution;
- random translucent fibre-tape strips on the board, a random orange cable from the plug's rear end;
- the plug pose in the gripper varies (pivot about the jaw closing axis GRIP_PIVOT_CENTRE_DEG +- GRIP_PIVOT_DEG), the board moves and
  turns, cam1's pose and cam2's mount vary.

Labels are in the socket frame (x, y across the opening, z out of the socket), about the plug tip:
d = (dx, dy) mm moves the tip onto the socket axis; phi (rotation vector, deg) turns the plug into the socket's
orientation. Applying both gives the aligned plug at the same height. The height above the mouth is an extra output.
"""
import math
import os

import cv2
import numpy as np

import sim_camera   # first: it selects the EGL platform before PyOpenGL loads
from OpenGL import GL as gl
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation as Rot

from camera_config import MAST_SIZE
from generate_corrections import Samples, frame, pose
from sim_camera import triangles
import arm_ik
import gripper_frames
import fusion_prep as fp

STAGES = {
    # xy: mm per axis; rot: deg about socket x, y, z; height: mm above the mouth; boxes in reference pixels
    "fine": dict(xy=4.0, rot=(6.0, 6.0, 6.0), height=(3.0, 20.0), cam1_box=384, cam2_box=320),
    "coarse": dict(xy=20.0, rot=(20.0, 20.0, 20.0), height=(25.0, 50.0), cam1_box=576, cam2_box=448),
}
# the real plug enters its socket turned this much about the socket axis vs the CAD (2026-12-13: on the cell the SFP label
# faces away from the NIC heatsink; in the CAD it faced the heatsink side). Labels are in the turned socket axes.
FLIP_ABOUT_AXIS_DEG = {"SFP": 180.0}
# the plug alone rolled about its own long axis at the port target (hand and camera unchanged): on the cell (2026-12-13,
# repaired gripper) the SFP label faces the wrist camera in Port A; the run A renders showed the bare side
PORT_ROLL_DEG = {"SFP": 180.0}
# plug pivot between the fingers about the jaw closing axis (tool x), relative to the recorded sim grasp. Measured on the cell
# 2026-12-13 (seated SFP, fusion_dryrun --record-seated): +26.0 deg about tool x (other axes < 1 deg). Range +-20 around it.
GRIP_PIVOT_CENTRE_DEG = {"SFP": 0.0, "SC": 0.0}   # CAD grasp (2026-12-13 repaired gripper); the old human SFP grasp was +26   # SC: the steep grasp is out of the sim arm's reach (joint limits); real SC grasp not measured yet
GRIP_PIVOT_DEG = 20.0
GRIP_OTHER_DEG = 0.0   # parallel jaws: a clamped plug can only turn about the closing axis (anything else opens a gap)
GRIP_MM = (0.3, 1.5, 2.0)  # along the closing axis, then the other two tool axes (only when GRIP_TIP_MM has no entry)
# where the plug tip (the plug point at the cage mouth when seated) sits in the FLANGE frame (link6, mm), the real gripper:
# - the fingers hold the plug off the flange axis: contact midpoint 67 mm from the housing's left edge, 78 from the right
#   (ruler, 2026-12-13) = 5.5 mm; the seated record says 8.9 mm along flange +x. Centre 7.0, range +-3.5 covers both.
# - depth: the seated record puts the tip at 178 mm from the flange (fingertips at the cage mouth); the sim's recorded grasp
#   had it at 211 (fingertips 33 mm short of the cage). y from the record (4.8).
# SC: not measured; the same finger offset in x, the sim's depth with a wide range until a seated SC record exists.
# 2026-12-13 update: the repaired-gripper CAD (feature/cable-insertion-sim, gripper_frames.py) puts the jaw midpoint 5 mm
# along flange -x (78 mm from the image-left housing edge in the wrist view; Kosma's ruler: 67/78 mm seen from the front,
# the same side). The CAD grasp is the centre (None = the sim's recorded grasp on the repaired housing); the ranges cover
# the estimate's error. The morning +7 mm / 178 mm came from a record that carried the board error and a hand grasp.
GRIP_TIP_MM = {"SFP": None, "SC": None}
# where the fingers hold the plug, in the plug's own terms (mm): along the jaw closing axis (off-centre contact), across the
# finger, and along the plug (the grasp depth: tip to grasp point 47 mm SFP / 22 mm SC in the CAD)
GRIP_TIP_RANGE_MM = {"SFP": (2.5, 2.0, 4.0), "SC": (2.5, 2.0, 4.0)}
CAM1_JITTER = (0.015, 2.0)  # m, deg: calibration error. The board, not the camera, moves (see BOARD_RANGE)
CAM1_CLIP = (0.10, 10.0)    # m: the near plane keeps the camera's own case and post out of the image
BOARD_RANGE = dict(x=(-40, 40), y=(-40, 40), yaw=(-12, 12))   # mm, mm, deg around board_centre
MIN_CAM2_VIS = 0.3          # the plug is always in the wrist view on the cell; redraw samples where the arm hides it
CAM2_MOUNT = (3.0, 2.0)    # mm, deg: the hand-eye methods disagreed by several mm and degrees
CAM1_CENTRE_NOISE_PX = 15.0
INSERT_WINDOW = {"SFP": (178, 358), "SC": (533, 619)}   # recorded ground-truth insertion frames
HOLDER_WINDOW = {"SFP": (12, 123), "SC": (384, 494)}     # recorded approach + extraction at the start holder
OPEN_FRAME = {"SFP": 40, "SC": 420}                      # a recorded frame with the gripper fully open (52 mm)
# what one scene group shows: (target, mode) -> share. target: "port" (Port A / SC port) or "holder" (start holder);
# mode: "insert" (plug in the gripper, put it in) or "pick" (plug seated in the target, gripper open above it: take it out).
# Labels are the same in both modes: the correction that brings the plug (held, or where it would be if grasped now) onto
# the target's axis, in the target's socket axes.
# run B: each part moves on its own relative to the board, about its centre: up to (mm in x/y, yaw deg, tilt deg).
# Off by default; FUSION_PART_JITTER="10,5,2" (fusion_generate.py --part-jitter) switches it on.
# finger colours per scene group: the real fingers were black and taped (photo 2026-12-13), the CAD's printed tips are teal and
# the sensor fingers light grey; the network must not depend on it. (rgb, weight); the tip takes the body colour half the time.
FINGER_COLOURS = [((0.06, 0.06, 0.07), 3), ((0.16, 0.16, 0.17), 2), ((0.35, 0.36, 0.38), 1), ((0.64, 0.65, 0.66), 1),
                  ((0.16, 0.49, 0.51), 1), ((0.85, 0.85, 0.83), 0.5)]
PART_JITTER = tuple(float(v) for v in os.environ.get("FUSION_PART_JITTER", "0,0,0").split(","))
PARTS = {("port", "SFP"): "PortA_NIC", ("port", "SC"): "PortB_SC", ("holder", "SFP"): "SFPPark", ("holder", "SC"): "SCPark"}
TASKS = {("port", "insert"): 0.35, ("holder", "insert"): 0.25, ("holder", "pick"): 0.25, ("port", "pick"): 0.15}
CAGE_HALF = (7.6, 6.2)     # mm, SFP cage opening half sizes (cage A measured from the CAD)
CAGE_A_CENTRE = (-0.65, 0.0)
BOARD = "/World/Station/Baseplate/taskboard_3_rail_version"


# ---------------------------------------------------------------- port interiors
def _cage_mask():
    """function(prim, world triangles, normals) -> bool mask of faces inside an SFP cage of the NIC.
    The socket frame is read from the prim's own stage (Motion opens its own stage and may offset the board)."""
    centres = [np.array(CAGE_A_CENTRE)]
    cache = {}

    def local(prim, faces_world, normals):
        rim = frame(prim.GetStage().GetPrimAtPath("/World/Station/Baseplate/PortA_NIC/SFPSocketMouth"))
        inv = np.linalg.inv(rim)
        c = faces_world.mean(1)
        cl = (inv @ np.c_[c, np.ones(len(c))].T).T[:, :3] * 1000
        nl = normals @ rim[:3, :3]
        return cl, nl

    def find_second(stage):
        # the second cage sits beside cage A along socket y; pick the offset with the most inward-facing faces
        pts = []
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Station/Baseplate/PortA_NIC/NIC_card")):
            if p.GetTypeName() == "Mesh":
                v, f = triangles(p)
                w = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
                t = (w @ np.c_[v, np.ones(len(v))].T).T[:, :3][f]
                n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                pts.append(local(p, t, n))
        cl = np.concatenate([a for a, _ in pts])
        nl = np.concatenate([b for _, b in pts])
        best, score = None, 0
        for oy in np.arange(-30, 30.01, 0.25):
            if abs(oy) < 15:
                continue
            c = np.array([CAGE_A_CENTRE[0], oy])
            sc = int(_inside(cl, nl, c).sum())
            if sc > score:
                best, score = c, sc
        return best, score

    def mask(prim, faces_world, normals):
        if "/PortA_NIC/NIC_card/" not in str(prim.GetPath()):
            return None
        if "second" not in cache:
            cache["second"] = find_second(prim.GetStage())
            if cache["second"][0] is not None:
                centres.append(cache["second"][0])
        cl, nl = local(prim, faces_world, normals)
        m = np.zeros(len(cl), bool)
        for c in centres:
            m |= _inside(cl, nl, c)
        return m

    mask.centres = centres
    mask.cache = cache
    return mask


def _inside(cl, nl, c):
    """faces behind the mouth, inside the opening, facing the cage axis (inner walls, floor, rear connector)"""
    hx, hy = CAGE_HALF
    rx, ry = cl[:, 0] - c[0], cl[:, 1] - c[1]
    box = (np.abs(rx) < hx) & (np.abs(ry) < hy) & (cl[:, 2] < -0.3) & (cl[:, 2] > -60)
    radial = np.c_[rx, ry]
    norm = np.linalg.norm(radial, axis=1, keepdims=True)
    inward = ((nl[:, :2] * radial).sum(1) / np.maximum(norm[:, 0], 1e-6) < 0.3) | (nl[:, 2] > 0.7)
    return box & inward


DARK_PARTS = ("/WSG50/WristCamera/Case",)   # white in the CAD, dark on the cell (IMG_5008)


def patch_renderer():
    """compile NIC faces inside the cages dark, recolour parts that differ from the cell; before the Camera is built"""
    surface = sim_camera.surface

    def recoloured(prim):
        color, path = surface(prim)
        if str(prim.GetPath()).endswith(DARK_PARTS):
            return (0.13, 0.13, 0.14), None
        return color, path

    sim_camera.surface = recoloured
    mask_of = _cage_mask()
    original = sim_camera.Camera.compile

    def compile(self, prim):
        m = None
        if "/PortA_NIC/NIC_card/" in str(prim.GetPath()):
            v, f = triangles(prim)
            w = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
            t = (w @ np.c_[v, np.ones(len(v))].T).T[:, :3][f]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            m = mask_of(prim, t, n)
        if m is None or not m.any():
            return original(self, prim)
        return _compile_split(self, prim, m)

    sim_camera.Camera.compile = compile
    return mask_of


def _compile_split(cam, prim, dark):
    """Michał's compile, with the faces in `dark` drawn near black and without texture"""
    vertices, faces = triangles(prim)
    v = vertices[faces].astype("f")
    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
    color, path = sim_camera.surface(prim)
    uv = None
    if path:
        if path not in cam.textures:
            data = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            cam.upload_texture(path, data[::-1].copy())
        uv = np.array(prim.GetAttribute("primvars:st").Get())[faces]
    handle = gl.glGenLists(1)
    gl.glNewList(handle, gl.GL_COMPILE)
    for sel, dim in ((~dark, False), (dark, True)):
        if not sel.any():
            continue
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
        gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
        gl.glVertexPointerf(v[sel].reshape(-1, 3))
        gl.glNormalPointerf(normals[sel].repeat(3, axis=0))
        tex = path is not None and not dim
        if tex:
            gl.glEnableClientState(gl.GL_TEXTURE_COORD_ARRAY)
            gl.glTexCoordPointerf(uv[sel].reshape(-1, 2))
            gl.glEnable(gl.GL_TEXTURE_2D)
            gl.glBindTexture(gl.GL_TEXTURE_2D, cam.textures[path])
        gl.glColor3f(*((0.07, 0.07, 0.075) if dim else color))
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, int(sel.sum()) * 3)
        gl.glDisable(gl.GL_TEXTURE_2D)
        gl.glDisableClientState(gl.GL_TEXTURE_COORD_ARRAY)
    gl.glEndList()
    return handle


# ---------------------------------------------------------------- labels (SFP)
def _label_box(tex):
    """bounding box of the yellow paper label in SFP_module_connector_2.jpg (RGB)"""
    hsv = cv2.cvtColor(tex, cv2.COLOR_RGB2HSV)
    m = ((hsv[:, :, 2] > 150) & (hsv[:, :, 1] > 40)).astype(np.uint8)
    m[:, int(tex.shape[1] * 0.72):] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[i, :4]
    return x, y, w, h


def label_variants(tex, rng, n=8):
    """RGB textures: index 0 the original, the rest white labels with random dark text, a QR-like block and CE"""
    x, y, w, h = _label_box(tex)
    out = [tex.copy()]
    for _ in range(n - 1):
        t = tex.copy()
        paper = int(rng.uniform(205, 250))
        t[y:y + h, x:x + w] = (paper + rng.integers(-6, 6, 3)).clip(0, 255)
        ink = tuple(int(v) for v in rng.integers(10, 70, 3))
        for _line in range(rng.integers(3, 8)):
            ty = int(y + rng.uniform(0.1, 0.95) * h)
            tx = int(x + rng.uniform(0.03, 0.4) * w)
            txt = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ0123456789-/ "), rng.integers(6, 18)))
            cv2.putText(t, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.6, 1.6), ink, int(rng.integers(1, 4)))
        cv2.putText(t, "CE", (int(x + rng.uniform(0.4, 0.75) * w), int(y + rng.uniform(0.35, 0.6) * h)),
                    cv2.FONT_HERSHEY_DUPLEX, rng.uniform(2.0, 3.5), ink, int(rng.integers(3, 7)))
        if rng.random() < 0.6:
            q = int(min(h, w) * rng.uniform(0.25, 0.4))
            qx, qy = int(x + w * rng.uniform(0.55, 0.85) - q / 2), int(y + h * rng.uniform(0.15, 0.45))
            block = (rng.random((8, 8)) < 0.5).astype(np.uint8) * 255
            t[qy:qy + q, qx:qx + q] = cv2.resize(255 - block, (q, q), interpolation=cv2.INTER_NEAREST)[:, :, None]
        out.append(t)
    return out


# ---------------------------------------------------------------- tape and cable geometry
def tape_texture():
    """RGBA strip texture: faint milky film with denser white fibres along the strip"""
    rng = np.random.default_rng(3)
    t = np.zeros((64, 256, 4), np.uint8)
    t[:, :, :3] = 235
    t[:, :, 3] = 50
    for r in range(64):
        if rng.random() < 0.22:
            t[r, :, 3] = int(rng.uniform(110, 200))
    t[:, :, 3] = cv2.GaussianBlur(t[:, :, 3], (3, 1), 0)
    return t


def tube(points, radius, sides=10):
    """triangle strips (list of (vertices, normals)) of a tube along a polyline"""
    p = np.asarray(points)
    tang = np.gradient(p, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    ref = np.array([0, 0, 1.0]) if abs(tang[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    nrm = np.cross(tang[0], ref)
    nrm /= np.linalg.norm(nrm)
    frames = []
    for t in tang:   # parallel transport
        nrm = nrm - t * (nrm @ t)
        nrm /= max(np.linalg.norm(nrm), 1e-12)
        frames.append((nrm.copy(), np.cross(t, nrm)))
    a = np.linspace(0, 2 * np.pi, sides + 1)
    rings = [[(c + radius * (math.cos(x) * n + math.sin(x) * b), math.cos(x) * n + math.sin(x) * b) for x in a]
             for c, (n, b) in zip(p, frames)]
    return rings


def bezier(p0, p1, p2, p3, n=48):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


# ---------------------------------------------------------------- the scene
class FusionScene:
    def __init__(self, seed=0, cam1_calibration=None, board_centre=(0.0, 0.0, 0.0)):
        self.board_centre = tuple(float(v) for v in board_centre)   # mm, mm, deg: measured board pose vs the model
        if not getattr(sim_camera.Camera.compile, "fusion", False):   # before Samples builds the Camera
            self.cage_mask = patch_renderer()
            sim_camera.Camera.compile.fusion = True
        self.s = Samples()
        s = self.s
        self.m = s.motion
        self.cam = self.m.cam
        st = self.m.stage
        station = st.GetPrimAtPath("/World/Station")
        xf = UsdGeom.Xformable(station)
        self.station_scale = np.array(xf.GetLocalTransformation()).T
        self.station_op = xf.MakeMatrixXform()
        self.board = np.eye(4)
        self.station_op.Set(Gf.Matrix4d(self.station_scale.T.tolist()))   # modelled board pose until randomize()
        self.mast_world0 = frame(st.GetPrimAtPath("/World/Cell/CameraPost/Camera/RGB")) @ np.diag([1, -1, -1, 1])
        self.mast_K = self._mast_K(np.linalg.inv(self.mast_world0)[:3])   # m.mast = K @ inv(mast_world0)[:3]
        if cam1_calibration:   # a new cam1 pose and lens: calibration JSON in the format of overhead_camera_calibration.json
            import json
            cal = json.loads(open(cam1_calibration).read())
            # robot base in the scene = the arm's parent prim (motion.npz arm poses are relative to it)
            base = frame(st.GetPrimAtPath("/World/Cell/UF850/Arm"))
            self.mast_world0 = base @ np.array(cal["base_from_camera"]["matrix"])   # OpenCV camera axes
            K = np.array(cal["intrinsics"]["K"], float)
            w, h = cal["intrinsics"]["width"], cal["intrinsics"]["height"]
            if (w, h) != tuple(fp.REF["cam1"]):
                K[:2] *= fp.REF["cam1"][0] / w   # same aspect ratio is checked when the robot crops
            self.mast_K = K
            print(f"cam1 from {cam1_calibration}: position {self.mast_world0[:3, 3].round(3)} m", flush=True)
            # the modelled camera post stood where the moved camera now looks; the real post is out of view
            self.cam.objects[:] = [o for o in self.cam.objects if "/World/Cell/CameraPost" not in str(o[0].GetPath())]
        self.names = list(self.m.bodies)   # same order as m.ops and m.frames
        self.arm = arm_ik.Arm(st)
        self.board_prim = st.GetPrimAtPath(BOARD)
        self.world_prim = st.GetPrimAtPath("/World")
        self._tex_key = next((k for k in self.cam.textures if str(k).endswith("SFP_module_connector_2.jpg")), None)
        rng = np.random.default_rng(seed)
        if self._tex_key is not None:
            data = cv2.cvtColor(cv2.imread(str(self._tex_key)), cv2.COLOR_BGR2RGB)
            self.labels = label_variants(data, rng)
        self.cam.activate()
        self.tape_tex = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tape_tex)
        t = tape_texture()
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, t.shape[1], t.shape[0], 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, t)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        self.extra = {}   # name -> (prim, display list) appended to the camera's objects
        bb = UsdGeom.BBoxCache(0, ["default"]).ComputeUntransformedBound(self.board_prim).ComputeAlignedRange()
        self.board_lo, self.board_hi = np.array(bb.GetMin()), np.array(bb.GetMax())
        self.plug = None

    def _mast_K(self, Rt):
        A = self.m.mast[:, :3] @ np.linalg.inv(Rt[:, :3])
        return A / A[2, 2]

    # ---- per plug
    def prepare(self, plug):
        s = self.s
        s.prepare(plug)
        self.plug = plug
        s.rim = self.socket_frame()
        self.base_rim = s.rim.copy()
        self.ref_index = next(i for i, e in self.m.events.items() if e == plug + " / Ground truth insertion")
        lo, hi = HOLDER_WINDOW[plug][0], INSERT_WINDOW[plug][1]   # holder approach .. port insertion: IK seeds near both
        self.window = list(range(lo, hi))
        self.frames_np = {k: self.m.frames[k].transpose(0, 2, 1) for k in self.window}
        wsg = self.names.index("WSG50")
        self.window_hand = np.array([self.frames_np[k][wsg] for k in self.window])
        self.i_world = self.names.index("world")
        idx = [self.names.index(n) for n in arm_ik.LINKS]
        self.window_q = [self.arm.angles(self.frames_np[k][self.i_world], [self.frames_np[k][i] for i in idx])
                         for k in self.window]
        ref = s.reference
        # the arm links are stored relative to the arm mount prim, the gripper in world: bring link6 to world first
        self.arm_mount = frame(self.m.bodies["link6"].GetPrim().GetParent())
        # rigid flange-housing mount from the cell CAD (cable_cell.usda static pose): housing 96.5 mm below the flange on its
        # axis, axes diag(1, -1, -1). Not from the recording: the cell moved the arm base after it was recorded.
        flange_housing = np.diag([1.0, -1.0, -1.0, 1.0])
        flange_housing[2, 3] = 0.0965
        self.hand_to_link6 = np.linalg.inv(flange_housing)
        # jaw closing axis in tool (TCP) axes, from the reference grasp
        ref = s.reference
        tool = ref["WSG50"] @ s.housing_tool
        d = ref["LeftJaw"][:3, 3] - ref["RightJaw"][:3, 3]
        self.closing = tool[:3, :3].T @ (d / np.linalg.norm(d))
        # plug mesh points in the plug body frame (for the cable start and visibility)
        body = frame(self.m.stage.GetPrimAtPath("/World/Station/Baseplate/" + s.plug))
        pts = []
        for p in Usd.PrimRange(self.m.stage.GetPrimAtPath("/World/Station/Baseplate/" + s.plug)):
            if p.GetTypeName() == "Mesh":
                v, _ = triangles(p)
                w = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
                pts.append((np.linalg.inv(body) @ w @ np.c_[v, np.ones(len(v))].T).T[:, :3])
        pts = np.concatenate(pts)
        self.plug_pts_body, self.plug_body0 = pts, body
        # the held plug rolled about its own long axis (through the bbox centre) at the port target: on the cell the SFP
        # enters Port A with its label facing the wrist camera, while the hand/camera keep the turned approach
        lo, hi = pts.min(0), pts.max(0)
        ax = np.eye(3)[int(np.argmax(hi - lo))]
        self.port_roll = np.eye(4)
        self.port_roll[:3, :3] = Rot.from_rotvec(ax * math.radians(PORT_ROLL_DEG.get(s.plug, 0.0))).as_matrix()
        cen = (lo + hi) / 2
        self.port_roll[:3, 3] = cen - self.port_roll[:3, :3] @ cen
        # finger pads (installed tips) in their jaw body frames, for clamping the jaws onto the plug
        self.pads = {}
        for jaw in ("LeftJaw", "RightJaw"):
            jb = frame(self.m.bodies[jaw].GetPrim())
            pp = []
            for q in Usd.PrimRange(self.m.stage.GetPrimAtPath(f"/World/Cell/UF850/{jaw}/Geometry")):
                if q.GetTypeName() == "Mesh" and q.GetName() == "InstalledTip":
                    v, _ = triangles(q)
                    w = np.array(UsdGeom.Xformable(q).ComputeLocalToWorldTransform(0)).T
                    pp.append((np.linalg.inv(jb) @ w @ np.c_[v, np.ones(len(v))].T).T[:, :3])
            self.pads[jaw] = np.concatenate(pp) if pp else None
        tip_body = np.linalg.inv(body) @ frame(s.tip)
        dist = np.linalg.norm(pts - tip_body[:3, 3], axis=1)
        far = pts[dist > dist.max() - 0.003]
        self.rear_body = far.mean(0)
        self.tip_body = tip_body[:3, 3]
        self.other = "ParkedSC" if plug == "SFP" else "ParkedSFP"
        # 180 deg about the other plug's long axis through its centre (body frame), for the SFP seated in Port A
        oprim = self.m.stage.GetPrimAtPath("/World/Station/Baseplate/" + self.other)
        ob = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeUntransformedBound(oprim).ComputeAlignedRange()
        lo, hi = np.array(ob.GetMin()), np.array(ob.GetMax())
        axis = np.eye(3)[int(np.argmax(hi - lo))]
        self.other_flip = np.eye(4)
        self.other_flip[:3, :3] = Rot.from_rotvec(axis * math.radians(FLIP_ABOUT_AXIS_DEG.get("SFP", 0.0))).as_matrix()
        cen = (lo + hi) / 2
        self.other_flip[:3, 3] = cen - self.other_flip[:3, :3] @ cen
        self.other_in_holder = False
        # the start holder as a socket: the plug's recorded rest pose (frame 0, board at the model pose)
        body0 = self.m.frames[0].transpose(0, 2, 1)[self.names.index(s.plug)]
        tip_rest = body0 @ np.linalg.inv(ref[s.plug]) @ np.linalg.inv(s.inv_tip)
        self.holder_rim0 = tip_rest @ np.linalg.inv(s.seated)
        Fo = self.m.frames[OPEN_FRAME[plug]].transpose(0, 2, 1)
        wsg_o = gripper_frames.housing_for_current_grasp(Fo[self.names.index("WSG50")], self.m.jaw_center_x)   # repaired housing
        self.open_jaw = {n: np.linalg.inv(wsg_o) @ Fo[self.names.index(n)] for n in ("LeftJaw", "RightJaw")}
        # the recorded sim grasp: plug tip in the flange frame (mm), for the finger shift
        self.jaw_shift = np.eye(4)
        tip_to_hand = s.rel @ np.linalg.inv(s.rel) @ s.inv_tip @ ref["WSG50"]
        self.sim_tip_flange = np.linalg.inv(tip_to_hand @ self.hand_to_link6)[:3, 3] * 1000
        self.set_task("port", "insert")

    def set_task(self, target, mode):
        """what the next samples show (see TASKS); sets the socket frame for the current board"""
        self.target, self.mode = target, mode
        self.s.rim = self.task_frame()

    def task_frame(self):
        if self.target == "holder":
            return getattr(self, "part_delta", {}).get(("holder", self.plug), np.eye(4)) @ self.board @ self.holder_rim0
        return self.socket_frame()   # the port prims carry their own part offset

    def _jitter_parts(self, rng):
        """run B: move each part (NIC holder with Port A, SC port, both start holders) on its own, about its centre.
        The offset is the outermost local op of the part prim, so everything on the part (cages, mouth frames) follows."""
        mm, yaw, tilt = PART_JITTER
        if not hasattr(self, "part_ops"):
            self.part_ops, self.part_delta = {}, {}
            if not any(PART_JITTER):
                return {}
            for key, name in PARTS.items():
                prim = self.m.stage.GetPrimAtPath("/World/Station/Baseplate/" + name)
                xf = UsdGeom.Xformable(prim)
                op = xf.AddTransformOp(opSuffix="partJitter")
                xf.SetXformOpOrder([op] + [o for o in xf.GetOrderedXformOps() if o.GetOpName() != op.GetOpName()])
                self.part_ops[key] = (prim, op)
        if not self.part_ops:
            return {}
        cache = UsdGeom.BBoxCache(0, ["default", "render"])
        out = {}
        for key, (prim, op) in self.part_ops.items():
            op.Set(Gf.Matrix4d(np.eye(4).tolist()))
            parent = frame(prim.GetParent())
            b = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            c = np.array((b.GetMin() + b.GetMax()) / 2)
            self._part_centre0 = getattr(self, "_part_centre0", {})
            self._part_centre0[key] = c
            v = rng.uniform(-1, 1, 5) * [mm, mm, tilt, tilt, yaw]
            R = pose([0, 0, 0], [v[2], v[3], v[4]])
            Dw = pose([v[0], v[1], 0]) @ pose(c * 1000) @ R @ pose(-c * 1000)   # world: turn about the centre, then shift
            op.Set(Gf.Matrix4d((np.linalg.inv(parent) @ Dw @ parent).T.tolist()))
            self.part_delta[key] = Dw
            out[PARTS[key]] = np.round(v, 3).tolist()
            cache.Clear()
        return out

    # ---- per group: board, cameras, grasp, label, tape
    def randomize(self, rng):
        s = self.s
        cx, cy, cyaw = self.board_centre
        yaw, bx, by = (c + rng.uniform(*BOARD_RANGE[k]) for c, k in ((cyaw, "yaw"), (cx, "x"), (cy, "y")))
        self.board = pose([bx, by, 0], [0, 0, yaw])
        self.station_op.Set(Gf.Matrix4d((self.board @ self.station_scale).T.tolist()))
        parts = self._jitter_parts(rng)
        self.other_in_holder = bool(rng.random() < 0.5)
        keys = list(TASKS)
        self.set_task(*keys[rng.choice(len(keys), p=np.array([TASKS[k] for k in keys]))])
        j = rng.uniform(-1, 1, 6)
        self.cam1_world = self.mast_world0 @ pose(j[:3] * CAM1_JITTER[0] * 1000, j[3:] * CAM1_JITTER[1])
        mt = rng.uniform(-1, 1, 6)
        self.cam2_delta = pose(mt[:3] * CAM2_MOUNT[0], mt[3:] * CAM2_MOUNT[1])
        k = s.lens_k.copy()
        k[0, 0], k[1, 1] = k.diagonal()[:2] * (1 + rng.uniform(-0.012, 0.012, 2))
        k[:2, 2] += rng.uniform(-3, 3, 2)
        self.cam2_k, self.cam2_d = k, s.lens_d + rng.uniform(-1, 1, 4) * [.004, .003, .001, .001]
        # grasp: pivot about the closing axis, small other rotations and shifts (tool axes)
        a = rng.uniform(-1, 1, 3) * GRIP_OTHER_DEG
        pivot = GRIP_PIVOT_CENTRE_DEG.get(self.plug, 0.0) + rng.uniform(-GRIP_PIVOT_DEG, GRIP_PIVOT_DEG)
        rv = self.pivot_axis() * math.radians(pivot) + np.radians(a) * (1 - np.abs(self.closing))
        other_axes = np.eye(3)[np.argsort(-np.abs(self.closing))]
        if self.plug in GRIP_TIP_MM:
            centre = self.pivoted_tip(rv)
            shift = centre + self.grasp_axes(centre) @ (rng.uniform(-1, 1, 3) * GRIP_TIP_RANGE_MM[self.plug])
            self.slip = self.grasp_slip(rv, shift)
        else:
            shift = sum(c * rng.uniform(-1, 1) * mm for c, mm in zip(other_axes, GRIP_MM))
            self.slip = np.eye(4)
            self.slip[:3, :3] = Rot.from_rotvec(rv).as_matrix()
            self.slip[:3, 3] = np.asarray(shift) / 1000
        if self.mode == "pick":
            # an open, empty gripper cannot show a random grasp offset: label picks against the CAD grasp only, so the
            # network learns where the open jaws must be for them to close at the nominal grasp (run A: picks 2.5 mm p95)
            self.slip = self.nominal_slip()
        if self.plug == "SFP" and self._tex_key is not None:
            i = 0 if rng.random() < 0.15 else int(rng.integers(1, len(self.labels)))
            self.cam.activate()
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.cam.textures[self._tex_key])
            t = self.labels[i][::-1].copy()
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, t.shape[1], t.shape[0], gl.GL_RGB, gl.GL_UNSIGNED_BYTE, t)
        self._set_extra("tape", self.board_prim, self._tape_list(rng) if rng.random() < 0.85 else None)
        fingers = self._finger_colours(rng)
        return dict(fingers=fingers, board_mm_deg=[bx, by, yaw], parts=parts, task=[self.target, self.mode], cam1_jitter=(j * [*[CAM1_JITTER[0] * 1000] * 3, *[CAM1_JITTER[1]] * 3]).round(3).tolist(),
                    cam2_mount=(mt * [*[CAM2_MOUNT[0]] * 3, *[CAM2_MOUNT[1]] * 3]).round(3).tolist(),
                    grip_rotvec_deg=np.degrees(rv).round(3).tolist(), grip_mm=(np.asarray(shift)).round(3).tolist())

    def _set_extra(self, name, prim, handle):
        objs = self.cam.objects
        if name in self.extra:
            old = self.extra.pop(name)
            objs[:] = [o for o in objs if o is not old]
            gl.glDeleteLists(old[1], 1)
        if handle is not None:
            item = (prim, handle)
            objs.append(item)
            self.extra[name] = item

    def _tape_list(self, rng):
        lo, hi = self.board_lo, self.board_hi
        size = hi - lo
        top = hi[2] + 0.004 * size[2]
        self.cam.activate()
        h = gl.glGenLists(1)
        gl.glNewList(h, gl.GL_COMPILE)
        gl.glPushAttrib(gl.GL_ENABLE_BIT | gl.GL_DEPTH_BUFFER_BIT | gl.GL_COLOR_BUFFER_BIT)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(gl.GL_FALSE)
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tape_tex)
        gl.glColor4f(1, 1, 1, 1)
        gl.glNormal3f(0, 0, 1)
        for _ in range(int(rng.integers(3, 9))):
            along_x = rng.random() < 0.5
            ang = math.radians(rng.normal(0, 4))
            width = rng.uniform(0.08, 0.13) * size[1]   # about 20-30 mm on the 250 mm board
            c = lo[:2] + rng.uniform(0.05, 0.95, 2) * size[:2]
            u = np.array([math.cos(ang), math.sin(ang)]) if along_x else np.array([-math.sin(ang), math.cos(ang)])
            n = np.array([-u[1], u[0]])
            L = size[0] if along_x else size[1]
            a, b = c - u * L * 0.6, c + u * L * 0.6
            a = np.clip(a, lo[:2], hi[:2])
            b = np.clip(b, lo[:2], hi[:2])
            reps = max(1.0, np.linalg.norm(b - a) / (width * 4))
            gl.glBegin(gl.GL_QUADS)
            for (p, tu, tv) in ((a - n * width / 2, 0, 0), (b - n * width / 2, reps, 0),
                                (b + n * width / 2, reps, 1), (a + n * width / 2, 0, 1)):
                gl.glTexCoord2f(tu, tv)
                gl.glVertex3f(float(p[0]), float(p[1]), float(top))
            gl.glEnd()
        gl.glPopAttrib()
        gl.glEndList()
        return h

    def _cable_list(self, rng, body_world):
        rear = (body_world @ np.r_[self.rear_body, 1])[:3]
        tip = (body_world @ np.r_[self.tip_body, 1])[:3]
        d = rear - tip
        d /= np.linalg.norm(d)
        p1 = rear + d * rng.uniform(0.03, 0.07)
        side = rng.normal(0, 1, 3)
        side -= d * (side @ d)
        side /= np.linalg.norm(side)
        p2 = p1 + d * rng.uniform(0.03, 0.12) + side * rng.uniform(0.03, 0.12) + [0, 0, rng.uniform(-0.08, 0.03)]
        p3 = p2 + rng.normal(0, 1, 3) * [0.12, 0.12, 0.05] + [0, 0, -0.05]
        pts = bezier(rear, p1, p2, p3)
        color = np.clip(np.array([0.95, 0.45, 0.12]) * rng.uniform(0.75, 1.1) + rng.normal(0, 0.03, 3), 0, 1)
        offsets = [np.zeros(3)] if rng.random() < 0.5 else [side * 0.0016, -side * 0.0016]
        self.cam.activate()
        h = gl.glGenLists(1)
        gl.glNewList(h, gl.GL_COMPILE)
        gl.glColor3f(*color)
        for off in offsets:
            rings = tube(pts + off, 0.0015 if len(offsets) == 1 else 0.0011)
            for r0, r1 in zip(rings, rings[1:]):
                gl.glBegin(gl.GL_TRIANGLE_STRIP)
                for (v0, n0), (v1, n1) in zip(r0, r1):
                    gl.glNormal3f(*n0)
                    gl.glVertex3f(*v0)
                    gl.glNormal3f(*n1)
                    gl.glVertex3f(*v1)
                gl.glEnd()
        gl.glEndList()
        return h

    def _clamp(self, hand, jaw_pose):
        """close each jaw along the closing axis until its pad touches the plug where they overlap (parallel gripper)"""
        T = hand @ self.s.housing_tool
        iT = np.linalg.inv(T)
        c = self.closing
        body = frame(self.m.stage.GetPrimAtPath("/World/Station/Baseplate/" + self.s.plug))
        Q = (iT @ body @ np.c_[self.plug_pts_body, np.ones(len(self.plug_pts_body))].T).T[:, :3]
        ax = [a for a in np.eye(3) if abs(a @ c) < 0.5]
        self.clamp_gap_mm = {}
        for jaw, M in jaw_pose.items():
            P = (iT @ M @ np.c_[self.pads[jaw], np.ones(len(self.pads[jaw]))].T).T[:, :3]
            inside = np.all([(Q @ a >= (P @ a).min()) & (Q @ a <= (P @ a).max()) for a in ax], axis=0)
            if not inside.any():
                M2 = M
            else:
                side = np.sign((P @ c).mean())
                face = (P @ c).min() if side > 0 else (P @ c).max()         # the pad's inner face
                plug = (Q[inside] @ c).max() if side > 0 else (Q[inside] @ c).min()
                d = plug - face
                M2 = T @ pose(c * d * 1000) @ iT @ M
                self.clamp_gap_mm[jaw] = round(-d * side * 1000, 3)   # how far the jaw moved in (+) or out (-)
            self.m.ops[self.names.index(jaw)].Set(Gf.Matrix4d(M2.T.tolist()))

    def _finger_colours(self, rng):
        """recolour the finger bodies and tips (display lists are compiled with their colour)"""
        if not hasattr(self, "_finger_idx"):
            self._finger_idx = {"ForceSensor": [], "InstalledTip": []}
            for i, (p, _) in enumerate(self.cam.objects):
                for k in self._finger_idx:
                    if str(p.GetPath()).endswith("/Geometry/" + k) and "Jaw" in str(p.GetPath()):
                        self._finger_idx[k].append(i)
        cols = [np.array(c) for c, _ in FINGER_COLOURS]
        w = np.array([wt for _, wt in FINGER_COLOURS], float)
        pick = lambda: np.clip(cols[rng.choice(len(cols), p=w / w.sum())] * rng.uniform(0.85, 1.15, 3), 0, 1)
        body = pick()
        tip = body if rng.random() < 0.5 else pick()
        self.cam.activate()
        orig = sim_camera.surface
        try:
            for k, colour in (("ForceSensor", body), ("InstalledTip", tip)):
                sim_camera.surface = lambda prim, c=colour: (tuple(float(v) for v in c), None)
                for i in self._finger_idx[k]:
                    p, h = self.cam.objects[i]
                    gl.glDeleteLists(h, 1)
                    self.cam.objects[i] = (p, self.cam.compile(p))
        finally:
            sim_camera.surface = orig
        return dict(body=body.round(3).tolist(), tip=tip.round(3).tolist())

    # ---- per image
    def pivot_axis(self):
        """the jaw closing axis in tool axes, signed so that it points along +tool x (the sign of the measured pivot)"""
        return self.closing * (1.0 if self.closing[0] >= 0 else -1.0)

    def nominal_slip(self):
        """the grasp at the centre of the range (the measured real grasp)"""
        rv = self.pivot_axis() * math.radians(GRIP_PIVOT_CENTRE_DEG.get(self.plug, 0.0))
        if self.plug in GRIP_TIP_MM:
            return self.grasp_slip(rv, self.pivoted_tip(rv))
        S = np.eye(4)
        S[:3, :3] = Rot.from_rotvec(rv).as_matrix()
        return S

    def pivoted_tip(self, rv):
        """the nominal plug tip (flange frame, mm) after turning the grasp by rotvec rv (tool axes) about the grasp point
        between the fingertips (the repaired grasp TCP): the gripped part of the plug stays between the jaws"""
        tip0 = np.asarray(GRIP_TIP_MM[self.plug] if GRIP_TIP_MM[self.plug] is not None else self.sim_tip_flange, float)
        G = (np.linalg.inv(self.hand_to_link6) @ self.s.housing_tool)[:3, 3] * 1000
        # plug orientation in the flange frame with and without the turn (as grasp_slip applies it)
        def plug_in_flange(r):
            s = self.s
            R = np.eye(4)
            R[:3, :3] = Rot.from_rotvec(r).as_matrix()
            return np.linalg.inv(s.rel @ R @ np.linalg.inv(s.rel) @ s.inv_tip @ s.reference["WSG50"] @ self.hand_to_link6)[:3, :3]
        Rf = plug_in_flange(rv) @ plug_in_flange(np.zeros(3)).T
        return G + Rf @ (tip0 - G)

    def grasp_axes(self, tip_flange_mm):
        """columns (flange frame): the jaw closing axis, across the finger, along the plug (grasp point -> tip)"""
        flange_tool = np.linalg.inv(self.hand_to_link6) @ self.s.housing_tool
        G = flange_tool[:3, 3] * 1000
        c = flange_tool[:3, :3] @ self.pivot_axis()
        u = np.asarray(tip_flange_mm) - G
        u = u - (u @ c) * c
        u /= np.linalg.norm(u)
        return np.column_stack((c, np.cross(u, c), u))

    def grasp_slip(self, rv, tip_flange_mm):
        """slip for a grasp turned by rotvec rv (tool axes, about the recorded grasp) with the plug tip at tip_flange_mm in
        the flange frame. Also sets the finger shift: the fingers move with the plug along flange x (the off-centre contact)."""
        s = self.s
        R = np.eye(4)
        R[:3, :3] = Rot.from_rotvec(rv).as_matrix()
        tip_to_hand = s.rel @ R @ np.linalg.inv(s.rel) @ s.inv_tip @ s.reference["WSG50"]
        flange_tip = np.linalg.inv(tip_to_hand @ self.hand_to_link6)
        flange_tip[:3, 3] = np.asarray(tip_flange_mm) / 1000
        tip_to_hand = np.linalg.inv(flange_tip) @ np.linalg.inv(self.hand_to_link6)
        self.jaw_shift = pose([tip_flange_mm[0] - self.sim_tip_flange[0], 0, 0])   # flange axes
        return np.linalg.inv(s.rel) @ tip_to_hand @ np.linalg.inv(s.reference["WSG50"]) @ np.linalg.inv(s.inv_tip) @ s.rel

    def _ik(self, base, target6, j):
        """IK with restarts: the nearest recorded frame's joints, the last solution, the other wrist configurations
        (J4 +-180, J5 negated, J6 +-180) and J6 +-180; the first exact one (or the best) is kept"""
        lo, hi = self.arm.limits[:, 0], self.arm.limits[:, 1]
        seeds = [np.array(self.window_q[j], float)]
        if getattr(self, "last_q", None) is not None:
            seeds.insert(0, self.last_q.copy())
        for q0 in list(seeds):
            for d4, s5, d6 in ((math.pi, -1, math.pi), (-math.pi, -1, -math.pi), (math.pi, -1, -math.pi), (-math.pi, -1, math.pi),
                               (0, 1, math.pi), (0, 1, -math.pi)):
                q = q0.copy()
                q[3] += d4
                q[4] *= s5
                q[5] += d6
                if np.all(q >= lo) and np.all(q <= hi):
                    seeds.append(q)
        for k in (0, len(self.window_q) // 2, len(self.window_q) - 1):
            seeds.append(np.array(self.window_q[k], float))
        best = None
        for q0 in seeds:
            r = self.arm.ik(base, target6, q0)
            if best is None or r[1] + 0.1 * r[2] < best[1] + 0.1 * best[2]:
                best = r
            if best[1] < 2e-5 and best[2] < 1e-4:
                break
        if best[1] < 5e-5:
            self.last_q = best[0].copy()
        return best

    def socket_frame(self):
        """the socket frame the plug is aligned to: the CAD mouth, turned about its axis by FLIP_ABOUT_AXIS_DEG"""
        return frame(self.s.mouth) @ pose([0, 0, 0], [0, 0, FLIP_ABOUT_AXIS_DEG.get(self.plug, 0.0)])

    def place(self, xyz_mm, rot_deg, rng=None, cable=True):
        """put the plug tip at socket-frame offset xyz (mm) and rotation (deg, xyz Euler), the hand follows with the
        group's grasp; the arm follows from the nearest recorded frame. Returns the label dict."""
        s = self.s
        target = s.rim @ pose(xyz_mm, rot_deg) @ s.seated      # the plug tip (held), or where it would be if grasped now
        pick = getattr(self, "mode", "insert") == "pick"
        shift = (s.rim @ s.seated if pick else target) @ s.inv_tip   # pick: the plug stays seated in the target
        hand = target @ s.rel @ self.slip @ np.linalg.inv(s.rel) @ s.inv_tip @ s.reference["WSG50"]
        # whole arm by inverse kinematics from the nearest recorded insertion frame: no gap between links
        dp = np.linalg.norm(self.window_hand[:, :3, 3] - hand[:3, 3], axis=1)
        dr = np.array([np.linalg.norm(Rot.from_matrix(h[:3, :3].T @ hand[:3, :3]).as_rotvec()) for h in self.window_hand])
        j = int(np.argmin(dp + 0.05 * dr))
        k = self.window[j]
        F = self.frames_np[k]
        ref = s.reference
        q, pos_err, ang_err = self._ik(F[self.i_world], np.linalg.inv(self.arm_mount) @ hand @ self.hand_to_link6, j)
        links = self.arm.fk(F[self.i_world], q)
        for name, L in zip(arm_ik.LINKS, links):
            self.m.ops[self.names.index(name)].Set(Gf.Matrix4d(L.T.tolist()))
        hand_ik = self.arm_mount @ links[-1] @ np.linalg.inv(self.hand_to_link6)
        jaw_pose = {}
        for name in ("WSG50", "LeftJaw", "RightJaw"):
            if pick and name != "WSG50":   # open fingers
                M_j = hand_ik @ self.open_jaw[name]
            else:
                M_j = hand_ik @ np.linalg.inv(ref["WSG50"]) @ ref[name]
            if name != "WSG50" and pick:   # open fingers centred on where the plug will be clamped (flange axes)
                M_j = hand_ik @ self.hand_to_link6 @ self.jaw_shift @ np.linalg.inv(self.hand_to_link6) @ np.linalg.inv(hand_ik) @ M_j
            elif name != "WSG50":          # closed: the pad touches the plug (set below, once the plug is placed)
                jaw_pose[name] = M_j
            self.m.ops[self.names.index(name)].Set(Gf.Matrix4d(M_j.T.tolist()))
        roll = self.port_roll if self.target == "port" else np.eye(4)
        s.ops[s.plug].Set(Gf.Matrix4d((shift @ s.reference[s.plug] @ roll).T.tolist()))
        if not pick and self.pads.get("LeftJaw") is not None:
            self._clamp(hand_ik, jaw_pose)
        other = self.board @ s.reference[self.other]
        if getattr(self, "other_in_holder", False):   # the other plug still in its start holder (recorded frame 0)
            other = self.board @ self.m.frames[0].transpose(0, 2, 1)[self.names.index(self.other)]
        elif self.other == "ParkedSFP" and FLIP_ABOUT_AXIS_DEG.get("SFP"):   # seated SFP: turned like the real one
            other = other @ self.other_flip
        if getattr(self, "part_delta", None):   # the other plug sits in its holder or its port: it moves with that part
            here = [k for k in self.part_delta if k[1] == ("SC" if self.plug == "SFP" else "SFP")]
            if here:
                cent = {k: self.part_delta[k] for k in here}
                # nearest part by the plug position before the offsets (holder vs port of the other plug)
                near = min(cent, key=lambda q: np.linalg.norm(self._part_centre0.get(q, other[:3, 3]) - other[:3, 3]))
                other = self.part_delta[near] @ other
        s.ops[self.other].Set(Gf.Matrix4d(other.T.tolist()))
        if cable and rng is not None and rng.random() < 0.85:
            self._set_extra("cable", self.world_prim, self._cable_list(rng, shift @ s.reference[s.plug]))
        else:
            self._set_extra("cable", self.world_prim, None)
        M = np.linalg.inv(s.rim) @ (target if pick else frame(s.tip)) @ np.linalg.inv(s.seated)
        nominal_tip = hand @ np.linalg.inv(s.reference["WSG50"]) @ np.linalg.inv(s.inv_tip)
        return dict(d_mm=(-M[:2, 3] * 1000).tolist(), phi_deg=(-np.degrees(Rot.from_matrix(M[:3, :3]).as_rotvec())).tolist(),
                    height_mm=float(M[2, 3] * 1000), frame=int(k), ik_err_mm=pos_err * 1000, ik_err_deg=math.degrees(ang_err),
                    q_deg=np.degrees(q).round(3).tolist(), hand=hand_ik, hand_wanted=hand,
                    nominal_tip=nominal_tip[:3, 3])

    # ---- lighting
    def light(self, rng):
        self.cam.activate()
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        amb = rng.uniform(0.15, 0.6)
        gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT, [amb] * 3 + [1])
        d0 = rng.uniform(0.25, 0.9)
        warm = rng.uniform(0.9, 1.1, 3)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, list(d0 * warm) + [1])
        spec = rng.uniform(0, 0.7)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_SPECULAR, [spec] * 3 + [1])
        self.cam.light_direction = [*rng.uniform(-1, 1, 2), rng.uniform(0.3, 1.5), 0.0]
        if rng.random() < 0.6:
            gl.glEnable(gl.GL_LIGHT1)
            gl.glLightfv(gl.GL_LIGHT1, gl.GL_POSITION, [*rng.uniform(-1, 1, 2), rng.uniform(0.2, 1.2), 0.0])
            d1 = rng.uniform(0.05, 0.45)
            gl.glLightfv(gl.GL_LIGHT1, gl.GL_DIFFUSE, [d1] * 3 + [1])
            gl.glLightfv(gl.GL_LIGHT1, gl.GL_SPECULAR, [d1 * spec] * 3 + [1])
        else:
            gl.glDisable(gl.GL_LIGHT1)
        gl.glMaterialfv(gl.GL_FRONT_AND_BACK, gl.GL_SPECULAR, [rng.uniform(0.0, 0.8)] * 3 + [1])
        gl.glMaterialf(gl.GL_FRONT_AND_BACK, gl.GL_SHININESS, float(rng.uniform(8, 80)))

    # ---- cameras
    def _depth(self, w, h, near, far):
        raw = gl.glReadPixels(0, 0, w, h, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, outputType=bytes)
        z = np.frombuffer(raw, np.float32).reshape(h, w)[::-1]
        return near / (1 - z * (1 - near / far))

    def cam1_crop(self, centre, box, with_vis=True):
        """pinhole render of the square region (reference pixels) of the jittered cam1 -> (rgb box x box, visible fraction)"""
        K = self.mast_K.copy()
        K[0, 2] -= centre[0] - box / 2
        K[1, 2] -= centre[1] - box / 2
        P = K @ np.linalg.inv(self.cam1_world)[:3]
        return self._render(P, (box, box), CAM1_CLIP, with_vis)

    def cam2_world(self):
        c = frame(self.s.camera) @ self.s.flip
        return c @ self.cam2_delta

    def cam2_crop(self, box, centre=fp.CAM2_CENTRE, with_vis=True):
        """fisheye region (reference pixels of 1024x768) of the wrist camera: pinhole render over the region's rays, remapped"""
        x0, y0 = centre[0] - box / 2, centre[1] - box / 2
        pix = np.mgrid[0:box, 0:box][::-1].transpose(1, 2, 0).astype(float) + [x0, y0]
        rays = cv2.fisheye.undistortPoints(pix.reshape(-1, 1, 2), self.cam2_k, self.cam2_d).reshape(box, box, 2)
        span = rays.max((0, 1)) - rays.min((0, 1))
        f = min(500.0 * box / 256, 0.95 * min(MAST_SIZE[0] / span[0], MAST_SIZE[1] / span[1]) - 8)
        uv = rays * f
        origin = np.floor(uv.min((0, 1))) - 2
        mp = (uv - origin).astype(np.float32)
        size = tuple(int(v) for v in np.ceil(mp.max((0, 1)) + 3))
        if size[0] > MAST_SIZE[0] or size[1] > MAST_SIZE[1]:
            raise ValueError(f"cam2 region needs a {size} render, larger than the buffer")
        K = np.array([[f, 0, -origin[0]], [0, f, -origin[1]], [0, 0, 1]])
        P = K @ np.linalg.inv(self.cam2_world())[:3]
        rgb, vis = self._render(P, size, self.m.wrist.clipping_range, with_vis, remap=mp)
        return rgb, vis

    def _render(self, P, size, clip, with_vis, remap=None):
        cam = self.cam
        rgb = cam.render(P, size, clipping_range=clip)
        vis = None
        if with_vis:
            w, h = size
            full = self._depth(w, h, *clip)
            cam.render(P, size, include=self.s.plug, clipping_range=clip)
            only = self._depth(w, h, *clip)
            if remap is not None:
                full = cv2.remap(full, remap, None, cv2.INTER_NEAREST)
                only = cv2.remap(only, remap, None, cv2.INTER_NEAREST)
            sil = only < clip[1] * 0.9
            seen = sil & (np.abs(full - only) < 0.0007)
            vis = float(seen.sum()) / max(1, int(sil.sum())) if sil.sum() > 30 else 0.0
        if remap is not None:
            rgb = cv2.remap(rgb, remap, None, cv2.INTER_LINEAR)
        return rgb, vis


    # ---- one training pair
    def sample(self, rng, stage, tries=6):
        """random offset in the stage's range -> (cam1 rgb, cam2 rgb, record); both crops are network inputs (OUT x OUT)
        before prep(). Redraws when the arm is unreachable or hides the plug from the wrist camera."""
        cfg = STAGES[stage]
        for attempt in range(tries):
            xyz, rot = sample_offset(rng, cfg)
            lab = self.place(xyz, rot, rng)
            if lab["ik_err_mm"] > 0.05 or lab["ik_err_deg"] > 0.01:
                continue
            c2, v2 = self.cam2_crop(cfg["cam2_box"], centre=np.add(fp.CAM2_CENTRE, rng.normal(0, 4, 2)))
            if v2 >= MIN_CAM2_VIS:
                break
        else:
            return None
        self.light(rng)
        c2, v2 = self.cam2_crop(cfg["cam2_box"], centre=np.add(fp.CAM2_CENTRE, rng.normal(0, 4, 2)))
        # cam1 crop centred where the robot believes the tip is (TCP pose and taught grasp), plus calibration error
        P = self.mast_K @ np.linalg.inv(self.cam1_world)[:3]
        u = P @ np.r_[lab["nominal_tip"], 1]
        centre = u[:2] / u[2] + 0.5 + rng.normal(0, CAM1_CENTRE_NOISE_PX, 2)
        c1, v1 = self.cam1_crop(centre, cfg["cam1_box"])
        s1, s2 = rng.uniform(*STREAM_SCALE["cam1"]), rng.uniform(*STREAM_SCALE["cam2"])
        img1 = stream(photometric(c1, rng), s1, rng)
        img2 = stream(photometric(c2, rng), s2, rng)
        rec = dict(stage=stage, target=self.target, mode=self.mode, d_mm=lab["d_mm"], phi_deg=lab["phi_deg"], height_mm=lab["height_mm"], vis1=v1, vis2=v2,
                   scale1=s1, scale2=s2, cam1_centre=centre.tolist(), cam1_box=cfg["cam1_box"], cam2_box=cfg["cam2_box"],
                   ik_err_mm=lab["ik_err_mm"], q_deg=lab["q_deg"], tries=attempt + 1)
        return img1, img2, rec


def sample_offset(rng, cfg):
    """mixture: many small errors (precision near zero matters most), some at the full range"""
    mix = ([0.12, 0.4, 1.0], [0.35, 0.3, 0.35])
    xy = rng.uniform(-1, 1, 2) * cfg["xy"] * rng.choice(mix[0], p=mix[1])
    rot = rng.uniform(-1, 1, 3) * np.asarray(cfg["rot"]) * rng.choice(mix[0], p=mix[1])
    return [*xy, rng.uniform(*cfg["height"])], rot


# stream width / reference width: cam1 640..1280 of 1920 (0.33..0.67), cam2 640..1024 of 1024 (0.63..1.0)
STREAM_SCALE = {"cam1": (0.30, 0.70), "cam2": (0.58, 1.00)}


# ---------------------------------------------------------------- image-level effects (applied to the native crop)
def photometric(rgb, rng):
    """exposure with clipping, colour cast (often yellow), gamma, vignetting gradient, soft shadow, blur, noise"""
    x = rgb.astype(np.float32) / 255
    x = x ** 2.2
    x *= rng.uniform(0.6, 2.4)                       # exposure: the cell's frames clip about a third of the pixels
    cast = np.array([rng.uniform(0.95, 1.1), rng.uniform(0.95, 1.1), rng.uniform(0.6, 1.15)])  # RGB; low blue = yellow
    x *= cast
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    g = 1 + rng.uniform(-0.35, 0.35) * (xx - 0.5) + rng.uniform(-0.35, 0.35) * (yy - 0.5)
    x *= g[:, :, None]
    if rng.random() < 0.35:
        a, b = rng.normal(size=2)
        mask = 1 - rng.uniform(0.1, 0.5) * np.clip((a * (xx - .5) + b * (yy - .5)) * 6 + rng.uniform(-1, 1), 0, 1)
        x *= mask[:, :, None]
    x = np.clip(x, 0, 1) ** (1 / 2.2)
    x = x ** rng.uniform(0.8, 1.25)
    out = (x * 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.2))
    noise = rng.normal(0, rng.uniform(1, 6), out.shape[:2])[:, :, None]
    return np.clip(out.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)


def stream(rgb_native, scale, rng, out=fp.OUT):
    """the crop as a live stream delivers it: downscaled to the stream resolution, JPEG, then resized to the input"""
    b = rgb_native.shape[0]
    n = max(16, int(round(b * scale)))
    small = cv2.resize(rgb_native, (n, n), interpolation=cv2.INTER_AREA if n < b else cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 95))])
    small = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
    return cv2.resize(small, (out, out), interpolation=cv2.INTER_AREA if n > out else cv2.INTER_LINEAR)
