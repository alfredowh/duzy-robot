"""Rendering-only board layout perturbations for paired wrist training."""
import cv2
import numpy as np
from pxr import Gf, UsdGeom
from OpenGL import GL as gl
from scipy.spatial.transform import Rotation

# Axis in the board frame, translation limits (mm), yaw limit (degrees).
# These are conservative augmentation settings, not measured mechanical stops.
RAILS = {"PortA_NIC": (1,-7,0,4), "PortB_SC": (1,-30,30,10),
         "SFPPark": (0,-23,23,9), "SCPark": (0,-25,19,6)}


def transform(x,y,yaw,unit=1.):
    m = np.eye(4)
    m[:3,:3] = Rotation.from_euler("z",yaw,degrees=True).as_matrix()
    m[:2,3] = np.array([x,y])*unit
    return m


def layout(rng, nominal=False):
    yaw = rng.uniform(-12,12)
    board = [rng.uniform(-25,25),rng.uniform(-36,-106.25*abs(np.sin(np.deg2rad(yaw)))),yaw]
    if nominal:
        board = [0.,0.,0.]
    fixed = nominal and rng.random()<.5
    offsets = {name:([0.,0.] if fixed else [rng.uniform(lo,hi),rng.uniform(-angle,angle)])
               for name,(_,lo,hi,angle) in RAILS.items()}
    return dict(board_mm_deg=board,rails_mm_deg=offsets)


class Layout:
    def __init__(self, stage):
        self.items = {}
        for name in RAILS:
            xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Station/Baseplate/"+name))
            original = np.array(xf.GetLocalTransformation()).T
            self.items[name] = (xf.MakeMatrixXform(),original)

    def reset(self):
        for op,original in self.items.values():
            op.Set(Gf.Matrix4d(original.T.tolist()))

    def apply(self, sample, spec):
        board = transform(*spec["board_mm_deg"],unit=.001)
        sample.station.Set(Gf.Matrix4d((board @ sample.station_scale).T.tolist()))
        moves = {}
        for name,(op,original) in self.items.items():
            slide,yaw = spec["rails_mm_deg"][name]
            m = transform(0,0,yaw)
            m[:3,3] = original[:3,3] - m[:3,:3] @ original[:3,3]
            m[RAILS[name][0],3] += slide
            op.Set(Gf.Matrix4d((m @ original).T.tolist()))
            # Convert fixture-local millimetres to the board-centred world frame.
            center = transform(-.10625,-.125,0)
            m[:3,3] *= .001
            moves[name] = board @ center @ m @ np.linalg.inv(center)
        sfp = sample.plug=="ParkedSFP"
        other = "ParkedSC" if sfp else "ParkedSFP"
        # The inactive SC is parked. The inactive SFP is already in its port.
        other_pose = moves["SCPark" if sfp else "PortA_NIC"] @ sample.reference[other]
        sample.ops[other].Set(Gf.Matrix4d(other_pose.T.tolist()))
        sample.rim = np.array(UsdGeom.Xformable(sample.mouth).ComputeLocalToWorldTransform(0).RemoveScaleShear()).T
        np.testing.assert_allclose(sample.rim,moves["PortA_NIC" if sfp else "PortB_SC"] @ sample.base_rim,atol=1e-6)


def vary_background(sample, src, projection, rng):
    """Use a second depth pass to protect the plug, active port and robot."""
    camera = sample.motion.cam
    w,h = sample.size
    def depth():
        raw = gl.glReadPixels(0,0,w,h,gl.GL_DEPTH_COMPONENT,gl.GL_FLOAT,outputType=bytes)
        return np.frombuffer(raw,np.float32).reshape(h,w)[::-1]
    scene = depth().copy()
    objects = camera.objects
    active = "/PortA_NIC/" if sample.plug=="ParkedSFP" else "/PortB_SC/"
    keep = (active,"/"+sample.plug+"/","/UF850/")
    try:
        camera.objects = [(p,k) for p,k in objects if any(s in str(p.GetPath()) for s in keep)]
        camera.render(projection,sample.size,clipping_range=sample.motion.wrist.clipping_range)
        background = (depth()>scene+1e-6) | (scene>=1.)
    finally:
        camera.objects = objects
    texture = cv2.resize(rng.uniform(0,255,(6,6,3)).astype(np.uint8),(w,h))
    for _ in range(4):
        pts = rng.integers([0,0],[w,h],size=(2,2))
        cv2.rectangle(texture,tuple(pts[0]),tuple(pts[1]),tuple(map(int,rng.integers(0,256,3))),-1)
    mixed = cv2.addWeighted(src,.25,texture,.75,0)
    return np.where(background[:,:,None],mixed,src)
