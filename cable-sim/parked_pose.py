"""Fit CAD contours to a calibrated RGB image of the parking clamps."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from grasp import grasp_axes, pull_axis


def project(P, points):
    uvz = points @ P[:,:3].T + P[:,3]
    return uvz[..., :2] / uvz[..., 2:]


def transform(T, points):
    return points @ T[:3,:3].T + T[:3,3]


def edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (5,5), .95), 22, 46, L2gradient=True)


@dataclass
class Template:
    holder: np.ndarray
    plug: np.ndarray
    mount: np.ndarray
    grasp: np.ndarray
    pull: np.ndarray
    origin: np.ndarray

    @property
    def height(self):
        return self.origin[2]


@dataclass
class Estimate:
    holder: np.ndarray
    plug: np.ndarray
    pick: np.ndarray
    pull: np.ndarray
    scores: tuple


def cad_templates(P, size):
    """Use a separate, unstepped CAD assembly. Keep only object-local samples."""
    from pxr import Usd, UsdGeom
    from sim_camera import Camera, ROOT

    ref = Usd.Stage.Open(str(ROOT / "cable_station.usdc"))
    from camera_config import disable_cable
    ref.SetEditTarget(ref.GetSessionLayer())
    disable_cable(ref)
    camera = Camera(ref, size)
    base = "/World/Station/Baseplate/"

    def frame(path):
        xf = UsdGeom.Xformable(ref.GetPrimAtPath(path))
        return np.array(xf.ComputeLocalToWorldTransform(0).RemoveScaleShear()).T

    def samples(path, local):
        # Lift the visible contours of the reference CAD into the part frame.
        camera.render(P, include=path)
        depth = camera.depth()
        mask = (depth < 5) & (depth <= scene_depth + .00003)
        y,x = np.where(mask & boundary)
        points = np.c_[x,y,np.ones_like(x)] * depth[y,x,None]
        world = (points - P[:,3]) @ np.linalg.inv(P[:,:3]).T
        return transform(np.linalg.inv(local), world)

    reference = camera.render(P)
    scene_depth = camera.depth()
    boundary = edges(reference) > 0
    templates = {}
    for label in ("SFP", "SC"):
        holder = base + label + "Park"
        body = base + "Parked" + label
        model = body + "/Geometry" + ("/SC_plug_connector" if label == "SC" else "")
        H, M = frame(holder), frame(model)
        grasp = np.linalg.inv(M) @ frame(model+"/Grip")
        grasp[:3,:3] = grasp_axes(label)
        templates[label] = Template(samples(holder,H), samples(body,M),
                                    np.linalg.inv(H) @ M, grasp, pull_axis(label), H[:3,3])
    return templates


def holder_frame(x, y, yaw, height):
    T = np.eye(4)
    T[:3,:3] = R.from_euler("z", yaw, degrees=True).as_matrix()
    T[:3,3] = [x*.001, y*.001, height]
    return T


def locate(P, distance, cad):
    # Correlate the assembly edges over the complete image at reduced resolution.
    scale = 4
    score = cv2.resize(np.exp(-.5*(distance/2.5)**2), None, fx=1/scale, fy=1/scale,
                       interpolation=cv2.INTER_AREA)
    score -= .75 * cv2.GaussianBlur(score, (0,0), 2.5)
    points = np.vstack([cad.holder, transform(cad.mount, cad.plug)])
    best = -np.inf
    origin = cad.origin
    for yaw in range(-20,21,4):
        xy = project(P, transform(holder_frame(*(1000 * origin[:2]), yaw, cad.height),points)) / scale
        ij = np.rint(xy).astype(int)
        start = ij.min(axis=0)
        u,v = (ij-start).T
        kernel = np.zeros((v.max()+1,u.max()+1),np.float32)
        kernel[v,u] = 1
        response = cv2.matchTemplate(score, kernel/kernel.sum(), cv2.TM_CCORR)
        _,peak,_,pos = cv2.minMaxLoc(response)
        if peak > best:
            best = peak
            uv = project(P,origin) + (pos-start)*scale + (scale-1)/2
            # Intersect the ray with the top face of the board.
            A = P[:2] - uv[:,None]*P[2]
            xy_mm = -1000*np.linalg.solve(A[:,:2], A[:,2]*cad.height+A[:,3])
            guess = np.r_[xy_mm,yaw]
    return guess


def estimate(rgb, P, cad, fixed_holder=None):
    """Use only the current RGB image, camera calibration and local CAD data."""
    distance = cv2.distanceTransform(255-edges(rgb), cv2.DIST_L2, 5)

    def residual(T, points):
        uv = project(P, transform(T, points))
        return map_coordinates(distance, uv.T[::-1], order=1, cval=50, output=float)

    def fixture(q):
        return holder_frame(*q, cad.height)

    # Fit the clamp first. Let the plug move a small distance inside its guide.
    if fixed_holder is None:
        guess = locate(P, distance, cad)
        result = least_squares(lambda q: residual(fixture(q), cad.holder), guess,
                               loss="soft_l1", f_scale=2, max_nfev=40)
        H = fixture(result.x)
    else:
        H = fixed_holder
    def plug(q):
        local = cad.mount.copy()
        local[:3,3] += q[:3]*.001
        local[:3,:3] = R.from_rotvec(q[3:],degrees=True).as_matrix() @ local[:3,:3]
        return H @ local

    # Regularize the weakly observed depth and roll using the clamp clearance.
    def cost(q):
        return np.r_[residual(plug(q), cad.plug), 5*q/[.6,1.,.7,4.,2.,2.]]

    limit = np.array([2.,3.,2.,8.,5.,5.])
    # Repeated edges on the duplex plug can trap the fit in a local minimum.
    # Start on both sides of the nominal seat and keep the lowest RGB cost.
    def refine(y):
        return least_squares(cost, [0., y, 0., 0., 0., 0.], bounds=(-limit,limit),
                             loss="soft_l1", f_scale=2, max_nfev=45)

    result = refine(0.)
    if np.mean(residual(plug(result.x), cad.plug) < 2.5) < .85:
        result = min(result, refine(-1.), refine(1.), key=lambda fit: fit.cost)
    M = plug(result.x)
    scores = tuple(float(np.mean(residual(T,pts) < 2.5))
                   for T,pts in [(H,cad.holder),(M,cad.plug)])
    if scores[0] < (.40 if fixed_holder is not None else .75) or scores[1] < .75:
        raise RuntimeError(f"Insufficient RGB edge support. Holder {scores[0]:.0%}, plug {scores[1]:.0%}.")
    return Estimate(H, M, M @ cad.grasp, (H @ cad.mount)[:3,:3] @ cad.pull, scores)
