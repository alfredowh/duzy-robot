"""Render USD geometry with Mesa EGL. This also works on a CPU-only host."""
import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import cv2
import numpy as np
from OpenGL import EGL as egl, GL as gl
from pxr import Usd, UsdGeom, UsdShade

from camera_config import MAST_SIZE, WRIST

ROOT = Path(__file__).resolve().parent


def camera_matrix(stage, path, width, height):
    camera = UsdGeom.Camera.Get(stage, path)
    f = width * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get()
    world = np.array(camera.ComputeLocalToWorldTransform(0).RemoveScaleShear()).T
    return projection(world, f, width, height)


def projection(world, f, width, height):
    # OpenCV camera axes and pixel centres.
    k = np.array([[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1]])
    return k @ np.diag([1, -1, -1]) @ np.linalg.inv(world)[:3]



class WristFisheye:
    """Render the calibrated wrist image from overlapping rectilinear views."""

    def __init__(self, stage):
        self.camera = UsdGeom.Camera.Get(stage, WRIST)
        self.clipping_range = self.camera.GetClippingRangeAttr().Get()
        prim = self.camera.GetPrim()

        def lens(name):
            return prim.GetAttribute("omni:lensdistortion:opencvFisheye:"+name).Get()

        width, height = lens("imageSize")
        self.size = (width, height)
        k = np.array([[lens("fx"), 0, lens("cx")], [0, lens("fy"), lens("cy")], [0, 0, 1]])
        d = np.array([lens(f"k{i}") for i in range(1, 5)])
        pixels = np.indices((height, width), dtype=np.float64)[::-1].transpose(1, 2, 0)
        xy = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), k, d).reshape(-1, 2)
        rays = np.column_stack((xy, np.ones(len(xy))))

        # One front and four side views cover the forward hemisphere.
        forwards = np.array([[0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
        face_ids = np.argmax(rays @ forwards.T, axis=1)
        self.face_size = 640
        self.focal = (self.face_size - 3) / 2
        centre = (self.face_size - 1) / 2
        self.faces = []
        for i, forward in enumerate(forwards):
            down_hint = [0, 0, 1] if forward[1] else [0, 1, 0]
            right = np.cross(down_hint, forward)
            down = np.cross(forward, right)
            optical_from_face = np.column_stack((right, down, forward))
            indices = np.flatnonzero(face_ids == i)
            local = rays[indices] @ optical_from_face
            uv = (self.focal * local[:, :2] / local[:, 2:] + centre).astype(np.float32)
            # Pack the sample coordinates into a 2D map for OpenCV.
            map_height = (len(uv) + width - 1) // width
            remap = np.zeros((map_height * width, 2), dtype=np.float32)
            remap[:len(uv)] = uv
            self.faces.append((optical_from_face, indices, remap.reshape(map_height, width, 2)))

    def render(self, renderer):
        width, height = self.size
        world_from_wrist = np.array(self.camera.ComputeLocalToWorldTransform(0).RemoveScaleShear()).T
        optical_to_usd = np.diag([1, -1, -1])
        rgb = np.empty((height * width, 3), dtype=np.uint8)
        for optical_from_face, indices, remap in self.faces:
            world_from_face = world_from_wrist.copy()
            world_from_face[:3, :3] = (world_from_wrist[:3, :3] @ optical_to_usd
                                       @ optical_from_face @ optical_to_usd)
            size = (self.face_size, self.face_size)
            source = renderer.render(projection(world_from_face, self.focal, *size), size,
                                     clipping_range=self.clipping_range)
            samples = cv2.remap(source, remap, None, cv2.INTER_LINEAR)
            rgb[indices] = samples.reshape(-1, 3)[:len(indices)]
        return rgb.reshape(height, width, 3)

def triangles(prim):
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        return np.array(mesh.GetPointsAttr().Get()), faces
    if prim.IsA(UsdGeom.Cube):
        xyz = np.indices((2, 2, 2)).reshape(3, -1).T
        quads = np.array([[0,1,3,2], [4,6,7,5], [0,4,5,1], [2,3,7,6], [0,2,6,4], [1,5,7,3]])
        return (xyz-.5)*prim.GetAttribute("size").Get(), quads[:, [0,1,2,0,2,3]].reshape(-1,3)
    # Use short cylinders for the cable jackets.
    r = prim.GetAttribute("radius").Get()
    h = prim.GetAttribute("height").Get()
    n = 20
    a = np.arange(n)*2*np.pi/n
    ring = np.c_[r*np.cos(a), r*np.sin(a), np.full(n, h/2)]
    vertices = np.vstack([ring, ring*[1,1,-1]])
    axis = "ZXY".index(prim.GetAttribute("axis").Get())
    i = np.arange(n)
    j = (i+1) % n
    faces = np.vstack([np.c_[i,j,j+n], np.c_[i,j+n,i+n], np.c_[i*0,i,j], np.c_[i*0+n,j+n,i+n]])
    return np.roll(vertices, axis, axis=1), faces


def surface(prim):
    if "/Arm/" in str(prim.GetPath()):
        return (.92, .94, .96), None
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return (.6, .6, .6), None
    shader = mat.GetPrim().GetChild("Surface")
    texture = mat.GetPrim().GetChild("Color")
    path = ROOT / texture.GetAttribute("inputs:file").Get().path if texture else None
    return np.sqrt(shader.GetAttribute("inputs:diffuseColor").Get()), path


class Camera:
    """Cache mesh buffers. Read current rigid poses for each exposure."""
    def __init__(self, stage, size=MAST_SIZE):
        self.stage = stage
        self.size = size
        d = self.display = egl.eglGetDisplay(egl.EGL_DEFAULT_DISPLAY)
        egl.eglInitialize(d, None, None)
        config = (egl.EGLConfig*1)()
        attrs = [egl.EGL_SURFACE_TYPE, egl.EGL_PBUFFER_BIT, egl.EGL_RENDERABLE_TYPE,
                 egl.EGL_OPENGL_BIT, egl.EGL_RED_SIZE, 8, egl.EGL_GREEN_SIZE, 8,
                 egl.EGL_BLUE_SIZE, 8, egl.EGL_DEPTH_SIZE, 24, egl.EGL_NONE]
        egl.eglChooseConfig(d, attrs, config, 1, egl.EGLint())
        egl.eglBindAPI(egl.EGL_OPENGL_API)
        self.context = egl.eglCreateContext(d, config[0], egl.EGL_NO_CONTEXT, None)
        self.buffer = egl.eglCreatePbufferSurface(d, config[0], [
            egl.EGL_WIDTH, size[0], egl.EGL_HEIGHT, size[1], egl.EGL_NONE])
        self.activate()
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_NORMALIZE)
        gl.glEnable(gl.GL_LIGHTING)
        gl.glEnable(gl.GL_LIGHT0)
        gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT, [.54, .54, .54, 1])
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, [.53, .53, .53, 1])
        gl.glEnable(gl.GL_COLOR_MATERIAL)
        gl.glClearColor(.16,.19,.23,1)
        self.textures = {}
        self.objects = []
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if p.GetTypeName() not in ("Cube", "Cylinder", "Capsule", "Mesh"):
                continue
            if "/collisions/" in str(p.GetPath()) or UsdGeom.Imageable(p).ComputeVisibility() == "invisible":
                continue
            self.objects.append((p, self.compile(p)))

    def activate(self):
        egl.eglMakeCurrent(self.display, self.buffer, self.buffer, self.context)

    def compile(self, prim):
        vertices, faces = triangles(prim)
        v = vertices[faces].astype('f')
        normals = np.cross(v[:,1]-v[:,0], v[:,2]-v[:,0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
        color, path = surface(prim)
        if path and path not in self.textures:
            data = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)[::-1].copy()
            self.textures[path] = gl.glGenTextures(1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.textures[path])
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB, data.shape[1], data.shape[0],
                            0, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, data)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
        gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
        gl.glVertexPointerf(v.reshape(-1,3))
        gl.glNormalPointerf(normals.repeat(3, axis=0))
        if path:
            uv = np.array(prim.GetAttribute("primvars:st").Get())[faces].reshape(-1,2)
            gl.glEnableClientState(gl.GL_TEXTURE_COORD_ARRAY)
            gl.glTexCoordPointerf(uv)
        handle = gl.glGenLists(1)
        gl.glNewList(handle, gl.GL_COMPILE)
        gl.glColor3f(*color)
        if path:
            gl.glEnable(gl.GL_TEXTURE_2D)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.textures[path])
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, faces.size)
        gl.glDisable(gl.GL_TEXTURE_2D)
        gl.glEndList()
        gl.glDisableClientState(gl.GL_TEXTURE_COORD_ARRAY)
        return handle

    def render(self, P, size=None, include=None, *, clipping_range=(.012, 10.)):
        self.activate()
        w,h = size or self.size
        if w > self.size[0] or h > self.size[1]:
            raise ValueError("Image exceeds the EGL buffer size.")
        near, far = clipping_range
        gl.glViewport(0,0,w,h)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT | gl.GL_COLOR_BUFFER_BIT)
        # Convert the calibrated pinhole projection to OpenGL clip coordinates.
        x,y,z = P
        clip = np.array([(2*x-(w-1)*z)/w, ((h-1)*z-2*y)/h, z*(far+near)/(far-near), z])
        clip[2,3] -= 2*far*near/(far-near)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadMatrixd(clip.T.copy())
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, [-.35,-.45,1.,0.])
        cache = UsdGeom.XformCache()
        for prim, handle in self.objects:
            if include is None or include in str(prim.GetPath()):
                gl.glLoadMatrixd(np.array(cache.GetLocalToWorldTransform(prim)))
                gl.glCallList(handle)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        raw = gl.glReadPixels(0,0,w,h,gl.GL_RGB,gl.GL_UNSIGNED_BYTE)
        return np.frombuffer(raw, np.uint8).reshape(h,w,3)[::-1].copy()

    def cad_depth(self):
        """Read a reference mesh for template construction only."""
        w,h = self.size
        raw = gl.glReadPixels(0,0,w,h,gl.GL_DEPTH_COMPONENT,gl.GL_FLOAT,outputType=bytes)
        z = np.frombuffer(raw, np.float32).reshape(h,w)[::-1]
        return .012 / (1 - z*(1-.012/10))
