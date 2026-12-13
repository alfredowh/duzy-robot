"""Render both RGB views in the approximate pose of the two cell photos."""
import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from gripper_frames import JAW_CENTER_X
from camera_config import MAST, MAST_SIZE, disable_cable
from sim_camera import Camera, ROOT, WristFisheye, camera_matrix, gl

MEDIA = ROOT / "media"
ROBOT = "/World/Cell/UF850/"
BOARD = "/World/Station/Baseplate/"


def set_reference_pose(stage):
    """Set visual poses in the session layer. Do not start the physics solver."""
    def frame(path):
        body = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        return np.array(body.ComputeLocalToWorldTransform(0)).T

    def place(path, world):
        body = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        reset = body.GetResetXformStack()
        if not reset:
            parent = body.GetPrim().GetParent().GetPath()
            world = np.linalg.solve(frame(parent), world)
        body.MakeMatrixXform().Set(Gf.Matrix4d(world.T.tolist()))
        body.SetResetXformStack(reset)

    # Joint angles estimated from the gripper and table landmarks in both views.
    angles = [-35.763, -66.695, -89.733, 227.413, 57.450, -61.219]
    mount = np.linalg.solve(frame(ROBOT+"Arm/link6"), frame(ROBOT+"WSG50"))
    link = frame(ROBOT+"Arm")
    for i, angle in enumerate(angles, 1):
        joint = UsdPhysics.RevoluteJoint.Get(stage, ROBOT+f"Arm/joints/joint{i}")
        q = joint.GetLocalRot0Attr().Get()
        base = Rotation.from_quat([*q.GetImaginary(), q.GetReal()])
        step = np.eye(4)
        step[:3, :3] = (base * Rotation.from_euler("z", angle, degrees=True)).as_matrix()
        step[:3, 3] = joint.GetLocalPos0Attr().Get()
        link = link @ step
        place(ROBOT+f"Arm/link{i}", link)
    housing = link @ mount
    place(ROBOT+"WSG50", housing)
    for name, shift in [("LeftJaw", -.0025), ("RightJaw", .0025)]:
        jaw = housing.copy()
        jaw[:3, 3] += (JAW_CENTER_X + shift) * housing[:3, 0]
        place(ROBOT+name, jaw)

    sfp = np.eye(4)
    sfp[:3, :3] = Rotation.from_euler("z", 14, degrees=True).as_matrix()
    sfp[:3, 3] = [.215, -.101, .006]
    place(BOARD+"ParkedSFP", sfp)
    stage.GetPrimAtPath(BOARD+"ParkedSC").SetActive(False)


def add_card(camera):
    """Draw the 5 by 7 calibration target on the tabletop for this preview."""
    aruco = cv2.aruco
    markers = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, "CharucoBoard_create"):
        board = aruco.CharucoBoard_create(5, 7, .0285, .021, markers)
        pixels = board.draw((600, 840))
    else:
        board = aruco.CharucoBoard((5, 7), .0285, .021, markers)
        pixels = board.generateImage((600, 840))
    camera.upload_texture("card", cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB))
    handle = gl.glGenLists(1)
    gl.glNewList(handle, gl.GL_COMPILE)
    gl.glEnable(gl.GL_TEXTURE_2D)
    gl.glBindTexture(gl.GL_TEXTURE_2D, camera.textures["card"])
    gl.glColor3f(.9, .9, .9)
    gl.glNormal3f(0, 0, 1)
    gl.glBegin(gl.GL_QUADS)
    for u, v in [(0, 0), (1, 0), (1, 1), (0, 1)]:
        gl.glTexCoord2f(u, v)
        gl.glVertex3f(.060 + v*.1995, -.255 - u*.1425, .0005)
    gl.glEnd()
    gl.glDisable(gl.GL_TEXTURE_2D)
    gl.glEndList()
    camera.objects.append((camera.stage.GetPrimAtPath("/World"), handle))


def compare():
    """Place the two photos next to the rendered frames at the same scale."""
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (996, 784), (15, 23, 35))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", 20)
    for x, source, title in [(12, "real", "Real"), (504, "sim", "Simulation")]:
        for y, name, height in [(48, "overhead", 300), (402, "wrist", 360)]:
            draw.text((x, y-34), f"{title}   /   {name.capitalize()}", font=font)
            with Image.open(MEDIA / f"{source}_{name}.png") as image:
                sheet.paste(image.resize((480, height), Image.Resampling.LANCZOS), (x, y))
    sheet.save(MEDIA / "camera_comparison.png")


def main():
    stage = Usd.Stage.Open(str(ROOT / "cable_cell.usda"))
    stage.SetEditTarget(stage.GetSessionLayer())
    disable_cable(stage)
    set_reference_pose(stage)
    camera = Camera(stage)
    add_card(camera)
    images = {
        "overhead": camera.overhead(camera_matrix(stage, MAST, *MAST_SIZE)),
        "wrist": WristFisheye(stage).render(camera),
    }
    for name, rgb in images.items():
        path = MEDIA / f"sim_{name}.png"
        if not cv2.imwrite(str(path), rgb[:, :, ::-1]):
            raise OSError(path)
        print(path.name, rgb.shape)
    if all((MEDIA / f"real_{name}.png").exists() for name in images):
        compare()


if __name__ == "__main__":
    main()
