"""Render the recorded PhysX motion and the original mast observations."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom, Gf

from parked_pose import cad_templates, project, transform
from gripper_frames import recorded_center
from camera_config import MAST, MAST_SIZE, WRIST_SIZE, disable_cable
from sim_camera import Camera, ROOT, WristFisheye, camera_matrix, projection
from vision_run import offset_board

SIZE = (704, 612)
SIDE = (1480,816)
CANVAS = (3008,2160)
TEAL = (50, 233, 206)
GOLD = (255, 190, 64)
WHITE = (247,250,255)
MUTED = (167,187,209)
INK = (14,24,39)


def view(target, direction, span):
    eye = target + np.array(direction)
    world = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0,0,1)).GetInverse()
    w,h = SIDE
    return projection(np.array(world).T, np.linalg.norm(direction)*w/span, w,h)


class Motion:
    def __init__(self, path):
        data = np.load(path/"motion.npz")
        stage = Usd.Stage.Open(str(ROOT/"cable_cell.usda"))
        stage.SetEditTarget(stage.GetSessionLayer())
        self.stage = stage
        self.fps = int(data["fps"])
        self.cable = bool(data["cable"])
        if tuple(data["mast_size"]) != MAST_SIZE or tuple(data["wrist_size"]) != WRIST_SIZE:
            raise ValueError("The recorded camera sizes differ from the current settings.")
        if not self.cable:
            disable_cable(stage)
        offset_board(stage, data["board"])
        self.frames = data["poses"]
        self.jaw_center_x = recorded_center(data)
        self.events = {int(i):name for i,name in data["events"]}
        self.success = bool(data["success"])
        log = path/"results.txt"
        self.relative_plugs = set()
        if log.exists():
            self.relative_plugs = {line.split()[0] for line in log.read_text().splitlines()
                                   if " wrist " in line and "rotvec " in line}
        self.ops = []
        self.bodies = {}
        for name in data["paths"]:
            body = UsdGeom.Xformable(stage.GetPrimAtPath(str(name)))
            reset = body.GetResetXformStack()
            self.ops.append(body.MakeMatrixXform())
            body.SetResetXformStack(reset)
            self.bodies[body.GetPrim().GetName()] = body
        self.cam = Camera(stage, MAST_SIZE)
        self.wrist = WristFisheye(stage)
        self.mast = camera_matrix(stage, MAST, *MAST_SIZE)
        self.left = view(np.array([0,-.035,.112]), [-.65,-.25,.25], .535)
        self.right = view(np.array([0,-.035,.103]), [.57,.145,.32], .54)

    def set_frame(self, i):
        for op, value in zip(self.ops,self.frames[i]):
            op.Set(Gf.Matrix4d(value.tolist()))

    def views(self, i):
        self.set_frame(i)
        # Recompute only the wrist extrinsics. All views use the same physics sample.
        return (self.cam.overhead(self.mast), self.wrist.render(self.cam),
                self.cam.render(self.left, SIDE), self.cam.render(self.right, SIDE))

    def gap(self):
        def pos(name):
            return np.array(self.bodies[name].ComputeLocalToWorldTransform(0).ExtractTranslation())
        return 1000*np.linalg.norm(pos("LeftJaw")-pos("RightJaw"))


def text(image, xy, string, size, color=WHITE, bold=False):
    style = "Bold" if bold else "Regular"
    font = ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{style}.ttf", size)
    ImageDraw.Draw(image).text(xy,string,font=font,fill=color,anchor="lm")


def layout(left, right, title, mode, color, footer):
    image = Image.new("RGB",(1440,810),INK)
    image.paste(Image.fromarray(left),(12,100))
    image.paste(Image.fromarray(right),(724,100))
    text(image,(30,49),title,36,WHITE,True)
    text(image,(1020,49),mode,26,color,True)
    text(image,(30,760),footer,23,MUTED)
    text(image,(1190,760),"ISAAC SIM   /   CPU",19,WHITE,True)
    return image


def observations(path):
    panels = []
    for label in ("SFP","SC"):
        data = json.loads((path/(label+".json")).read_text())
        P,H,M,G = (np.array(data[k]) for k in ("projection","holder","plug","pick"))
        rgb = cv2.cvtColor(cv2.imread(str(path/(label+".png"))),cv2.COLOR_BGR2RGB)
        if not panels:
            templates = cad_templates(P, rgb.shape[1::-1])
        cad = templates[label]
        center = project(P, (G[:3,3] + H[:3,3])/2)
        A = np.c_[np.eye(2)*1.95, np.array(SIZE)/2 - 1.95*center]
        panel = cv2.warpAffine(rgb,A,SIZE)
        def pixel(x):
            return np.rint(project(P,x)*1.95+A[:,2]).astype(int)
        for T, samples, color in [(H,cad.holder,TEAL),(M,cad.plug,GOLD)]:
            for point in pixel(transform(T,samples)):
                cv2.circle(panel,point,1,color,-1,cv2.LINE_AA)
        a,b = pixel(np.array([G[:3,3], G[:3,3]+.042*np.array(data["pull"])]))
        for color, thickness in [(INK,8),(WHITE,4)]:
            cv2.circle(panel,a,13,color,thickness,cv2.LINE_AA)
            cv2.arrowedLine(panel,a,b,color,thickness,cv2.LINE_AA,tipLength=.14)
        panels.append(panel)
    image = layout(*panels,"RGB pose estimates","FIXED CAMERA",
                   TEAL,"Each image shows the view before the pick. The circle marks the grasp point.")
    for x,label in [(12,"SFP    /    Port A"),(724,"Duplex SC    /    Port B")]:
        ImageDraw.Draw(image).rectangle((x,650,x+703,711),fill=(27,41,60))
        text(image,(x+16,680),label,22,WHITE,True)
        text(image,(x+333,680),"Holder",21,TEAL,True)
        text(image,(x+445,680),"Plug",21,GOLD,True)
        text(image,(x+547,680),"Pull axis",21,WHITE,True)
    return image


def background():
    image = Image.new("RGB", CANVAS, INK)
    for x,y,title in [(24,32,"01    Overhead     /     1920 × 1200"),
                      (1968,32,"02    Wrist     /     1024 × 768"),
                      (24,1296,"03    Left side     /     Fixed"),
                      (1528,1296,"04    Right side     /     Fixed")]:
        text(image,(x,y),title,33,WHITE,True)
    return np.array(image)


def compose(run, canvas, i, label, phase):
    for (x,y),rgb in zip([(16,64),(1968,64),(16,1328),(1512,1328)],run.views(i)):
        h,w = rgb.shape[:2]
        canvas[y:y+h,x:x+w] = rgb

    panel = Image.new("RGB",(1024,432),INK)
    target = "SFP   /   Port A" if label == "SFP" else "Duplex SC   /   Port B"
    action = phase.removeprefix("RGB ").removeprefix("Ground truth ").capitalize()
    mode = "RGB + CAD" if phase.startswith("RGB") else "Simulation ground truth"
    if phase == "Wrist alignment":
        mode = ("Wrist CNN   /   XYZ + rotation" if label in run.relative_plugs
                else "Wrist CNN   /   XY + yaw")
    elif phase == "Axial insertion":
        mode = "CNN alignment   /   TCP feedback"
    elif phase == "Release":
        mode = "Open gripper and retreat"
    color = TEAL if phase.startswith("RGB") else GOLD
    if i >= len(run.frames)-run.fps//2:
        target = "Final check"
        action = "Both seated by pose" if run.success else "Run failed"
    text(panel,(20,62),target,46,WHITE,True)
    text(panel,(20,140),action,61,color,True)
    text(panel,(20,216),mode,39,WHITE)
    text(panel,(20,298),f"Time   {(i+1)/run.fps:05.2f} s       Jaw gap   {run.gap():04.1f} mm",36,MUTED)
    cable = "Cable on" if run.cable else "Cable off"
    text(panel,(20,383),f"Isaac Sim     /     Assisted grasp     /     {cable}",34,MUTED)
    canvas[832:1264,1968:2992] = panel
    return canvas


def replay(folder, output):
    # Save the fit as a separate still. Do not interrupt the camera recording.
    observations(folder).save(output.with_suffix(".png"))
    run = Motion(folder)
    canvas = background()
    w,h = CANVAS
    command = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}",
               "-r",str(run.fps),"-i","pipe:0","-c:v","libx264","-preset","veryfast",
               "-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        label, phase = "SFP", "RGB approach"
        for i in range(len(run.frames)):
            if i in run.events:
                label,phase = run.events[i].split(" / ")
            encoder.stdin.write(memoryview(compose(run, canvas, i, label, phase)))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("The encoder failed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    replay(args.folder,args.output)
