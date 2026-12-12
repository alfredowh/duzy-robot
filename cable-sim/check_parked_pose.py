"""Test RGB registration without running the robot or reading live poses in the estimator."""
import cv2
import numpy as np
from pxr import Usd, UsdGeom

from parked_pose import cad_templates, estimate
from sim_camera import Camera, ROOT, WristFisheye, camera_matrix
from camera_config import CABLE, MAST, MAST_SIZE, WRIST_SIZE, disable_cable
from vision_run import offset_board, errors


def main():
    size = MAST_SIZE
    stage = Usd.Stage.Open(str(ROOT/"cable_cell.usda"))
    stage.SetEditTarget(stage.GetSessionLayer())
    P = camera_matrix(stage,MAST,*size)
    templates = cad_templates(P,size)
    disable_cable(stage)
    camera = Camera(stage,size)
    assert not stage.GetPrimAtPath(CABLE).IsActive()
    wrist = WristFisheye(stage).render(camera)
    assert wrist.shape == (*WRIST_SIZE[::-1], 3) and wrist.std() > 5
    print(f"Overhead {MAST_SIZE}, wrist {WRIST_SIZE}, cable off.")
    rng = np.random.default_rng(42)

    def truth(name):
        p = stage.GetPrimAtPath("/World/Station/Baseplate/"+name)
        return np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0).RemoveScaleShear()).T

    print("Offline CAD test. Noise sigma is 2 RGB levels. Poses are in mm and degrees.")
    for offset in [(0,0,0),(12,-16,7),(-18,-20,-9)]:
        stage.GetSessionLayer().Clear()
        disable_cable(stage)
        offset_board(stage,offset)
        rgb = camera.render(P)
        assert rgb.shape == (*MAST_SIZE[::-1], 3)
        noise = rng.normal(0,2,rgb.shape[:2]).astype(np.int16)
        image = np.clip(rgb+noise[:,:,None],0,255).astype(np.uint8)
        for label, cad in templates.items():
            fit = estimate(image,P,cad)
            model = "Parked"+label+"/Geometry"+("/SC_plug_connector" if label=="SC" else "")
            h, a = errors(truth(label+"Park"),fit.holder)
            g, b = errors(truth(model)@cad.grasp,fit.pick)
            print(f"{offset} {label} holder {h:.3f} mm, {a:.3f} deg. Grasp {g:.3f} mm, {b:.3f} deg.")
            assert h < .5 and a < 2 and g < 1 and b < 3
    for label, cad in templates.items():
        for case, image in [("blank",np.zeros_like(rgb)),("blurred",cv2.GaussianBlur(rgb,(81,81),30))]:
            try:
                estimate(image,P,cad)
            except RuntimeError as err:
                print(f"{label} rejected {case} image. {err}")
            else:
                raise AssertionError(f"Accepted {case} image for {label}.")


if __name__ == "__main__":
    main()
