"""Offline geometry checks. Uses the OpenUSD environment without Isaac Sim or trained weights."""
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from relative_servo import apply_relative, relative_label


def pose(xyz, angles):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    transform[:3, 3] = xyz
    return transform


class RelativeServoTest(unittest.TestCase):
    def test_unknown_grasp(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            socket = pose(rng.normal(size=3), rng.uniform(-180,180,3))
            desired = socket @ pose([0,0,.015], [0,0,90])
            tip = socket @ pose([.004,-.003,.015], rng.uniform(-5,5,3)) @ pose([0,0,0],[0,0,90])
            grip = pose([.012,0,.060], [180,0,90])
            slip = pose(rng.uniform(-.002,.002,3), rng.uniform(-4,4,3))
            tcp = tip @ pose([0,0,0],[0,0,-90]) @ grip @ slip
            held = np.linalg.inv(tcp) @ tip
            for _ in range(6):
                virtual = tcp @ np.linalg.inv(grip)
                action = relative_label(virtual, tcp @ held, desired)
                np.testing.assert_allclose(apply_relative(tcp,grip,action) @ held,desired,atol=1e-10)
                tcp = apply_relative(tcp,grip,action,.8)
            self.assertLess(np.linalg.norm(action[:3]),.01)
            self.assertLess(np.linalg.norm(action[3:]),.01)

    def test_controller_with_exact_image_labels(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from contextlib import redirect_stdout
        from io import StringIO
        from wrist_servo import WristServo

        rim = pose([.1,.2,.3],[0,0,15])
        grip = pose([.01,0,.06],[180,0,90])
        held = pose([.001,-.002,0],[2,-3,1]) @ np.linalg.inv(grip)
        tcp = np.eye(4)
        arm = SimpleNamespace(move=lambda t: np.copyto(tcp,t), q=None, fk=lambda q:tcp.copy())
        servo = WristServo.__new__(WristServo)
        servo.nominal = lambda *args: (rim,grip)
        servo.cam = SimpleNamespace(render=lambda camera:np.zeros((256,256,3),np.uint8))

        def exact_label(image):
            tip = tcp @ held
            height = (np.linalg.inv(rim) @ tip)[2,3]
            return relative_label(tcp @ np.linalg.inv(grip),tip,rim @ pose([0,0,height],[0,0,0]))

        for plug in ("SC","SFP"):
            servo.models = {plug:exact_label}
            events = {}
            with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
                servo.vision = SimpleNamespace(folder=Path(directory),camera=None)
                servo.insert(arm,plug,None,tcp.copy,lambda e:events.update({e:tcp.copy()}),
                             (3,-2,2),(1,-1))
            delta = np.linalg.inv(rim) @ events[plug+" / Axial insertion"] @ held
            self.assertLess(np.linalg.norm(delta[:2,3]),.0002)
            self.assertLess(np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude()),.22)

    def test_pure_tilt_about_nominal_tip(self):
        grip = pose([.02,0,.06],[180,0,90])
        tip = pose([0,0,.015],[4,0,0])
        desired = pose([0,0,.015],[0,0,0])
        action = relative_label(tip,tip,desired)
        np.testing.assert_allclose(action,[0,0,0,-4,0,0],atol=1e-10)
        tcp = apply_relative(tip @ grip,grip,action)
        np.testing.assert_allclose(tcp,desired @ grip,atol=1e-10)


if __name__ == "__main__":
    unittest.main()
