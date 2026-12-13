"""Stage 11 on a synthetic ROS 2 MCAP written here with mcap_ros2.writer. Run: ~/venvs/cell/bin/python tests/test_extract_frames.py"""
import importlib.util
import json
import pathlib
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("extract_frames", HERE.parent / "11_extract_frames.py")
ef = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ef)

try:
    from mcap_ros2.writer import Writer
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False

DEFS = {
    "builtin_interfaces/Time": "int32 sec\nuint32 nanosec\n",
    "std_msgs/Header": "builtin_interfaces/Time stamp\nstring frame_id\n",
    "geometry_msgs/Point": "float64 x\nfloat64 y\nfloat64 z\n",
    "geometry_msgs/Quaternion": "float64 x\nfloat64 y\nfloat64 z\nfloat64 w\n",
    "geometry_msgs/Pose": "geometry_msgs/Point position\ngeometry_msgs/Quaternion orientation\n",
}
ROBOT = "std_msgs/Header header\nfloat64[] position\ngeometry_msgs/Pose tcp_pose\nuint8 mode\n"
GRIP = "std_msgs/Header header\nfloat64 width\n"
IMG = "std_msgs/Header header\nstring format\nuint8[] data\n"


def msgdef(top):
    return top + "".join("=" * 80 + f"\nMSG: {name}\n{text}" for name, text in DEFS.items())


def write_episode(root, name, complete=True, n=5):
    ep = root / name
    (ep / "bag").mkdir(parents=True)
    (ep / "episode.json").write_text(json.dumps({"episode": name, "task": "synthetic", "outcome": "success"}))
    with open(ep / "bag" / "bag_0.mcap", "wb") as f:
        w = Writer(f)
        s_robot = w.register_msgdef("test_msgs/msg/RobotState", msgdef(ROBOT))
        s_grip = w.register_msgdef("test_msgs/msg/GripperState", msgdef(GRIP))
        s_img = w.register_msgdef("test_msgs/msg/Image", msgdef(IMG))
        for i in range(n):
            t = 100 + i * 0.1
            hdr = {"stamp": {"sec": int(t), "nanosec": int(round((t - int(t)) * 1e9))}, "frame_id": ""}
            ns = int(t * 1e9)
            w.write_message("/gripper/state", s_grip, {"header": hdr, "width": 0.04 - 0.001 * i}, log_time=ns, publish_time=ns)
            w.write_message("/robot/state", s_robot, {"header": hdr, "position": [0.1 * i, 0, 0, 0, 0, 0.5], "mode": 1,
                            "tcp_pose": {"position": {"x": 0.5, "y": 0.0, "z": 0.1 * i}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}},
                            log_time=ns + 1, publish_time=ns + 1)
            for cam in ("cam1", "cam2"):
                w.write_message(f"/cameras/{cam}/image", s_img, {"header": hdr, "format": "jpeg", "data": list(b"\xff\xd8" + bytes([i]) * 8)},
                                log_time=ns + 2, publish_time=ns + 2)
        w.finish()
    if complete:
        (ep / "uploaded.json").write_text("{}")
    return ep


@unittest.skipUnless(HAVE, "mcap_ros2.writer not importable in this interpreter (use ~/venvs/cell/bin/python)")
class Extract(unittest.TestCase):
    def test_roundtrip_and_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            write_episode(d / "eps", "ep-ok")
            write_episode(d / "eps", "ep-partial", complete=False)
            complete, incomplete = ef.list_episodes(d / "eps")
            self.assertEqual([p.name for p in complete], ["ep-ok"])
            self.assertEqual([p.name for p in incomplete], ["ep-partial"])
            c = ef.extract_episode(complete[0], d / "out", ["cam1", "cam2"])
            self.assertEqual(c["state_rows"], 5)
            self.assertEqual(c["frames"], {"cam1": 5, "cam2": 5})
            out = d / "out" / "ep-ok"
            self.assertEqual((out / "cam1" / "000003.jpg").read_bytes(), b"\xff\xd8" + bytes([3]) * 8)
            rows = (out / "state.csv").read_text().splitlines()
            self.assertEqual(rows[0].split(",")[:3], ["stamp_s", "j0", "j1"])
            self.assertEqual(len(rows), 6)
            self.assertTrue(rows[-1].split(",")[-1].startswith("0.036"))
            self.assertTrue((out / "extract.done").exists())
            self.assertIsNone(ef.extract_episode(complete[0], d / "out", ["cam1", "cam2"]))  # idempotent
            self.assertEqual(ef.main(["--episodes", str(d / "eps"), "--out", str(d / "out"), "--dry-run"]), 0)

    def test_missing_episodes_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(ef.main(["--episodes", d + "/none", "--out", d + "/o"]), 2)
            self.assertEqual(ef.main(["--episodes", d + "/none", "--out", d + "/o", "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
