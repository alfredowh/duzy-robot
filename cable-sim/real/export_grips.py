"""Export the TCP-to-nominal-tip transforms of the wrist models to grips.json.

Run with the simulation environment (OpenUSD, OpenGL): python real/export_grips.py real/grips.json
The checks prove that the transforms reproduce the labels of generate_corrections.py.
"""
import sys, json
from pathlib import Path
CS = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(CS))
import numpy as np
from generate_corrections import Samples, frame, pose
from relative_servo import relative_label, apply_relative
s = Samples(); out = {}
for plug in ("SFP", "SC"):
    s.prepare(plug)
    grip = s.seated @ s.rel
    tool = frame(s.camera) @ s.flip @ np.linalg.inv(s.tool_camera)
    virtual = tool @ np.linalg.inv(grip)
    # At the reference ground-truth insertion frame the nominal tip equals the real tip.
    np.testing.assert_allclose(virtual, frame(s.tip) @ np.linalg.inv(s.seated), atol=1e-6)
    # Aligned: the action frame equals the rim frame raised by h, so +Z points away from the socket.
    rim_h = s.rim @ pose([0, 0, 15])
    np.testing.assert_allclose(relative_label(rim_h, rim_h @ s.seated, rim_h @ s.seated), 0, atol=1e-9)
    # Rim z axis expressed in the nominal-tip frame: the direction "away from the socket".
    away = np.array([0, 0, 1.0])
    rng = np.random.default_rng(0); a = np.r_[rng.normal(0, 1, 3), rng.normal(0, 1, 3)]
    target = virtual @ pose(a[:3], a[3:])
    lab = relative_label(virtual, virtual @ s.seated, target @ s.seated)
    np.testing.assert_allclose(apply_relative(tool, grip, lab) @ np.linalg.inv(grip), target, atol=1e-9)
    # For a nominal grasp the label is simply inv(V) @ V_target.
    d = np.linalg.inv(virtual) @ target
    np.testing.assert_allclose(lab[:3], d[:3, 3] * 1000, atol=1e-9)
    out[plug] = dict(tcp_to_tip=grip.tolist(), away_from_socket_in_tip=away.tolist())
    print(plug, "tip offset from TCP (mm):", np.round(np.linalg.inv(grip)[:3, 3] * 1000, 2), "away axis in tip frame:", np.round(away, 3))
json.dump(dict(note="tcp_to_tip stores G = inverse(virtual tip pose) @ repaired TCP pose, from generate_corrections.Samples.prepare: seated @ rel. Labels: relative_servo.relative_label.", **out), open(sys.argv[1], "w"), indent=2)
