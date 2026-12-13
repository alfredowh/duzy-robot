"""From read-off pixel coords in a side view: plug body corners (boot face top/left = the 25 mm edge on the cable side,
far edge right/bottom) and the fingertip apex E -> scale, along-axis distance of E above the boot face, offset below.
Usage: side_calc.py top_x top_y left_x left_y right_x right_y bottom_x bottom_y E_x E_y planned_along_mm"""
import sys, numpy as np
v = list(map(float, sys.argv[1:11])); planned = float(sys.argv[11])
top, left, right, bottom, E = (np.array(v[i:i + 2]) for i in range(0, 10, 2))
w1, w2 = np.linalg.norm(left - top), np.linalg.norm(bottom - right)
scale = (w1 + w2) / 2 / 25.0
M = (top + left) / 2; Mf = (right + bottom) / 2
u = (M - Mf) / np.linalg.norm(M - Mf)              # body -> gripper along the plug axis
e = (left - top) / w1
n = np.array([u[1], -u[0]]); n = n if n @ (left - top) > 0 else -n   # perpendicular, toward the 'left/lower' side
d = E - M
along, perp = d @ u / scale, d @ n / scale
print(f"scale {scale:.2f} px/mm (edges {w1:.0f}/{w2:.0f} px), body length {np.linalg.norm(M - Mf) / scale:.1f} mm, "
      f"axis vs face {np.degrees(np.arccos(abs(u @ e))):.0f} deg")
print(f"fingertip apex: {along:.1f} mm above the boot face (planned {planned}), {perp:+.1f} mm off the axis toward the left/lower edge side")
print(f"=> closer than planned by {planned - along:.1f} mm, below the axis by {perp:.1f} mm")
