import sys
sys.path.insert(0, "/home/eeschner/duzy-robot/code/twin")
import numpy as np
import pick_plan as pp
pp.set_z_source("calib")
s = pp.scene(); f = s["frames"]; c = pp.CONNECTORS["sc"]
loc = s["obstacles"]["sc.plug_local"]
inv = np.linalg.inv(f["sc.model"])
grip = (inv @ f["sc.grip"])[:3, 3]; tip = (inv @ f["sc.tip"])[:3, 3]
a, j = c.grip_axis_local, c.jaw_axis_local
o = 3 - a - j
print("local axes: grip/long axis", a, "jaw axis", j, "other", o)
print("mesh extents mm per local axis:", np.round(np.ptp(loc, 0) * 1000, 1).tolist(), "min", np.round(loc.min(0)*1000,1).tolist(), "max", np.round(loc.max(0)*1000,1).tolist())
print("grip point local mm", np.round(grip * 1000, 1).tolist(), "tip local mm", np.round(tip * 1000, 1).tolist())
# width profile along the long axis: across-jaw and other-axis widths in 2 mm slices (to find the white body vs boots)
lo, hi = loc[:, a].min(), loc[:, a].max()
for z in np.arange(lo, hi, 0.003):
    sl = loc[(loc[:, a] >= z) & (loc[:, a] < z + 0.003)]
    if len(sl):
        print(f"  long {z*1000:6.1f}..{(z+0.003)*1000:6.1f} mm: jaw-axis width {np.ptp(sl[:, j])*1000:5.1f}, other width {np.ptp(sl[:, o])*1000:5.1f}, n {len(sl)}")
# where is the grasp point (TCP at grasp) along the long axis, and the pre-grasp
print("PAD_M", pp.PAD_M, "APPROACH_M", pp.APPROACH_M, "TCP_M", pp.TCP_M)
