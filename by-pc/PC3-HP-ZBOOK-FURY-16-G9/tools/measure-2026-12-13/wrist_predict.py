import sys
sys.argv = ["x", "/home/eeschner/.claude/jobs/5a522b00/tmp/measure/out"]
exec(open("/home/eeschner/.claude/jobs/5a522b00/tmp/measure/project_wrist.py").read().replace('if __name__ == "__main__":', "if False:"))
plug, holder, grip, tip = points_base("calib")
for name in ("half_023352", "pregrasp_023230"):
    fn, q = FRAMES[name]
    p0, _ = project(np.array([grip]), q)
    for label, d in (("scene z (+14.8 z)", [0, 0, 14.8]), ("phone fit (+5.9 x, +18.8 z)", [5.9, 0, 18.8]),
                     ("phone range lo (+2.2 x, +17.6 z)", [2.2, 0, 17.6]), ("phone range hi (+10.3 x, +21.2 z)", [10.3, 0, 21.2])):
        p, _ = project(np.array([grip + np.array(d) / 1000]), q)
        print(f"{name}: {label:34s} grip point moves by du {p[0,0]-p0[0,0]:+6.1f}, dv {p[0,1]-p0[0,1]:+6.1f} px")
