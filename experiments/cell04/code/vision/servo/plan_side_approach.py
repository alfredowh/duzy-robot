#!/usr/bin/env python3
"""Plan the side approach to port 2 (Port A): IK on the sim-world FK, swept-path check, writes programs/pullplace-reference/side_approach.json.
Run with ~/venvs/sim/bin/python (needs scipy, yaml). KIT-ADR-004 amendment 6."""
import json, math, sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "sim" / "world"))
from world import World, pose7_from_T
R = str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/"
import yaml; w = World(yaml.safe_load(open(R + "code/sim/world/cell04_world.yaml")))
kp = {i["name"]: i for i in json.load(open(R + "programs/pullplace-reference/key_poses.json"))["items"] if i["kind"] == "pose"}
def tcp(q): return w.fk_tcp(np.array(q))
for n in ("lift_up", "align_j6", "lin_pre_insert", "lin_at_port2", "insert"):
    T = tcp(kp[n]["joints"]); print(f"{n:15s} FK {np.round(T[:3,3]*1000,1)}  ctrl {np.round(np.array(kp[n]['tcp_pose'][:3])*1000,1)}")
def path(qa, qb, k=40):
    qa, qb = np.array(qa), np.array(qb)
    return np.array([tcp(qa + (qb - qa) * t)[:3, 3] for t in np.linspace(0, 1, k)]) * 1000
P = path(kp["align_j6"]["joints"], kp["lin_pre_insert"]["joints"])
print("align_j6->lin_pre_insert path: x max %.0f z max %.0f z min %.0f" % (P[:,0].max(), P[:,2].max(), P[:,2].min()))
P = path(kp["lift_up"]["joints"], kp["align_j6"]["joints"])
print("lift_up->align_j6 path: x max %.0f z max %.0f" % (P[:,0].max(), P[:,2].max()))
from world import fk_flange
def ik(T_goal, q0, it=300):
    q = np.array(q0, float)
    for _ in range(it):
        T = tcp(q); ep = T_goal[:3,3] - T[:3,3]
        Rerr = T_goal[:3,:3] @ T[:3,:3].T
        ang = np.array([Rerr[2,1]-Rerr[1,2], Rerr[0,2]-Rerr[2,0], Rerr[1,0]-Rerr[0,1]]) / 2
        e = np.r_[ep, ang]
        if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(ang) < 1e-5: break
        J = np.zeros((6,6)); d = 1e-6
        for j in range(6):
            qd = q.copy(); qd[j] += d; Td = tcp(qd)
            Rd = Td[:3,:3] @ T[:3,:3].T
            J[:3,j] = (Td[:3,3]-T[:3,3])/d; J[3:,j] = np.array([Rd[2,1]-Rd[1,2], Rd[0,2]-Rd[2,0], Rd[1,0]-Rd[0,1]])/2/d
        q += J.T @ np.linalg.solve(J@J.T + 1e-6*np.eye(6), e)
    return q, np.linalg.norm(ep)*1000
def path2(qa, qb, k=60):
    qa, qb = np.array(qa), np.array(qb)
    pts = []
    for t in np.linspace(0,1,k):
        q = qa + (qb-qa)*t; pts.append(np.r_[tcp(q)[:3,3], fk_flange(q)[:3,3]])
    return np.array(pts)*1000
Tpre = tcp(kp["lin_pre_insert"]["joints"])
for H in (60, 100, 150):
    Tv = Tpre.copy(); Tv[2,3] += H/1000
    qv, err = ik(Tv, kp["lin_pre_insert"]["joints"])
    P = path2(kp["lift_up"]["joints"], qv)
    print(f"H {H}: V tcp {np.round(Tv[:3,3]*1000,0)} ik err {err:.3f} mm, J deg {np.round(np.degrees(qv),1)}")
    print(f"   lift_up->V: TCP x max {P[:,0].max():.0f} y [{P[:,1].min():.0f},{P[:,1].max():.0f}] z [{P[:,2].min():.0f},{P[:,2].max():.0f}];  flange x max {P[:,3].max():.0f} z max {P[:,5].max():.0f}")
    dq = np.degrees(qv - np.array(kp["lift_up"]["joints"])); print("   joint change deg", np.round(dq,1))
P = path2(kp["align_j6"]["joints"], kp["lin_pre_insert"]["joints"]); print(f"OLD align_j6->pre: TCP x max {P[:,0].max():.0f}, flange x max {P[:,3].max():.0f} z max {P[:,5].max():.0f}")
print("---- plan: retreat, reorient in free space, over pre_insert, vertical down")
Tl = tcp(kp["lift_up"]["joints"])
def mk(Tor, xyz):
    T = Tor.copy(); T[:3,3] = np.array(xyz)/1000; return T
cands = {}
for X in (450, 500):
    W1 = mk(Tl, (X, 70, 350)); q1, e1 = ik(W1, kp["lift_up"]["joints"])
    W2 = mk(Tpre, (X, 40, 350)); q2, e2 = ik(W2, kp["lin_pre_insert"]["joints"])
    V = mk(Tpre, (620, 37, 317)); qv, ev = ik(V, kp["lin_pre_insert"]["joints"])
    segs = [("lift_up->W1", kp["lift_up"]["joints"], q1), ("W1->W2 reorient", q1, q2), ("W2->V", q2, qv)]
    print(f"X {X}: ik err {e1:.3f} {e2:.3f} {ev:.3f} mm")
    for name, a, b in segs:
        P = path2(a, b)
        print(f"   {name:16s} TCP x [{P[:,0].min():.0f},{P[:,0].max():.0f}] y [{P[:,1].min():.0f},{P[:,1].max():.0f}] z [{P[:,2].min():.0f},{P[:,2].max():.0f}] | flange x max {P[:,3].max():.0f} z [{P[:,5].min():.0f},{P[:,5].max():.0f}] | dq max {np.degrees(np.abs(np.array(b)-np.array(a))).max():.0f} deg")
    print("   q1", np.round(np.degrees(q1),1)); print("   q2", np.round(np.degrees(q2),1)); print("   qv", np.round(np.degrees(qv),1))
X = 450
W1 = mk(Tl, (X, 70, 350)); q1, _ = ik(W1, kp["lift_up"]["joints"])
# KIT-ADR-004 am.7 (2026-12-13, cable wind): the reorient W1 -> W2 was ONE joint segment with J6 +218.8 deg, J4 -152.3 deg and J5 -94.4 deg
# (the tool swept 158.6 deg for a net 93 deg orientation change) while the plug and its fibre are held. Cause: W1 was solved on the
# J5 > 0 wrist branch (J5 +21) and W2 on lin_pre_insert's J5 < 0 branch, so the wrist flipped inside that segment. The J4 / J6 totals
# are fixed by the two taught joint configurations (lift_up J4 -182.6 J6 97.8, lin_pre_insert J4 -328.9 J6 311.3: J4 -146.3, J6
# +213.5 deg); only where they are spent can be chosen. New path: stay on the J5 < 0 branch from lift_up (J5 -2.2, next to the wrist
# singularity) and spend the J4 / J6 counter-turn there, where J5 ~ 0 makes J4 and J6 nearly coaxial: the gripper turns ~1 deg per
# segment while J4 / J6 trade 175 deg (vias: a Cartesian IK continuation of the retreat, seeded step by step, plus a joint midpoint);
# then the reorient at the free-space point in N_REORIENT steps (tool orientation slerped, IK seeded from the previous step).
from scipy.spatial.transform import Rotation as Rot, Slerp
N_RETREAT, N_REORIENT, MAX_SEG_DEG = 6, 3, 90.0
def wrap_to(q, ref): return ref + (np.asarray(q) - ref + np.pi) % (2 * np.pi) - np.pi
ql, q_pre = np.array(kp["lift_up"]["joints"][:6]), np.array(kp["lin_pre_insert"]["joints"][:6])
ret, q = [], ql.copy()
for k in range(1, N_RETREAT + 1):
    f = k / N_RETREAT; Tk = Tl.copy(); Tk[:3, 3] = Tl[:3, 3] * (1 - f) + W1[:3, 3] * f
    q, ek = ik(Tk, q); assert ek < 0.1, (k, ek); ret.append((Tk, q.copy()))
c1 = wrap_to(ret[0][1], ql + np.radians([0, 0, 0, -130, 0, 130])); c2 = wrap_to(ret[1][1], c1)
q1 = wrap_to(ret[-1][1], c2)
assert q1[4] < 0, f"W1 not on the J5 < 0 branch ({np.degrees(q1)})"
sl = Slerp([0, 1], Rot.from_matrix([Tl[:3, :3], Tpre[:3, :3]]))
steps, q = [], q1
for k in range(1, N_REORIENT + 1):
    f = k / N_REORIENT
    Tk = np.eye(4); Tk[:3, :3] = sl([f]).as_matrix()[0]; Tk[:3, 3] = np.array((X, 70 - 30 * f, 350)) / 1000
    q, ek = ik(Tk, q); assert ek < 0.1, (k, ek); q = wrap_to(q, steps[-1][1] if steps else q1); steps.append((Tk, q))
W2, q2 = steps[-1]
V = mk(Tpre, (620, 37, 317)); qv, _ = ik(V, q2); qv = wrap_to(qv, q2)
br = np.degrees(np.abs(q2 - q_pre)[3:]).max()   # wrist joints only (W2 sits at another position)
assert br < 30 and q2[4] < 0, f"W2 not on lin_pre_insert's wrist branch (max wrist joint diff {br:.1f} deg, J5 {np.degrees(q2[4]):.1f})"
Th = tcp((ql + c1) / 2)
names = ["side_w0a_wrist_trade", "side_w0b_wrist_trade", "side_w0c_wrist_trade", "side_w1_retreat"] + \
        [f"side_w1{chr(96 + k)}_reorient" for k in range(1, N_REORIENT)] + ["side_w2_reorient", "side_v_above_pre_insert"]
qs = [(ql + c1) / 2, c1, c2, q1] + [q for _, q in steps] + [qv]
Ts = [Th, ret[0][0], ret[1][0], W1] + [T for T, _ in steps] + [V]
def rot_deg(Ra, Rb): return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))
chain = [("lift_up", np.array(kp["lift_up"]["joints"][:6]))] + list(zip(names, qs)) + [("lin_pre_insert", q_pre)]
print("---- new vias: per segment max joint turn (which joint), tool rotation swept, TCP x max / z min")
worst, j6_travel = 0.0, 0.0
for (a, qa), (b, qb) in zip(chain, chain[1:]):
    dq = np.degrees(qb - qa); j = int(np.abs(dq).argmax()); cum, Rp = 0.0, tcp(qa)[:3, :3]
    for t in np.linspace(0, 1, 61)[1:]:
        Rn = tcp(qa + (qb - qa) * t)[:3, :3]; cum += rot_deg(Rp, Rn); Rp = Rn
    P = path2(qa, qb); worst = max(worst, abs(dq[j])); j6_travel += abs(dq[5])
    print(f"   {a:24s} -> {b:24s} max {abs(dq[j]):6.1f} deg J{j + 1}  dq {np.round(dq, 1)}  tool {cum:5.1f} deg  x max {P[:, 0].max():.0f} z min {P[:, 2].min():.0f}")
print(f"   worst segment {worst:.1f} deg (limit {MAX_SEG_DEG}), J6 travel lift_up -> lin_pre_insert {j6_travel:.1f} deg (net {np.degrees(q_pre[5] - kp['lift_up']['joints'][5]):+.1f})")
assert worst <= MAX_SEG_DEG, worst
out = {"note": "side approach to port 2 (Port A), owner BB 2026-12-12 ~22:30: retreat from lift_up, reorient the wrist in free space at x 450 mm, "
        "go above lin_pre_insert, then a vertical move_l down to lin_pre_insert; replaces lift_up -> align_j6 -> lin_pre_insert, whose joint path "
        "swings the gripper tip to x 790 mm over the NIC bracket (collision, pedal STOP 22:20:41). Joints from a numeric IK on the sim-world FK "
        "(code/sim/world, URDF + tcp_offset 0.174 m; FK vs controller 1-11 mm at the key poses). 2026-12-13 (KIT-ADR-004 am.7, cable wind): "
        "the old W1 -> W2 reorient was one segment with J6 +218.8 / J4 -152.3 deg (wrist branch flip, tool swept 159 deg); now the whole path "
        "stays on lin_pre_insert's J5 < 0 branch, the J4 / J6 counter-turn is spent next to lift_up where J5 ~ 0 (gripper turns ~1 deg per "
        f"segment), the reorient is {N_REORIENT} slerped steps; every joint turns <= {MAX_SEG_DEG:.0f} deg per segment, the tool sweeps ~97 deg "
        "for a net 93 deg. J4 -146.3 / J6 +213.5 deg totals are fixed by the taught joints of lift_up and lin_pre_insert. Previous file: "
        "side_approach.prev.json.",
       "via": [{"name": n, "joints": list(map(float, q)), "tcp_fk_mm": list(map(float, np.round(T[:3, 3] * 1000, 1)))} for n, q, T in zip(names, qs, Ts)],
       "then": {"vertical_move_l_to": "lin_pre_insert", "speed_m_s": 0.01, "continue": "replay.py --from-pose lin_pre_insert"}}
for prog in ("pullplace-reference", "pullplace-reference-j6short"):
    json.dump(out, open(R + f"programs/{prog}/side_approach.json", "w"), indent=1)
print("written")
