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
W2 = mk(Tpre, (X, 40, 350)); q2, _ = ik(W2, kp["lin_pre_insert"]["joints"])
V = mk(Tpre, (620, 37, 317)); qv, _ = ik(V, kp["lin_pre_insert"]["joints"])
out = {"note": "side approach to port 2 (Port A), owner BB 2026-12-12 ~22:30: retreat from lift_up, reorient the wrist in free space at x 450 mm, "
        "go above lin_pre_insert, then a vertical move_l down to lin_pre_insert; replaces lift_up -> align_j6 -> lin_pre_insert, whose joint path "
        "swings the gripper tip to x 790 mm over the NIC bracket (collision, pedal STOP 22:20:41). Joints from a numeric IK on the sim-world FK "
        "(code/sim/world, URDF + tcp_offset 0.174 m; FK vs controller 1-11 mm at the key poses); swept TCP x <= 629 mm on every joint segment.",
       "via": [{"name": "side_w1_retreat", "joints": list(map(float, q1)), "tcp_fk_mm": list(np.round(W1[:3,3]*1000,1))},
               {"name": "side_w2_reorient", "joints": list(map(float, q2)), "tcp_fk_mm": list(np.round(W2[:3,3]*1000,1))},
               {"name": "side_v_above_pre_insert", "joints": list(map(float, qv)), "tcp_fk_mm": list(np.round(V[:3,3]*1000,1))}],
       "then": {"vertical_move_l_to": "lin_pre_insert", "speed_m_s": 0.01, "continue": "replay.py --from-pose lin_pre_insert"}}
json.dump(out, open(R + "programs/pullplace-reference/side_approach.json", "w"), indent=1)
print("written")
