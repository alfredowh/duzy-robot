"""Send test messages to the Isaac twin (code/twin/isaac_twin.py) on UDP 127.0.0.1:5570. No robot, no cell.

    python3 code/twin/send_test_pose.py                 # leader: home -> 3 test poses, 3 s each, plus gripper
    python3 code/twin/send_test_pose.py --ghost         # also stream a ghost pose (separate datagrams)
    python3 code/twin/send_test_pose.py --object /World/Station/Baseplate/ParkedSC=0.066,-0.103,0.085   # 5 cm above its holder
    python3 code/twin/send_test_pose.py --pose 0.36,-0.50,-1.28,3.14,0.77,0.01 --width 0.06

Joint order joint1..joint6 (= URDF J1..J6), radians. Gripper: jaw opening in metres.
"""

import argparse
import json
import socket
import time

HOME = [0.3618, -0.5049, -1.2774, 3.1416, 0.7727, 0.0127]  # the scene's authored start pose
POSES = [
    ("home", HOME, 0.044),
    ("j1 +0.5", [0.8618, -0.5049, -1.2774, 3.1416, 0.7727, 0.0127], 0.080),
    ("j2/j3 reach", [0.3618, -0.2049, -1.0774, 3.1416, 0.9727, 0.0127], 0.020),
    ("j1 -0.4, j6 +1", [-0.0382, -0.5049, -1.2774, 3.1416, 0.7727, 1.0127], 0.060),
]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--addr", default="127.0.0.1:5570")
ap.add_argument("--pose", help="one leader pose: 6 comma-separated radians")
ap.add_argument("--width", type=float, default=None, help="gripper opening for --pose (m)")
ap.add_argument("--hold", type=float, default=3.0, help="seconds per test pose")
ap.add_argument("--rate", type=float, default=30.0, help="messages per second (like a live stream)")
ap.add_argument("--ghost", action="store_true", help="also send a ghost pose that lags the leader by one pose")
ap.add_argument("--object", action="append", default=[], metavar="PATH=x,y,z[,qx,qy,qz,qw]",
                help="teleport a prim (world frame, metres) once at the start")
args = ap.parse_args()
host, port = args.addr.rsplit(":", 1)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def send(msg):
    msg["t"] = time.time()
    sock.sendto(json.dumps(msg).encode(), (host, int(port)))


if args.object:
    objs = {}
    for o in args.object:
        path, vals = o.split("=", 1)
        v = [float(x) for x in vals.split(",")]
        objs[path] = v if len(v) == 7 else v[:3] + [0.0, 0.0, 0.0, 1.0]
    send({"objects": objs})
    print("sent objects", objs)

plan = [("cli", [float(x) for x in args.pose.split(",")], args.width)] if args.pose else POSES
prev = plan[0][1]
for name, q, w in plan:
    print(f"leader -> {name}: {q} gripper {w}")
    end = time.time() + args.hold
    while time.time() < end:
        send({"leader": q, "gripper": w})  # what SimCell sends
        if args.ghost:
            send({"ghost": prev})  # a separate streamer; fields are merged per field in the twin
        time.sleep(1.0 / args.rate)
    prev = q
print("done")
