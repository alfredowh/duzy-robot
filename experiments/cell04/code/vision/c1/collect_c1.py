#!/usr/bin/env python3
"""Self-labelled dataset for the C1 offset regressor (KIT-ADR-008 items 2-3, KIT-ADR-010).

At a look pose of a taught program (default: approach1 = stage grasp, lin_at_port2 = stage pre_insert of programs/pullplace-reference, found
through stages.json) the arm is moved by a KNOWN random offset from the taught tcp_pose, cam2 (and cam1) are grabbed, and the label is the
tool-frame move that brings the arm back (geometry.correction of the MEASURED pose after the move; the commanded value is stored too). Then the
arm returns to the taught pose. No manual labelling.

    ~/venvs/cell/bin/python code/vision/c1/collect_c1.py [--pose approach1 --pose lin_at_port2] [--samples 150] [--seed S]      # DRY RUN: prints targets
    export CELL_TOKEN=...; ~/venvs/cell/bin/python code/vision/c1/collect_c1.py --live [--yes] [--goto-pose]

Offsets (tool frame of the taught pose): +-xy mm, +-z mm, +-yaw deg, uniform; the arguments are clamped to HARD_MAX (8 mm, 8 deg).
move_l at <= 0.01 m/s (clamped), wait moving == False + settle 0.3 s, grab state_before / cam2 / cam1 / state_after, return to the taught pose
between samples (move_l, same speed). The arm must already stand within 3 mm / 3 deg of the taught pose, else the run refuses; --goto-pose moves it
there first with move_j at --joint-speed (default 0.15 rad/s, the replay.py speed) after the "go". One pose per dataset folder:
local-only/datasets/c1-<pose>-<stamp>/ of the MAIN checkout: images/NNNN_cam2.jpg + NNNN_cam1.jpg, labels.jsonl (one line per sample, flushed), meta.json.
Motion lock local-only/vision/motion.lock (same file and format as auto_run.py). Ctrl-C / any error: stop(), lock removed. Someone at the E-stop.
Token only from CELL_TOKEN. Nothing is called on the cell without --live.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import random
import signal
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
TASK = HERE.parents[2]
sys.path.insert(0, str(VISION))
sys.path.insert(0, str(HERE))

import geometry as geo  # noqa: E402
import guard  # noqa: E402  (KIT-ADR-012)
from servo import goals, jacobian  # noqa: E402

HARD_MAX_MM, HARD_MAX_DEG = 8.0, 8.0
SPEED_CAP_M_S = 0.01
START_TOL_MM, START_TOL_DEG = 3.0, 3.0
DEFAULT_PROGRAM = "programs/pullplace-reference"
DEFAULT_POSES = ("approach1", "lin_at_port2")
LOCK_NAME = "motion.lock"
STAGES = ("grasp", "pre_insert")


# ----- pure helpers
def clamp_bounds(xy_mm, z_mm, yaw_deg):
    """(bounds dict, list of warnings): every bound is clamped to HARD_MAX"""
    warns = []
    out = {}
    for k, v, cap in (("xy_mm", xy_mm, HARD_MAX_MM), ("z_mm", z_mm, HARD_MAX_MM), ("yaw_deg", yaw_deg, HARD_MAX_DEG)):
        v = abs(float(v))
        if v > cap:
            warns.append(f"--{k.replace('_', '-')} {v} clamped to the hard max {cap}")
            v = cap
        out[k] = v
    return out, warns


def sample_offset(rng, b):
    return {"dx_mm": rng.uniform(-b["xy_mm"], b["xy_mm"]), "dy_mm": rng.uniform(-b["xy_mm"], b["xy_mm"]),
            "dz_mm": rng.uniform(-b["z_mm"], b["z_mm"]), "dyaw_deg": rng.uniform(-b["yaw_deg"], b["yaw_deg"])}


def plan(taught, n, seed, bounds):
    """list of dict(i, offset, target) - deterministic for a seed"""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        o = sample_offset(rng, bounds)
        out.append({"i": i, "offset": o, "target": geo.displace(taught, o)})
    return out


def check_target(taught, target):
    """raises when a target is further from the taught pose than the hard max allows (a belt-and-braces check on the pose actually sent)"""
    t, a = geo.distance(taught, target)
    lim_t = (HARD_MAX_MM ** 2 * 2 + HARD_MAX_MM ** 2) ** 0.5 + 1e-6
    if t > lim_t or a > HARD_MAX_DEG + 1e-6:
        raise ValueError(f"target {t:.2f} mm / {a:.2f} deg from the taught pose exceeds the hard max")


def stage_of(program_dir, pose, forced=None):
    if forced:
        return forced
    for stage, name in goals.stage_map(str(program_dir)).items():
        if name == pose and stage in STAGES:
            return stage
    raise SystemExit(f"pose {pose!r} is not the grasp or pre_insert look pose of {program_dir}; give --stage")


def resolve_program(p):
    pp = pathlib.Path(p)
    if not pp.is_absolute():
        pp = (pathlib.Path.cwd() / pp) if (pathlib.Path.cwd() / pp / "key_poses.json").is_file() else (TASK / pp)
    if not (pp / "key_poses.json").is_file():
        raise SystemExit(f"{p}: no key_poses.json")
    return pp.resolve()


def datasets_root():
    return jacobian.local_only_root() / "datasets"


def new_dataset_dir(pose, root=None, now=None):
    stamp = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
    return pathlib.Path(root or datasets_root()) / f"c1-{pose}-{stamp}"


# ----- lock (same file and format as auto_run.py)
def lock_path():
    return jacobian.local_only_root() / "vision" / LOCK_NAME


def take_lock(program, path=None):
    p = pathlib.Path(path) if path else lock_path()
    if p.is_file():
        try:
            pid = json.loads(p.read_text()).get("pid")
            os.kill(int(pid), 0)
            raise RuntimeError(f"motion lock held by pid {pid}: {p.read_text().strip()}")
        except (ProcessLookupError, ValueError, json.JSONDecodeError, TypeError):
            pass  # stale
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"pid": os.getpid(), "program": program, "since": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
    return p


def drop_lock(path=None):
    try:
        p = pathlib.Path(path) if path else lock_path()
        if p.is_file() and json.loads(p.read_text()).get("pid") == os.getpid():
            p.unlink()
    except (OSError, ValueError):
        pass


# ----- cell side
def wait_still(cell, settle_s=0.3, sleep=time.sleep, poll_s=0.1, timeout_s=60.0, now=time.monotonic):
    """wait for moving == False, then settle; returns the last state"""
    t0 = now()
    while True:
        st = cell.state()
        if not st.get("moving"):
            break
        if now() - t0 > timeout_s:
            raise TimeoutError("the arm is still moving")
        sleep(poll_s)
    sleep(settle_s)
    return st


def grab(cell, settle_s=0.3, sleep=time.sleep):
    """state_before, cam2, cam1, state_after after the arm stopped; images are the cell's JPEG bytes (no re-encoding)"""
    wait_still(cell, settle_s, sleep)
    before = cell.state()
    cam2 = cell.image("cam2")
    cam1 = cell.image("cam1")
    after = cell.state()
    return {"state_before": before, "cam2": cam2, "cam1": cam1, "state_after": after}


def keep(st):
    return {k: st.get(k) for k in ("tcp_pose", "position", "target_position", "current", "mode", "moving")}


class Collector:
    def __init__(self, cell, taught, pose, stage, out, speed, settle_s=0.3, log=print, sleep=time.sleep, guard_report=None):
        self.guard_report = guard_report
        self.cell, self.taught, self.pose, self.stage = cell, [float(v) for v in taught], pose, stage
        self.out, self.speed, self.settle_s, self.log, self.sleep = pathlib.Path(out), min(float(speed), SPEED_CAP_M_S), settle_s, log, sleep
        (self.out / "images").mkdir(parents=True, exist_ok=True)

    def at_taught(self):
        st = self.cell.state()
        t, a = geo.distance(st["tcp_pose"], self.taught)
        return t, a

    def check_start(self):
        t, a = self.at_taught()
        if t > START_TOL_MM or a > START_TOL_DEG:
            raise RuntimeError(f"the arm is {t:.1f} mm / {a:.1f} deg from the taught pose {self.pose} (limit {START_TOL_MM} / {START_TOL_DEG}); "
                               f"move it there (replay stage) or use --goto-pose")

    def return_home(self):
        res = guard.guarded_move_l(self.cell, self.taught, self.speed, None, "look", log=self.log, report_path=self.guard_report,
                                   source="collect_c1.return_home")
        if not res.ok:
            raise RuntimeError("guard reject on the return to the taught pose: " + "; ".join(res.reasons))
        wait_still(self.cell, self.settle_s, self.sleep)

    def one(self, item):
        i, off, target = item["i"], item["offset"], item["target"]
        check_target(self.taught, target)
        res = guard.guarded_move_l(self.cell, target, self.speed, self.taught, "offset", log=self.log, report_path=self.guard_report,
                                   source="collect_c1.sample")
        if not res.ok:
            raise RuntimeError("guard reject on a sample target: " + "; ".join(res.reasons))
        g = grab(self.cell, self.settle_s, self.sleep)
        cur = g["state_after"]["tcp_pose"]
        lab = geo.correction(cur, self.taught)
        cmd = geo.correction(target, self.taught)  # what the label would be if the arm had landed exactly on the target
        drift_mm = geo.distance(g["state_before"]["tcp_pose"], g["state_after"]["tcp_pose"])[0]
        c2, c1 = f"images/{i:04d}_cam2.jpg", f"images/{i:04d}_cam1.jpg"
        (self.out / c2).write_bytes(g["cam2"])
        (self.out / c1).write_bytes(g["cam1"])
        row = {"i": i, "t": datetime.datetime.now().isoformat(timespec="milliseconds"), "pose": self.pose, "stage": self.stage,
               "cam2": c2, "cam1": c1, "offset_cmd": off, "target_tcp": target,
               "label": {k: lab[k] for k in geo.KEYS}, "label_from_cmd": {k: cmd[k] for k in geo.KEYS}, "tilt_deg": lab["tilt_deg"],
               "drift_mm_during_grab": drift_mm, "state_before": keep(g["state_before"]), "state_after": keep(g["state_after"])}
        with open(self.out / "labels.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        self.return_home()
        return row

    def run(self, items):
        self.check_start()
        rows = []
        for item in items:
            row = self.one(item)
            rows.append(row)
            lb = row["label"]
            self.log(f"  sample {item['i'] + 1}/{len(items)}: offset ({item['offset']['dx_mm']:+.1f}, {item['offset']['dy_mm']:+.1f}, {item['offset']['dz_mm']:+.1f}) mm "
                     f"{item['offset']['dyaw_deg']:+.1f} deg -> label ({lb['dx_mm']:+.2f}, {lb['dy_mm']:+.2f}, {lb['dz_mm']:+.2f}) mm {lb['dyaw_deg']:+.2f} deg")
        return rows


def connect(a):
    sys.path.insert(0, str(TASK / "code" / "cell" / "forgisx-cell-api"))
    from cell_api import Cell
    token = os.environ.get("CELL_TOKEN")
    if not token:
        raise SystemExit("set CELL_TOKEN first (export CELL_TOKEN=...)")
    return Cell(os.environ.get("CELL_HOST", a.host), token, port=a.port, timeout_s=10.0)


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Self-labelled C1 dataset at a look pose. Dry run unless --live. Token: env CELL_TOKEN.")
    ap.add_argument("--program", default=DEFAULT_PROGRAM)
    ap.add_argument("--pose", action="append", help="look pose name (repeatable); default approach1 and lin_at_port2")
    ap.add_argument("--stage", default=None, help="stage id when the pose is not the program's grasp / pre_insert pose")
    ap.add_argument("--samples", type=int, default=150, help="per pose")
    ap.add_argument("--xy-mm", type=float, default=6.0)
    ap.add_argument("--z-mm", type=float, default=3.0)
    ap.add_argument("--yaw-deg", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=SPEED_CAP_M_S, help="move_l m/s, capped at 0.01")
    ap.add_argument("--settle", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--live", action="store_true", help="the arm MOVES (without it nothing is called on the cell)")
    ap.add_argument("--yes", action="store_true", help='skip the single "go" confirmation')
    ap.add_argument("--goto-pose", action="store_true", help="move_j to the pose joints first (joint speed --joint-speed)")
    ap.add_argument("--joint-speed", type=float, default=0.15)
    ap.add_argument("--out-root", default=None, help="datasets folder (default local-only/datasets of the main checkout)")
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    return ap.parse_args(argv)


def main(argv=None, ask=input, cell_factory=None, sleep=time.sleep):
    a = parse(argv)
    if a.samples < 1:
        print("--samples must be >= 1")
        return 2
    bounds, warns = clamp_bounds(a.xy_mm, a.z_mm, a.yaw_deg)
    for w in warns:
        print("WARNING:", w)
    speed = min(a.speed, SPEED_CAP_M_S)
    if a.speed > SPEED_CAP_M_S:
        print(f"WARNING: --speed {a.speed} clamped to {SPEED_CAP_M_S} m/s")
    pdir = resolve_program(a.program)
    kp = goals.load_key_poses(str(pdir))
    poses = a.pose or list(DEFAULT_POSES)
    seed = a.seed if a.seed is not None else random.SystemRandom().randrange(1 << 30)
    plans = []
    for k, pose in enumerate(poses):
        item = goals.pose_item(kp, pose)
        taught = item["tcp_pose"]
        stage = stage_of(pdir, pose, a.stage)
        plans.append({"pose": pose, "stage": stage, "taught": taught, "joints": item["joints"],
                      "items": plan(taught, a.samples, seed + k, bounds)})
    print(f"collect_c1: {len(poses)} pose(s) {poses}, {a.samples} sample(s) each, bounds {bounds}, seed {seed}, speed {speed} m/s, "
          f"{'LIVE: the arm will MOVE, someone at the E-stop' if a.live else 'DRY RUN (no cell call)'}")
    if not a.live:
        for p in plans:
            print(f"-- {p['pose']} (stage {p['stage']}), taught tcp {[round(v, 4) for v in p['taught']]}")
            for it in p["items"][:min(len(p["items"]), 8)]:
                o = it["offset"]
                print(f"   #{it['i']:03d} offset ({o['dx_mm']:+.1f}, {o['dy_mm']:+.1f}, {o['dz_mm']:+.1f}) mm {o['dyaw_deg']:+.1f} deg -> target {[round(v, 4) for v in it['target']]}")
            if len(p["items"]) > 8:
                print(f"   ... {len(p['items']) - 8} more")
        print("dry run: nothing was called on the cell, no files written")
        return 0
    for p in plans:  # KIT-ADR-012: the taught pose itself (return target, --goto-pose target) must lie in the workspace box
        res = guard.check_target(p["taught"], None, "look")
        if not res.ok:
            guard.report_reject(res, "look", f"collect_c1.taught {p['pose']}")
            print(f"the taught pose {p['pose']} is outside the workspace box: nothing was moved")
            return 4
    import board_ref  # KIT-ADR-012 am. (team, 2026-12-13): the program's board must be the world's, before any motion
    ok_board, board_info = board_ref.check_program_board(pdir)
    if not ok_board:
        print(f"REFUSED before any motion: {board_info['reason']}")
        return 4
    cell = cell_factory(a) if cell_factory else connect(a)
    st = cell.state()
    if st.get("mode") != "ready":
        print(f"the cell is not ready (mode {st.get('mode')}): recover() first. Nothing was moved.")
        return 3
    if not a.yes and ask('Someone at the E-stop, nothing in the way of the arm at the look pose(s)? Type "go" to start: ').strip().lower() != "go":
        print("not confirmed: nothing was moved")
        return 3
    for sig in (signal.SIGTERM,):
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    lock = None
    rc = 0
    try:
        lock = take_lock("collect_c1 " + "+".join(poses))
        for k, p in enumerate(plans):
            if k > 0 and not a.goto_pose:
                ask(f"Move the arm to the look pose {p['pose']} (e.g. one replay stage), then press Enter: ")
            if a.goto_pose:
                print(f"move_j to {p['pose']} joints at {a.joint_speed} rad/s")
                cell.move_j(p["joints"], a.joint_speed)
                wait_still(cell, a.settle, sleep)
            out = new_dataset_dir(p["pose"], a.out_root)
            col = Collector(cell, p["taught"], p["pose"], p["stage"], out, speed, a.settle, print, sleep)
            meta = {"kind": "c1-offset", "version": 1, "program": str(pdir), "pose": p["pose"], "stage": p["stage"], "taught_tcp": p["taught"],
                    "bounds": bounds, "hard_max": {"mm": HARD_MAX_MM, "deg": HARD_MAX_DEG}, "speed_m_s": speed, "settle_s": a.settle, "seed": seed + k,
                    "samples_planned": a.samples, "label": "tool-frame move (dx_mm, dy_mm, dz_mm, dyaw_deg) that brings the arm back to the taught pose",
                    "started": datetime.datetime.now().isoformat(timespec="seconds"), "cam2_mask_bottom_frac": 0.5}
            (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
            print(f"=== {p['pose']} -> {out}")
            try:
                rows = col.run(p["items"])
            finally:
                meta["samples_done"] = len((out / "labels.jsonl").read_text().splitlines()) if (out / "labels.jsonl").is_file() else 0
                meta["ended"] = datetime.datetime.now().isoformat(timespec="seconds")
                (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
            print(f"{len(rows)} samples in {out}")
    except KeyboardInterrupt:
        print("Ctrl-C: stopping")
        rc = 130
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        rc = 1
    finally:
        if rc:
            try:
                cell.stop()
            except Exception:
                pass
        drop_lock()
    return rc


if __name__ == "__main__":
    sys.exit(main())
