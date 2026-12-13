#!/usr/bin/env python3
"""Touch up a taught program step by step (KIT-ADR-004 am.3, pass 2): the arm drives to each recorded key pose, the owner corrects it
in freedrive and the pose is overwritten or kept; gripper events run as recorded or with a new width/force. Output = a new run folder in
the teach format (key_poses.json + trajectory.json + frames/ + code/ + manifest), so replay.py and teach_report.py read it.

    set -a; . $CELL_ENV_FILE; set +a
    ~/venvs/cell/bin/python teach_touchup.py <source teach run> --name pullplace2

Commands (one per line) at a POSE step:
  m            move to the recorded pose (freedrive off first; move_j 0.2 rad/s, or move_l 0.02 m/s for insert, pull_out, lin_*
               unless |J5| < 10 deg at the target: wrist singularity, then move_j)
  j            move_j to the recorded joints (always joint space)
  r            recover() after an error stop
  f            freedrive on (hold the arm) - correct the pose by hand
  n            overwrite: store the CURRENT pose under this name, go to the next step
  k            keep: store the recorded pose unchanged, go to the next step
  a <name>     add a new pose at the current position (before this step), stay on this step
  x            drop this pose, go to the next step
At a GRIPPER step:  m  run it as recorded | k keep it without running | g <mm> [N]  run gripper_move with this width/force | o | c | x drop
Always: s status, q finish (freedrive off, files written). Someone at the E-stop for every motion.
"""
from __future__ import annotations

import argparse, json, math, os, pathlib, sys, threading, time

import run_record
from run_record import iso_ms
from joint_jog_log import REPO, DEFAULT_RUNS_MD, write_json, deg
from teach_record import Sampler, next_run_dir, append_runs_line, DEFAULT_RUNS_DIR, NAME_RE

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "vision"))  # code/vision, appended (no shadowing)
import board_ref  # noqa: E402  (KIT-ADR-012 am.: the board-reference gate before any motion)

SPEED_J = 0.2
SPEED_L = 0.02
TOOL = "teach_touchup.py"


WRIST_SING_DEG = 10.0  # |J5| below this: wrist singularity, move_l spins J4/J6 to their limits (seen 2026-12-12, J6 hit 360 deg)


def is_lin(name, joints=None):
    lin = name in ("insert", "pull_out") or name.startswith("lin_")
    if lin and joints is not None and abs(math.degrees(joints[4])) < WRIST_SING_DEG:
        return False
    return lin


class Touchup:
    def __init__(self, cell, src_items, sampler, grabber, log=print):
        self.cell, self.src, self.sampler, self.grabber, self.log = cell, src_items, sampler, grabber, log
        self.out, self.i, self.free = [], 0, False

    def freedrive(self, on):
        if self.free != on:
            self.log(f"freedrive {'on' if on else 'off'}: {self.cell.freedrive(on)}")
            self.free = on

    def here(self):
        s = self.cell.state()
        return s

    def store_pose(self, name, joints, tcp, how):
        t = self.sampler.now()
        item = {"kind": "pose", "name": name, "t_s": t, "t_wall": self.sampler.wall0 + t, "wall_iso": iso_ms(self.sampler.wall0 + t),
                "joints": list(joints), "tcp_pose": list(tcp), "touchup": how}
        if self.grabber:
            item["frame_seq"] = self.grabber.request(name)["seq"]
        self.out.append(item)
        self.log(f"stored pose {name} ({how}): tcp mm {[round(v * 1000, 1) for v in tcp[:3]]}")

    def step(self):
        return self.src[self.i] if self.i < len(self.src) else None

    def prompt(self):
        st = self.step()
        if st is None:
            return "end of program: q to finish"
        if st["kind"] == "pose":
            return f"step {self.i + 1}/{len(self.src)} POSE {st['name']} ({'move_l' if is_lin(st['name'], st['joints']) else 'move_j'}): m j f n k a <name> x r"
        return f"step {self.i + 1}/{len(self.src)} GRIPPER {st['op']} (asked width {st.get('asked_width_m')} force {st.get('asked_force_n')}): m g o c x"

    def gripper(self, op, width=None, force=None, src=None):
        self.freedrive(False) if False else None  # a gripper command may end freedrive by itself; state is re-read below
        t = self.sampler.now()
        if op == "open":
            r = self.cell.gripper_open()
        elif op == "close":
            r = self.cell.gripper_close()
        else:
            r = self.cell.gripper_move(width, force)
        g = self.cell.gripper_state()
        ev = {"kind": "gripper", "op": op, "asked_width_m": width, "asked_force_n": force, "t_s": t, "t_wall": self.sampler.wall0 + t,
              "wall_iso": iso_ms(self.sampler.wall0 + t), "reply": r, "measured_width_m": g.get("width"), "grip_detected": g.get("grip_detected")}
        if self.grabber:
            ev["frame_seq"] = self.grabber.request("grip_" + op)["seq"]
        self.out.append(ev)
        mode = self.cell.state().get("mode")
        self.free = mode == "freedrive"
        self.log(f"gripper {op}: {r}; measured {g.get('width')}, grip_detected {g.get('grip_detected')}; mode now {mode}")

    def handle(self, line):
        parts = line.strip().split()
        if not parts:
            return True
        w, st = parts[0], self.step()
        if w == "q":
            return False
        if w == "s":
            s = self.here()
            self.log(f"mode {s.get('mode')} joints deg {[round(v, 1) for v in deg(s['position'])]} tcp mm {[round(v * 1000, 1) for v in s['tcp_pose'][:3]]}")
            return True
        if w == "r":
            self.log(f"recover: {self.cell.recover()}")
            self.free = False
            return True
        if st is None:
            self.log("end of program: q to finish")
            return True
        if st["kind"] == "pose":
            if w in ("m", "j"):
                self.freedrive(False)
                if w == "m" and is_lin(st["name"], st["joints"]):
                    self.log(f"move_l -> {st['name']}: {self.cell.move_l(st['tcp_pose'], speed=SPEED_L)}")
                else:
                    self.log(f"move_j -> {st['name']}: {self.cell.move_j(st['joints'], speed=SPEED_J)}")
            elif w == "f":
                self.freedrive(True)
            elif w == "n":
                s = self.here()
                self.store_pose(st["name"], s["position"], s["tcp_pose"], "overwritten")
                self.i += 1
            elif w == "k":
                self.store_pose(st["name"], st["joints"], st["tcp_pose"], "kept")
                self.i += 1
            elif w == "a" and len(parts) == 2 and NAME_RE.match(parts[1]):
                s = self.here()
                self.store_pose(parts[1], s["position"], s["tcp_pose"], "added")
            elif w == "x":
                self.log(f"dropped pose {st['name']}")
                self.i += 1
            else:
                self.log("pose step: m f n k a <name> x s q")
        else:
            if w == "m":
                self.gripper(st["op"], st.get("asked_width_m"), st.get("asked_force_n"))
                self.i += 1
            elif w == "g" and len(parts) in (2, 3):
                self.gripper("move", float(parts[1]) / 1000.0, float(parts[2]) if len(parts) == 3 else 20.0)
                self.i += 1
            elif w in ("o", "c"):
                self.gripper("open" if w == "o" else "close")
                self.i += 1
            elif w == "k":  # keep the recorded event without running it (skipping ahead to a later step)
                ev = dict(st); ev["touchup"] = "kept, not run"; ev.pop("frame_seq", None)
                self.out.append(ev)
                self.log(f"kept gripper {st['op']} (not run)")
                self.i += 1
            elif w == "x":
                self.log(f"dropped gripper {st['op']}")
                self.i += 1
            else:
                self.log("gripper step: m g <mm> [N] o c x s q")
        return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Touch up a taught program pose by pose (freedrive corrections). Token: env CELL_TOKEN.")
    ap.add_argument("source")
    ap.add_argument("--name", required=True)
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--runs-md", default=str(REPO / DEFAULT_RUNS_MD))
    args = ap.parse_args(argv)
    token = os.environ.get("CELL_TOKEN")
    if not token:
        print("set CELL_TOKEN first"); return 2
    src = pathlib.Path(args.source)
    src_items = json.loads((src / "key_poses.json").read_text())["items"]
    ok_board, board_info = board_ref.check_program_board(src)  # the touch-up drives to every recorded pose: same board as the world's
    if not ok_board:
        print(f"REFUSED before any motion: {board_info['reason']}"); return 4
    from cell_api import Cell
    cell = Cell(args.host, token, port=args.port, timeout_s=30.0)
    state = cell.state()
    if state.get("mode") not in ("ready", "freedrive"):
        print(f"mode {state.get('mode')}: not ready, nothing started"); return 3
    run_dir = next_run_dir(REPO / DEFAULT_RUNS_DIR, "touchup", args.name)
    run_dir.mkdir(parents=True)
    start_iso = iso_ms(time.time())
    sampler = Sampler(cell, run_dir / "trajectory.csv", len(state["position"]))
    sampler.start()
    grabber = run_record.FrameGrabber(cell, run_dir, sampler.t0)
    tu = Touchup(cell, src_items, sampler, grabber)
    tu.free = state.get("mode") == "freedrive"
    grabber.request("start")
    print(f"source {src.name}: {len(src_items)} steps; run {run_dir.name}")
    rc, err = 0, None
    try:
        while True:
            try:
                line = input(tu.prompt() + "\ntouchup> ")
            except EOFError:
                break
            try:
                if not tu.handle(line):
                    break
            except KeyboardInterrupt:
                raise
            except Exception as e:  # a command failed (network, refused move): report and stay
                print(f"command failed: {type(e).__name__}: {e}")
    except KeyboardInterrupt:
        rc, err = 130, "Ctrl-C"
    finally:
        try:
            print(f"freedrive off: {cell.freedrive(False)}")
        except Exception as e:
            print(f"FREEDRIVE OFF FAILED: {e} -- hold the arm / E-stop")
            rc = rc or 1
        grabber.request("end")
        sampler.stop()
        grabber.close()
        code = run_record.copy_code(run_dir, files=list(run_record.CODE_FILES) + ["teach_touchup.py"])
        meta = {"run_id": run_dir.name, "tool": TOOL, "source": str(src), "start_iso": start_iso, "end_iso": iso_ms(time.time()),
                "operator": run_record.operator(), "code_sha": code["git_sha"], "code_dirty": code["dirty"], "n_samples": len(sampler.samples),
                "rate_hz": sampler.rate_hz(), "result": "ok" if not err else f"ABORTED: {err}",
                "units": "position rad, tcp_pose m + quaternion, gripper m; t_s monotonic s since the run start"}
        write_json(run_dir / "trajectory.json", {"meta": meta, "samples": sampler.samples})
        write_json(run_dir / "key_poses.json", {"run_id": run_dir.name, "source": str(src), "items": tu.out, "frames": grabber.sets})
        how = [f"{i['name']}:{i['touchup']}" for i in tu.out if i["kind"] == "pose"]
        (run_dir / "README.md").write_text(f"# {run_dir.name}\n\nTouch-up of {src.name} (KIT-ADR-004 am.3, pass 2): the arm drove to each key pose, "
                                           f"the owner corrected it in freedrive.\n\n- Command: `{' '.join(sys.argv)}`\n- Start/end: {meta['start_iso']} / {meta['end_iso']}\n"
                                           f"- Code sha {code['git_sha']} dirty {code['dirty']}\n- Poses: {', '.join(how)}\n- Result: {meta['result']}\n")
        append_runs_line(args.runs_md, run_dir.name, f"touchup of {src.name}: {len(how)} poses", meta["result"], code["git_sha"][:7], run_dir, tool=TOOL)
        run_record.write_manifest(run_dir)
        print(f"saved: {run_dir}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
