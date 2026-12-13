"""Run full cable-off servo trials with paired approach errors on two board poses."""
import argparse
import os
from relative_servo import checkpoint_kind
from pathlib import Path
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent


def cases(seed, pairs):
    rng = random.Random(seed)
    zero = (0,0,0)
    step = (3,-2,2)
    yield "nominal", zero, zero
    yield "step", zero, step
    yield "shifted", (12,-16,7), step
    for i in range(1,pairs+1):
        offset = tuple(round(rng.uniform(-limit,limit),2) for limit in (4,4,3))
        board = (round(rng.uniform(-20,20),2), round(rng.uniform(-30,-18),2),
                 round(rng.uniform(-9,9),2))
        yield f"fixed_{i}", zero, offset
        yield f"moved_{i}", board, offset


def run(case):
    name,board,offset = case
    folder = args.out/name
    folder.mkdir()
    flags = ["--board",*map(str,board),"--approach-error",*map(str,offset)]
    if args.sc_ablation:
        source = ROOT/"checks/insertion_clearance" if name.startswith("ideal_") else args.sc_ablation/name.removeprefix("recorded_")
        flags.extend(["--sc-grasp-from",str(source/"motion.npz")])
    if args.sc_border_probe:
        flags.extend(["--sc-border-probe",str(args.sc_border_probe.resolve())])
    if any(args.tilt):
        flags.extend(["--approach-tilt",*map(str,args.tilt)])
    (folder/"args.txt").write_text(" ".join(flags)+"\n")
    cmd = [str(args.isaac),"insert_plugs.py","--vision",str(folder),"--servo",
           "--servo-device",args.device,"--servo-weights",str(args.weights),*flags]
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",LP_NUM_THREADS="3")
    print("Starting",name,*flags,flush=True)
    log = folder/"sim.log"
    with log.open("w") as f:
        result = subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    (folder/"exit.txt").write_text(str(result.returncode)+"\n")
    lines = [line for line in log.read_text(errors="replace").splitlines()
             if line.startswith(("SFP ","SC ","Camera, post","Contact at","Isaac Sim /","Wrist CNN device"))]
    with (folder/"results.txt").open("w") as f:
        print(*lines,sep="\n",file=f,flush=True)
        if (folder/"motion.npz").exists():
            subprocess.run([sys.executable,"check_servo.py",str(folder)],cwd=ROOT,stdout=f,check=True)
    print(name,[line for line in lines if " final:" in line] or f"Check {log}",flush=True)
    return sum(" final:" in line for line in lines)==2



def summarize(root, trials, weights, device):
    """Report each connector separately. A stopped trial counts as a failed run."""
    import csv
    import hashlib
    import math
    import re
    rows = []
    logs = [f"Isaac Sim / {device} inference / assisted grasp / cable off",
            "Latch engagement and retention were not measured."]
    for plug in ("SFP","SC"):
        kind = checkpoint_kind(weights,plug)
        path = weights/f"{plug}_{kind}.pt"
        logs.append(f"{path.name} SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    for name,board,offset in trials:
        folder = root/name
        text = (folder/"results.txt").read_text()
        flags = (folder/"args.txt").read_text().strip()
        tilt = [float(v) for v in flags.split("--approach-tilt")[-1].split()] if "--approach-tilt" in flags else [0,0]
        logs.extend(["",f"{name}  {flags}",text.strip()])
        for plug in ("SFP","SC"):
            final = re.search(plug+r" final: (.*?), depth (.*?) mm, lateral (.*?) mm, angle (.*?) deg",text)
            alignment = re.search(plug+r" before descent: lateral (.*?) mm, height (.*?) mm, yaw (.*?) deg",text)
            orientation = re.search(plug+r" before descent: .*?roll (.*?) deg, pitch (.*?) deg, total (.*?) deg",text)
            preds = re.findall(plug+r" wrist (\d+): dx (.*?) dy (.*?) mm,",text)
            stop = re.search(plug+r" skipped: (.*)",text)
            if final is None:
                raise ValueError(f"Incomplete run {folder}")
            last = preds[-1] if preds else None
            rows.append(dict(trial=name,board_x_mm=board[0],board_y_mm=board[1],board_yaw_deg=board[2],
                             start_x_mm=offset[0],start_y_mm=offset[1],start_yaw_deg=offset[2],plug=plug,
                             start_roll_deg=tilt[0],start_pitch_deg=tilt[1],
                             corrections=last[0] if last else None,
                             predicted_xy_mm=round(math.hypot(float(last[1]),float(last[2])),3) if last else None,
                             pre_xy_mm=alignment[1] if alignment else None,
                             pre_yaw_deg=alignment[3] if alignment else None,
                             pre_roll_deg=orientation[1] if orientation else None,
                             pre_pitch_deg=orientation[2] if orientation else None,
                             pre_angle_deg=orientation[3] if orientation else None,
                             depth_mm=final[2],final_xy_mm=final[3],angle_deg=final[4],
                             seated=int(final[1]=="seated by pose"),stop=stop[1] if stop else ""))
    with (root/"summary.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    both=sum(a["seated"] and b["seated"] and not a["stop"] and not b["stop"]
             for a,b in zip(rows[::2],rows[1::2]))
    total=f"Both seated without a stop: {both}/{len(trials)}"
    print(total)
    (root/"report.txt").write_text("\n".join([total,*logs])+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--isaac",type=Path,default=Path.home()/"isaacsim/python.sh")
    p.add_argument("--sc-border-probe",type=Path,help="Diagnostic left strip donor for SC only")
    p.add_argument("--sc-ablation",type=Path,help="Compare recorded and reference SC grasps for each fixed-board approach")
    p.add_argument("--tilt",nargs=2,type=float,default=(0,0),metavar=("ROLL_DEG","PITCH_DEG"))
    p.add_argument("--pairs",type=int,default=3)
    p.add_argument("--seed",type=int,default=261215)
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--random-only",action="store_true")
    args=p.parse_args()
    args.weights=args.weights.resolve()
    args.out=args.out.resolve()
    if args.jobs<1 or args.pairs<0 or (args.random_only and args.pairs==0):
        p.error("Specify a positive job count and at least one trial.")
    for plug in ("SFP","SC"):
        kind = checkpoint_kind(args.weights,plug)
        if not (args.weights/f"{plug}_{kind}.pt").is_file():
            p.error(f"Missing {plug} weights in {args.weights}")
    args.out.mkdir(exist_ok=args.random_only,parents=True)
    trials=list(cases(args.seed,args.pairs))[3 if args.random_only else 0:]
    if args.sc_ablation:
        args.sc_ablation = args.sc_ablation.resolve()
        import csv
        with (args.sc_ablation/"summary.csv").open() as f:
            fixed = [row for row in csv.DictReader(f) if row["plug"]=="SC" and row["trial"].startswith("fixed_")]
        if not 1 <= args.pairs <= len(fixed):
            p.error("Select a positive pair count within the recorded fixed-board trials")
        trials = [(mode+"_"+r["trial"], (0,0,0), tuple(float(r[k]) for k in ("start_x_mm","start_y_mm","start_yaw_deg")))
                  for r in fixed[:args.pairs] for mode in ("recorded","ideal")]
    with ThreadPoolExecutor(args.jobs) as pool:
        futures=[]
        for i,trial in enumerate(trials):
            if i and i<args.jobs:
                time.sleep(1.1)
            futures.append(pool.submit(run,trial))
        completed=sum(f.result() for f in futures)
    if completed!=len(trials):
        raise SystemExit("Some trials did not produce both final pose measurements. Check sim.log.")
    summarize(args.out,trials,args.weights,args.device)
