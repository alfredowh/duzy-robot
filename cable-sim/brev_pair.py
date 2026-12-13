#!/usr/bin/env python3
"""Train one wrist model per new H200. Run from the cable-sim directory."""
import argparse
import hashlib
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import time

from brev_dataset import pack

HERE = Path(__file__).resolve().parent
H200 = "gpu-h200-sxm.1gpu-16vcpu-200gb"


def prepare(data, folder, plug, small):
    folder.mkdir()
    pack(data, folder, small, connector=plug)
    with (folder/"input.tar").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (folder/"input.sha256").write_text(f"{digest}  input.tar\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("correction_data/v4"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--local-test", action="store_true", help="Use 10 groups, CPU and one epoch. No VM.")
    args = parser.parse_args()
    if not 1 <= args.epochs < 1000000:
        parser.error("Invalid epoch count")
    os.chdir(HERE)
    if not (args.data/"labels.csv").is_file():
        parser.error(f"Finish generation first: {args.data.resolve()}")
    if not args.local_test and not shutil.which("brev"):
        parser.error("Brev CLI is missing")
    root = Path(tempfile.mkdtemp(prefix="wrist-test-")) if args.local_test else (HERE/"correction_data").resolve(strict=True)
    stamp = f"{int(time.time())}-{secrets.randbelow(1000000):06d}"
    pair = root/f"pair-{stamp}"
    pair.mkdir()
    print(f"Pair directory: {pair}", flush=True)
    folders = {plug:root/f"wrist-{stamp}{i}" for i,plug in enumerate(("SFP","SC"))}
    with (pair/"instances.txt").open("w") as f:
        for plug, folder in folders.items():
            print(plug,folder.name,file=f)
            print(plug,folder.name,flush=True)
    # Check and pack both inputs before renting either machine.
    for plug, folder in folders.items():
        prepare(args.data,folder,plug,args.local_test)
    jobs = {}
    failed = []
    results = pair/"results"
    results.mkdir()
    env = dict(os.environ, BREV_TYPE=H200, EPOCHS=str(args.epochs))
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        for plug,folder in folders.items():
            if args.local_test:
                subprocess.run(["tar","-xf","input.tar"],cwd=folder,check=True)
                cmd = ["bash","brev_worker.sh","1","local-test"]
            else:
                cmd = ["bash",str(HERE/"brev_corrections.sh"),"--prepared",folder.name]
            with (pair/f"{plug}.log").open("w") as log:
                jobs[plug] = subprocess.Popen(cmd,cwd=folder,env=env,stdout=log,
                                              stderr=subprocess.STDOUT,start_new_session=True)
            print(f"{plug} started. Log: {log.name}",flush=True)
        while jobs:
            for plug,job in list(jobs.items()):
                if job.poll() is None:
                    continue
                del jobs[plug]
                folder = folders[plug]
                weights = list((folder/"results").glob(f"{plug}_*.pt"))
                if job.returncode or len(weights)!=1 or not weights[0].stat().st_size:
                    failed.append(plug)
                    print(f"{plug} failed. Check {pair}/{plug}.log and {folder.name}",flush=True)
                    continue
                shutil.copy2(weights[0],results/weights[0].name)
                shutil.copy2(folder/"results/test.log",results/f"{plug}.log")
                print(f"{plug} ready: {weights[0].name}",flush=True)
            if jobs:
                time.sleep(1)
    finally:
        if jobs:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,signal.SIG_IGN)
            for job in jobs.values():
                if job.poll() is None:
                    try:
                        os.killpg(job.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for job in jobs.values():
                job.wait()
    if failed:
        raise SystemExit(f"Failed: {failed}. Successful results retained in {results}")
    print(f"Both models ready. Use --weights {results}")


if __name__ == "__main__":
    main()
