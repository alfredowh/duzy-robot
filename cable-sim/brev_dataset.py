"""Validate the generated dataset and pack only the selected training inputs."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess


def pack(root, out, small, connector=None):
    root = root.resolve()
    settings = json.loads((root/"settings.json").read_text())
    groups = settings["groups"]
    if groups < 3:
        raise ValueError("Need train, validation and test groups.")
    selected = min(10, groups) if small else groups
    files = set()
    size = 0
    with (root/"labels.csv").open() as source, (out/"labels.csv").open("w") as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target,fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            group = int(row["group"])
            if small and group>=selected:
                continue
            plug = row["plug"]
            if connector and plug != connector:
                continue
            image = row["image"]
            number = int(Path(image).stem)
            if (plug not in ("SC","SFP") or not 0<=group<selected or not 0<=number<20
                    or image!=f"{plug}/{group:05}/{number:02}.jpg" or image in files
                    or row["split"]!={0:"test",1:"val"}.get(group%10,"train")):
                raise ValueError(f"Invalid image or split: {image}")
            path = root/image
            if not path.is_file() or path.is_symlink() or path.stat().st_size==0:
                raise ValueError(f"Missing or invalid image: {path}")
            files.add(image)
            size += path.stat().st_size
            writer.writerow(row)
    expected = (20 if connector else 40)*selected
    if len(files)!=expected:
        raise ValueError(f"Expected {expected} images, found {len(files)}")
    if shutil.disk_usage(out).free < size+len(files)*1024+10*1024**3+128*1024**2:
        raise OSError("Packing would leave less than 10 GiB free")
    if not small and not connector:
        shutil.copyfile(root/"labels.csv",out/"labels.csv")
    settings["connector"] = connector
    settings.update(groups=selected,source_groups=groups)
    (out/"settings.json").write_text(json.dumps(settings,indent=2))
    print(f"Packing {len(files)} verified paths from {root} ({size/1e9:.2f} GB of JPEGs)",flush=True)
    subprocess.run(["tar","-cf",str(out/"input.tar"),"brev_worker.sh","correction_model.py",
                    "predict_correction.py","-C",str(out),"labels.csv","settings.json",
                    "-C",str(root),"--no-recursion","-T","-"],
                   input="\n".join(sorted(files))+"\n",text=True,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--small",action="store_true")
    args=parser.parse_args()
    pack(args.data,args.out.resolve(),args.small)
