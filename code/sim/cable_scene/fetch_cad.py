"""Download the organisers' cable insertion CAD (three shared Google Drive folders) into local-only/.

    cd code/sim && uv run cable_scene/fetch_cad.py

Result: local-only/cad/cable-insertion/{01_Taskboard, 02_Board_attachments, 03_Card_and_connectors}/...
STLs are in mm, the GLBs (with colours) in m, in the same part frames. The CAD stays out of git: the repo is public.
"""

import pathlib
import shutil
import sys
import tempfile

import gdown

REPO = pathlib.Path(__file__).resolve().parents[3]
DEST = REPO / "local-only" / "cad" / "cable-insertion"
# The organisers' folders (shared 2026-12-12): parent 14q4N9SlQkta5eblrSEcCewhkOOdsGTWb / 1ckbAQ1tevfbc7-7hOIoTbfdP1YwJ9ECD
FOLDERS = {
    "01_Taskboard": "1NR7_NgdJKb_H_6_AsKCfiamJ0mP9El_R",
    "02_Board_attachments": "1kyV9Xnq5vSrkw0IpFBBUT2Us6fI3ekAE",
    "03_Card_and_connectors": "1Iv8CQq1g3mICM95iqUMTvc7twAtQLW3U",
}


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, folder_id in FOLDERS.items():
        with tempfile.TemporaryDirectory() as tmp:
            files = gdown.download_folder(id=folder_id, output=tmp, quiet=True)
            if not files:
                sys.exit(f"{name}: nothing downloaded (folder {folder_id} not shared or rate-limited?)")
            got = pathlib.Path(tmp)
            src = next((p for p in got.rglob(name) if p.is_dir()), got)
            target = DEST / name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(src, target)
        print(f"{name}: {sum(1 for p in target.rglob('*') if p.is_file())} files -> {target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
