"""Move project datasets and weights to the Data disk. Stop writers first."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
DISK = Path('/mnt/Data')


def migrate(src, dst):
    if src.is_symlink():
        if src.resolve(strict=True) != dst:
            raise RuntimeError(f'Unexpected link: {src}')
        return
    if not src.exists():
        return
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    print(f'Copying {src} to {dst}', flush=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    directory = src.is_dir()
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix='.moving-') as tmp:
        copy = Path(tmp) / 'payload'
        subprocess.run(['rsync', '-rt', '--info=progress2',
                        str(src) + ('/' if directory else ''), str(copy)], check=True)
        subprocess.run(['sync', '-f', copy], check=True)
        subprocess.run(['diff', '-qr', src, copy], check=True)
        swap = Path(tempfile.mkdtemp(dir=src.parent, prefix='.switch-'))
        old = swap / 'original'
        link = swap / 'link'
        link.symlink_to(dst)
        copy.rename(dst)
        try:
            src.rename(old)
            link.rename(src)
            if not src.samefile(dst):
                raise RuntimeError(f'Check original at {old}')
        except BaseException:
            if old.exists() and not os.path.lexists(src):
                old.rename(src)
            raise
        if directory:
            shutil.rmtree(old)
        else:
            old.unlink()
        swap.rmdir()
    print(f'Verified and linked {src}', flush=True)


def relocate_corrections():
    """Move the old Data directory in place and keep the workspace link."""
    link = HERE / 'correction_data'
    legacy = DISK / 'forgis_hackathon_2026/duzy-robot/cable-sim/correction_data'
    target = DISK / 'projects/forgis_hackathon_2026/datasets/correction_data'
    if link.is_symlink() and link.resolve() == target and target.is_dir():
        return
    if not link.is_symlink() or link.resolve() != legacy:
        raise RuntimeError(f'Unexpected correction data path: {link.resolve()}')
    if not DISK.is_mount() or not os.access(DISK, os.W_OK):
        raise SystemExit('Stop. /mnt/Data must be mounted and writable.')
    if os.path.lexists(target):
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        replacement = Path(tmp) / 'link'
        replacement.symlink_to(target)
        legacy.rename(target)
        try:
            replacement.replace(link)
        except BaseException:
            if link.resolve() != target:
                target.rename(legacy)
            raise
    print(f'Correction datasets and Brev runs: {link.resolve(strict=True)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corrections-only', action='store_true')
    args = parser.parse_args()
    if args.corrections_only:
        relocate_corrections()
        return
    if not DISK.is_mount() or not os.access(DISK, os.W_OK):
        raise SystemExit('Stop. /mnt/Data must be mounted and writable.')
    root = HERE.parents[1]
    destination = DISK / 'forgis_hackathon_2026'
    items = [HERE / 'correction_data', HERE / 'doper/work']
    items += [HERE / 'correction_models' / f'{plug}_{kind}.pt'
              for plug in ('SC', 'SFP') for kind in ('kernel', 'height')]
    if root.name == 'forgis_hackathon_2026':
        items.append(root / 'archive/reason-demo/.local/model')
    for src in items:
        if src.is_relative_to(HERE):
            tracked = subprocess.check_output(['git', 'ls-files', '--', src], cwd=HERE)
            if tracked:
                raise RuntimeError(f'Contains tracked files: {src}')
        if src == HERE / 'correction_data':
            if src.is_symlink():
                relocate_corrections()
            else:
                migrate(src, DISK / 'projects/forgis_hackathon_2026/datasets/correction_data')
        else:
            migrate(src, destination / src.relative_to(root))
    print(f'Free on main disk: {shutil.disk_usage(HERE).free / 2**30:.2f} GiB')


if __name__ == '__main__':
    main()
