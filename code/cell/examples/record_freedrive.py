"""A demonstration by hand: freedrive on, the cell records while you guide the arm, then it goes to your team's
training data (https://cell-api.readthedocs.io).

    python record_freedrive.py --host <the cell's address> --token <your team's token> --task "pick the red cube"

Freedrive goes on first (hold the arm: it moves under your hand). Enter starts the recording; Enter again stops it and
keeps the episode, d then Enter discards it. Freedrive goes off at the end, whatever happens; Ctrl-C while recording
discards the episode. The cell records the robot's state, the gripper's and every camera; a kept episode is uploaded
within minutes.

Someone at the cell's emergency stop, the first time and every time a program moves the arm in a new way.
"""

import argparse
import sys

from cell_api import PORT, Cell, CellError

INSTALL = 'pip install "cell-api @ https://github.com/corentinplumet/cell-api/archive/refs/tags/v0.4.0.zip"'


def drop_typed_ahead() -> None:
    """Keys typed while the start ran (an Enter pressed again during its few seconds) are dropped: they never stop
    the episode the moment it begins."""
    try:
        import termios
    except ImportError:  # Windows
        try:
            import msvcrt
        except ImportError:
            return
        while msvcrt.kbhit():
            msvcrt.getwch()
        return
    if sys.stdin.isatty():
        try:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except termios.error:
            pass


def upload_line(status: dict) -> str:
    """record_status()'s uploads, in a line."""
    uploads = status.get("uploads") or {}
    if uploads.get("error"):
        return f"upload: {uploads['error']}"
    line = f"upload: {uploads.get('queue', 0)} episode(s) waiting"
    if uploads.get("uploading"):
        line += f", uploading {uploads['uploading']}"
    return line


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", required=True, help="the cell's address (the organisers give it to your team)"
    )
    parser.add_argument("--token", required=True, help="your team's token")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--task", required=True, help="what the demonstration does, in your words (the dataset's task)"
    )
    args = parser.parse_args(argv)
    if not hasattr(Cell, "record_start"):  # a client from before recording
        print(f"record_freedrive.py needs cell-api 0.3.0 or later: {INSTALL}")
        return 1

    cell = Cell(args.host, args.token, port=args.port)
    print(cell.freedrive(True))
    # record_start sent: the cell may be recording, even if Ctrl-C came before its answer
    started = False
    try:
        input("hold the arm; Enter starts the recording: ")
        started = True
        print("starting: the cameras switch to their dataset mode, a few seconds ...")
        try:
            episode = cell.record_start(args.task)
        except CellError as e:
            started = False
            print(f"not recording: {e}")
            if "already recording" in str(e):
                answer = input("d then Enter discards that episode, Enter keeps it: ")
                stop(cell, keep=answer.strip().lower() != "d")
            return 1
        print(f"recording {episode}: guide the arm")
        drop_typed_ahead()
        keep = input("Enter: stop and keep; d then Enter: stop and discard: ").strip().lower() != "d"
        started = False
        if not stop(cell, keep):
            return 1
    except KeyboardInterrupt:
        if started:
            print("\ninterrupted: the episode is discarded")
            stop(cell, keep=False)
        return 1
    finally:
        print(cell.freedrive(False))
    print(upload_line(cell.record_status()))
    return 0


def stop(cell: Cell, keep: bool) -> bool:
    """record_stop, the cell's answer printed, its refusal too (the episode ended by itself meanwhile, at the cell's
    limit; nothing recording): True when it ended an episode."""
    try:
        print(cell.record_stop(keep=keep))
        return True
    except CellError as e:
        print(f"record_stop: {e}")
        return False


if __name__ == "__main__":
    sys.exit(main())
