"""Freedrive: the arm goes slack so it can be guided by hand; Enter (or Ctrl-C) makes it hold again.

Someone at the cell's emergency stop, one hand on the arm before it goes slack.
Run from the repo root:
  code/cell/forgisx-cell-api/.venv/bin/python by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/freedrive.py
with CELL_HOST / CELL_TOKEN in the environment (e.g. `set -a; . ~/.config/forgis/cell.env; set +a`).
"""

import os
import sys

from cell_api import PORT, Cell


def main() -> int:
    host = os.environ.get("CELL_HOST", "192.168.252.29")
    token = os.environ.get("CELL_TOKEN")
    if not token:
        print("CELL_TOKEN is not set")
        return 1
    cell = Cell(host, token, port=int(os.environ.get("CELL_PORT", PORT)))
    print("mode before:", cell.state().get("mode"))
    print(cell.freedrive(True))
    try:
        print("mode now:", cell.state().get("mode"))
        input("arm is loose: guide it by hand. Enter makes it hold again: ")
    except KeyboardInterrupt:
        print()
    finally:
        print(cell.freedrive(False))
        print("mode after:", cell.state().get("mode"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
