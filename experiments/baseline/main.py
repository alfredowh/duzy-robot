"""Connects to the cell and prints what it has. Moves nothing.

    uv run --env-file ~/.config/forgis/cell.env main.py
"""
import os
import pathlib

from cell_api import Cell


def cell_address() -> str:
    """CELL_HOST if set, else host: from configs/cell.yaml (the one place the address is written)."""
    if os.environ.get("CELL_HOST"):
        return os.environ["CELL_HOST"]
    for folder in pathlib.Path(__file__).resolve().parents:
        config = folder / "configs" / "cell.yaml"
        if config.exists():
            for line in config.read_text().splitlines():
                if line.startswith("host:"):
                    return line.split(":", 1)[1].split("#")[0].strip()
    raise SystemExit("no cell address: set CELL_HOST or add host: to configs/cell.yaml")


cell = Cell(cell_address(), os.environ["CELL_TOKEN"])
caps = cell.capabilities()
print(caps["robot"], caps["joint_names"])
print(cell.state()["mode"])
