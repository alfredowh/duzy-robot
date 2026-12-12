"""Event types shared by every SpaceMouse back end (KIT-ADR-005)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ButtonEvent:
    """A button changed state. `button` is 0-based (0 = the first button)."""
    button: int
    pressed: bool
    t: float


@dataclass(frozen=True)
class MotionEvent:
    """Puck deflection, raw device units (about -350..350 on a SpaceMouse)."""
    x: float
    y: float
    z: float
    rx: float
    ry: float
    rz: float
    t: float
