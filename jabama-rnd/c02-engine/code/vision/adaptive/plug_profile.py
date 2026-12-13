"""Plug type of a rounds.py run: sfp (the SFP from holder_sfp into Port A, the default) or sc (the SC from holder_sc into Port B, KIT-ADR-004
am.9 / KIT-ADR-016 M5). Kept out of rounds.py / insert_stage.py / feature_local.py on purpose: those name the SFP frames (holder_sfp,
port_a, sfp_grip_parked) and pose names; an SC program (code/vision/retarget/sc_program.py) uses the SAME pose names, and for --plug sc the
world model is loaded with the SFP frame names pointing at the SC frames (holder_sfp -> holder_sc, port_a -> port_b, sfp_grip_parked ->
sc_grip_parked), so the holder-local look, the port-local aim (port ROI, analytic J) and the jam watch work on the SC frames unchanged.

Numbers per plug:
  grip window   rounds.grip_ok width window. SFP 10-14 mm (12.2 mm body, measured 12.0 mm). SC 8-12 mm: CAD bounding box 57.4 x 25.0 x 10.1 mm
                (code/vision/synth/scene_config.yaml, SC_plug_connector.stl), gripped across the 10.1 mm side (the adapter seat is 9.25 mm wide,
                cable-sim build_scene.py:117).
  close         0 mm, 40 N for both (KIT-ADR-008 am.11: at most 40 N).
  seat depth    the insert depth is the program's |insert -> lin_insert_deep| (insert_stage.axes_report); the SC program sets 18 mm = tip 4 mm
                above the SCSocketMouth -> 14 mm in (Michal insert_plugs.py:256, seated window 12-17 mm :323). Recorded here for the record.
"""
from __future__ import annotations

import json
import pathlib

# grip_window_m / release: per backend. sim = the sim fingers; cell = the NEW real fingers (2026-12-13: an SFP reads 30.5 mm closed,
# grasp-real-1242; rounds.CELL_GRIP_WINDOW_M 26-34 mm, insert_stage.CELL_RELEASE 43.5 mm = closed + 13 mm). SC on the cell (coordinator,
# KIT-ADR-008 am.26): 12.2 - 10.1 = 2.1 mm thinner -> about 28.4 mm closed, window 25-31 mm, release closed + 13 mm = 41.5 mm, released >= 36 mm.
# sfp: None = keep what rounds.set_grip_window() / insert_stage.release_params() already use (never narrowed here).
PROFILES = {
    "sfp": {"holder": "holder_sfp", "grip_frame": "sfp_grip_parked", "port": "port_a", "close": (0.0, 40.0), "seat_depth_mm": None, "body_mm": 12.2,
            "grip_window_m": {"sim": None, "cell": None}, "release": {"sim": None, "cell": None}},
    "sc": {"holder": "holder_sc", "grip_frame": "sc_grip_parked", "port": "port_b", "close": (0.0, 40.0), "seat_depth_mm": 14.0,
           "seat_window_mm": (12.0, 17.0), "body_mm": 10.1,
           "grip_window_m": {"sim": (0.008, 0.012), "cell": (0.025, 0.031)},
           "release": {"sim": ((0.025, 20.0), 0.020), "cell": ((0.0415, 20.0), 0.036)}},
}
ALIAS = {"sc": {"holder_sfp": "holder_sc", "port_a": "port_b", "sfp_grip_parked": "sc_grip_parked"}}


def program_plug(program_dir) -> str | None:
    """the plug the program declares (board_ref.json or stages.json key 'plug'); None when it declares none (the SFP programs)"""
    for f in ("board_ref.json", "stages.json"):
        p = pathlib.Path(program_dir) / f
        if p.exists():
            try:
                v = json.loads(p.read_text()).get("plug")
            except Exception:  # noqa: BLE001
                v = None
            if v:
                return str(v)
    return None


def resolve(cli_plug, program_dir) -> str:
    """--plug wins; else the program's declaration; else sfp. A --plug that contradicts the program's declaration raises ValueError."""
    declared = program_plug(program_dir)
    if cli_plug and declared and cli_plug != declared:
        raise ValueError(f"--plug {cli_plug} but the program declares plug {declared} ({program_dir})")
    plug = cli_plug or declared or "sfp"
    if plug not in PROFILES:
        raise ValueError(f"unknown plug {plug!r} (sfp | sc)")
    return plug


def aliased(data: dict, plug: str) -> dict:
    """a copy of a world yaml dict whose SFP frame names hold the plug's frames (identity for sfp)"""
    m = ALIAS.get(plug)
    if not m:
        return data
    out = dict(data)
    fr = dict(data["frames"])
    for sfp_name, plug_name in m.items():
        fr[sfp_name] = dict(data["frames"][plug_name], alias_of=plug_name)
    out["frames"] = fr
    return out


def _is_sim():
    try:
        import backend
        return backend.is_sim()
    except Exception:  # noqa: BLE001  (unknown backend: the cell)
        return False


def window(plug, sim=None):
    """the grip window (min, max) m of the plug on the backend, or None (keep the module's own: the SFP)"""
    return PROFILES[plug]["grip_window_m"]["sim" if (_is_sim() if sim is None else sim) else "cell"]


def install(plug: str, rounds_module=None, world_module=None, insert_module=None, sim=None):
    """apply the plug's numbers for the backend to rounds.py (grip window, also in recover_plug / first_plug) and insert_stage.py (release
    width, as release_params() reads them), and alias the world frames for every World.load() of this process. Returns the profile with
    the effective grip window and release. For sfp nothing is changed (the backend's own SFP numbers stay)."""
    import sys
    sim = _is_sim() if sim is None else sim
    key = "sim" if sim else "cell"
    prof = dict(PROFILES[plug])
    win, rel = prof["grip_window_m"][key], prof["release"][key]
    if rounds_module is not None:
        rounds_module.GRIP_CLOSE = prof["close"]
        if win is not None:
            rounds_module.GRIP_MIN_M, rounds_module.GRIP_MAX_M = win
            for mod in ("recover_plug", "first_plug", "servo.first_plug"):
                m = sys.modules.get(mod)
                if m is not None and hasattr(m, "GRIP_MIN_M"):
                    m.GRIP_MIN_M, m.GRIP_MAX_M = win
        win = (rounds_module.GRIP_MIN_M, rounds_module.GRIP_MAX_M)
    if rel is not None:
        if insert_module is None:
            insert_module = sys.modules.get("insert_stage")
            if insert_module is None:
                import insert_stage as insert_module  # noqa: PLC0415
        if sim:
            insert_module.RELEASE, insert_module.RELEASED_MIN_M = rel
        else:
            insert_module.CELL_RELEASE, insert_module.CELL_RELEASED_MIN_M = rel
    prof["grip_window_m"], prof["release"] = win, rel
    if plug in ALIAS:
        if world_module is None:
            import world as world_module  # noqa: PLC0415  (code/sim/world on sys.path through common.py)
        W = world_module.World
        if not getattr(W, "_plug_alias", None):
            orig = W.load.__func__

            def load(cls, *a, **k):
                w = orig(cls, *a, **k)
                return cls(aliased(w.data, W._plug_alias)) if W._plug_alias else w
            W.load = classmethod(load)
        W._plug_alias = plug
    return prof
