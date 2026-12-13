"""Offline tests of live_two_cams (fake cell, fake clock; nothing touches a real cell).

    ~/venvs/cell/bin/python -m pytest code/vision/live -q   # pc1-test-ok: small offline unit suite
"""
import json, math, pathlib, sys, threading

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import live_two_cams as L  # noqa: E402


def jpeg(w=1280, h=720, shade=100):
    img = np.full((h, w, 3), shade, np.uint8)
    cv2.rectangle(img, (w // 4, h // 4), (w // 2, h // 2), (255, 255, 255), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakeCell:
    """Read-only calls only; any other attribute (move_l, gripper_move, ...) fails the test."""
    COST = {"state": 0.05, "gripper_state": 0.05, "cam1": 0.35, "cam2": 2.9}

    def __init__(self, clock, position=None):
        self.clock, self.calls = clock, []
        self.position = position or [0.1] * 6
        self.moving = False

    def _tick(self, key):
        self.calls.append((key, self.clock.t))
        self.clock.t += self.COST[key]

    def state(self):
        self._tick("state")
        return {"stamp": 1.0, "position": self.position, "current": [0.5] * 6, "tcp_pose": [0.4, 0, 0.3, 0, 0, 0, 1],
                "mode": "enabled", "moving": self.moving}

    def gripper_state(self):
        self._tick("gripper_state")
        return {"width": 0.0947}

    def image(self, camera):
        self._tick(camera)
        return jpeg()

    def __getattr__(self, name):
        raise AssertionError(f"viewer called {name}, which is not read-only")

    def names(self, key):
        return [c for c in self.calls if c[0] == key]


def run_for(viewer, clock, seconds):
    end = clock.t + seconds
    while clock.t < end:
        if viewer.step() is None:
            clock.t += max(0.01, viewer.idle_wait())


def make(tmp_path, clock=None, **kw):
    clock = clock or Clock()
    cell = FakeCell(clock, kw.pop("position", None))
    v = L.Viewer(cell, tmp_path / "live", tmp_path / "motion.lock", clock=clock, wall=clock, log=lambda *_: None, **kw)
    return v, cell, clock


# ---------------------------------------------------------------- lock

def test_lock_pauses_grabs_but_not_state(tmp_path):
    v, cell, clock = make(tmp_path)
    (tmp_path / "motion.lock").write_text(json.dumps({"pid": 7, "program": "replay.py", "since": "x"}))
    run_for(v, clock, 20)
    assert not cell.names("cam1") and not cell.names("cam2")
    assert len(cell.names("state")) >= 15
    doc = json.loads((tmp_path / "live" / "state.json").read_text())
    assert doc["paused"]["program"] == "replay.py"
    (tmp_path / "motion.lock").unlink()
    run_for(v, clock, 10)
    assert cell.names("cam1") and cell.names("cam2")
    assert json.loads((tmp_path / "live" / "state.json").read_text())["paused"] is None


def test_ignore_lock_grabs_anyway(tmp_path):
    v, cell, clock = make(tmp_path, ignore_lock=True)
    (tmp_path / "motion.lock").write_text("{}")
    run_for(v, clock, 10)
    assert cell.names("cam1") and cell.names("cam2")


def test_unreadable_lock_still_pauses(tmp_path):
    p = tmp_path / "motion.lock"
    p.write_text("not json")
    assert L.read_lock(p)["program"] == "unknown"
    assert L.read_lock(tmp_path / "none") is None


# ---------------------------------------------------------------- schedule

def test_period_scheduling_and_no_overlap(tmp_path):
    v, cell, clock = make(tmp_path)
    run_for(v, clock, 60)
    c1, c2 = cell.names("cam1"), cell.names("cam2")
    assert 14 <= len(c1) <= 21           # every 3 s (cam2 grabs delay a few)
    assert 8 <= len(c2) <= 11            # every 6 s
    assert len(cell.names("state")) >= 40
    # calls are strictly sequential: each starts after the previous one ended
    times = [t for _, t in cell.calls]
    assert times == sorted(times)
    for (k, t), (_, t2) in zip(cell.calls, cell.calls[1:]):
        assert t2 >= t + FakeCell.COST[k] - 1e-9
    # gripper width about every 5 s, not on every state call
    assert 8 <= len(cell.names("gripper_state")) <= 14


def test_schedule_unit():
    s = L.Schedule({"state": 1.0, "cam1": 2.0}, 0.0)
    assert s.pick(0.0) == "cam1" or s.pick(0.0) == "state"
    s.done("state", 0.0, 0.1)
    s.done("cam1", 0.1, 3.0)            # slow call: next one not before its end
    assert s.due["cam1"] == 3.0
    assert s.pick(0.5) is None
    assert s.pick(1.5) == "state"
    assert s.pick(1.5, allowed=("cam1",)) is None
    s.done("cam1", 3.0, 3.2, failed=True)
    assert s.due["cam1"] >= 5.0


def test_failures_do_not_stop_the_viewer(tmp_path):
    v, cell, clock = make(tmp_path)

    def boom(camera):
        cell._tick(camera)
        raise RuntimeError("no answer")
    cell.image = boom
    run_for(v, clock, 12)
    assert "no answer" in json.loads((tmp_path / "live" / "state.json").read_text())["last_error"]
    assert cell.names("state")


# ---------------------------------------------------------------- output

def test_outputs_are_downscaled_and_page_is_written(tmp_path):
    v, cell, clock = make(tmp_path)
    run_for(v, clock, 8)
    out = tmp_path / "live"
    for name in ("cam1.jpg", "cam2.jpg", "state.json", "index.html"):
        assert (out / name).is_file(), name
    img = cv2.imread(str(out / "cam1.jpg"))
    assert img.shape[1] == 960 and img.shape[0] == 540
    assert "state.json" in (out / "index.html").read_text()
    assert not list(out.glob("*.tmp"))
    doc = json.loads((out / "state.json").read_text())
    assert doc["state"]["joints_deg"][0] == pytest.approx(math.degrees(0.1))
    assert doc["state"]["gripper_width_m"] == 0.0947


def test_write_atomic_replaces_without_tmp(tmp_path):
    p = tmp_path / "a.jpg"
    L.write_atomic(p, b"old")
    L.write_atomic(p, b"new")
    assert p.read_bytes() == b"new" and not list(tmp_path.glob("*.tmp"))
    L.write_atomic(tmp_path / "s.json", "text")
    assert (tmp_path / "s.json").read_text() == "text"


def test_nan_becomes_null():
    assert L.clean({"a": float("nan"), "b": [1.0, float("inf")]}) == {"a": None, "b": [1.0, None]}


def test_save_dir_appends_bundles(tmp_path):
    v, cell, clock = make(tmp_path, save_dir=tmp_path / "save")
    run_for(v, clock, 10)
    lines = (tmp_path / "save" / "frames.jsonl").read_text().splitlines()
    assert len(lines) == v.bundles >= 3
    rec = json.loads(lines[0])
    assert rec["state"] and rec["state_after"] and (tmp_path / "save" / rec["file"]).is_file()


# ---------------------------------------------------------------- goals and overlay

def make_program(tmp_path, with_images=True):
    task = tmp_path / "task"
    run = task / "_tasks" / "t" / "u" / "part-1" / "runs" / "run-x"
    (run / "frames").mkdir(parents=True)
    prog = task / "programs" / "ref"
    prog.mkdir(parents=True)
    kp = {"run_id": "run-x",
          "frames": [{"seq": 1, "files": {"cam1": "frames/1_cam1.jpg", "cam2": "frames/1_cam2.jpg"}},
                     {"seq": 2, "files": {"cam1": "frames/2_cam1.jpg", "cam2": "frames/2_cam2.jpg"}}],
          "items": [{"kind": "pose", "name": "home", "joints": [0.0, 0, 0, 0, 0, 6.2831853 - 0.01], "frame_seq": 1},
                    {"kind": "gripper", "op": "move"},
                    {"kind": "pose", "name": "lin_at_port2", "joints": [0.5, 0.5, 0, 0, 0, 0], "frame_seq": 2},
                    {"kind": "pose", "name": "no_frame", "joints": [0.5, 0.5, 0, 0, 0, 0.001], "frame_seq": None}]}
    (prog / "key_poses.json").write_text(json.dumps(kp))
    if with_images:
        for s in (1, 2):
            for cam in ("cam1", "cam2"):
                (run / "frames" / f"{s}_{cam}.jpg").write_bytes(jpeg(shade=60 + 10 * s))
    return task, prog


def test_goalset_loads_only_poses_with_frames(tmp_path):
    task, prog = make_program(tmp_path)
    g = L.GoalSet(prog, [task])
    assert g.names() == ["home", "lin_at_port2"]
    imgs = g.images(g.get("lin_at_port2"))
    assert set(imgs) == {"cam1", "cam2"} and imgs["cam2"].shape[1] == 1280


def test_goalset_run_folder_missing(tmp_path):
    task, prog = make_program(tmp_path)
    with pytest.raises(FileNotFoundError):
        L.GoalSet(prog, [tmp_path / "elsewhere"])


def test_nearest_goal_wraps_angles_and_respects_limit(tmp_path):
    task, prog = make_program(tmp_path)
    g = L.GoalSet(prog, [task])
    item, d = g.nearest([0.0, 0, 0, 0, 0, -0.005], 3.0)       # j6: -0.005 vs 2pi-0.01 is a 0.3 deg step
    assert item["name"] == "home" and d < 1.0
    item, d = g.nearest([0.5 + math.radians(2.0), 0.5, 0, 0, 0, 0], 3.0)
    assert item["name"] == "lin_at_port2" and d == pytest.approx(2.0)
    item, d = g.nearest([0.5 + math.radians(4.0), 0.5, 0, 0, 0, 0], 3.0)
    assert item is None and d == pytest.approx(4.0)


def test_auto_goal_follows_joints_and_writes_overlay(tmp_path):
    task, prog = make_program(tmp_path)
    g = L.GoalSet(prog, [task])
    v, cell, clock = make(tmp_path, goals=g, auto_goal=True, position=[0.5, 0.5, 0, 0, 0, 0],
                          estimator=lambda: (lambda cur, goal: {"dx_px": 3.0, "dy_px": -1.5, "rot_deg": 0.2, "confidence": 0.9}))
    run_for(v, clock, 8)
    doc = json.loads((tmp_path / "live" / "state.json").read_text())
    assert doc["goal"]["name"] == "lin_at_port2"
    assert (tmp_path / "live" / "cam2_overlay.jpg").is_file()
    assert doc["offset"] == {"dx": 3.0, "dy": -1.5, "rot": 0.2, "conf": 0.9}
    cell.position = [2.0] * 6                       # far from every goal, no fixed fallback
    run_for(v, clock, 8)
    assert json.loads((tmp_path / "live" / "state.json").read_text())["goal"] is None


def test_fixed_goal_and_offset_not_available(tmp_path):
    task, prog = make_program(tmp_path)
    g = L.GoalSet(prog, [task])
    v, cell, clock = make(tmp_path, goals=g, goal_pose="lin_at_port2", estimator=lambda: None)
    run_for(v, clock, 8)
    doc = json.loads((tmp_path / "live" / "state.json").read_text())
    assert doc["goal"]["name"] == "lin_at_port2" and doc["offset"] is None
    with pytest.raises(ValueError):
        make(tmp_path, goals=g, goal_pose="nope")


def test_estimator_error_is_reported_not_raised(tmp_path):
    task, prog = make_program(tmp_path)
    g = L.GoalSet(prog, [task])

    def bad(cur, goal):
        raise RuntimeError("bad crop")
    v, cell, clock = make(tmp_path, goals=g, goal_pose="home", estimator=lambda: bad)
    run_for(v, clock, 8)
    assert v.offset is None and v.bundles >= 2


def test_overlay_edges_green_and_blend():
    live = np.full((100, 200, 3), 40, np.uint8)
    goal = np.zeros((50, 100, 3), np.uint8)            # smaller on purpose: resized
    cv2.rectangle(goal, (20, 10), (70, 40), (255, 255, 255), -1)
    out = L.make_overlay(live, goal, "edges")
    assert out.shape == live.shape
    green = (out[..., 0] == 0) & (out[..., 1] == 255) & (out[..., 2] == 0)
    assert green.sum() > 100 and (out[~green] == 40).all()
    assert not (live == 0).any() and (live == 40).all()    # live frame untouched
    blend = L.make_overlay(live, goal, "blend")
    assert blend.max() > 100 and blend.min() >= 20


def test_normalise_offset_forms():
    assert L.normalise_offset(None) is None
    assert L.normalise_offset((1, 2, 3, 0.5)) == {"dx": 1.0, "dy": 2.0, "rot": 3.0, "conf": 0.5}

    class R:
        dx, dy, rot_deg, conf = 1.0, 2.0, 3.0, float("nan")
    assert L.normalise_offset(R()) == {"dx": 1.0, "dy": 2.0, "rot": 3.0, "conf": None}


def test_load_estimator_missing_is_none(monkeypatch):
    import importlib
    def no(name):
        raise ImportError(name)
    monkeypatch.setattr(importlib, "import_module", no)
    assert L.load_estimator() is None


def test_run_stops_on_event(tmp_path):
    v, cell, clock = make(tmp_path)
    stop = threading.Event()
    stop.set()
    v.run(stop)
    assert not cell.calls


def test_http_serves_page_on_loopback_no_store(tmp_path):
    import urllib.request
    v, cell, clock = make(tmp_path)
    srv = L.serve(tmp_path / "live", 0)
    try:
        host, port = srv.server_address
        assert host == "127.0.0.1"
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/index.html", timeout=5)
        assert b"cam1.jpg" in r.read() and r.headers["Cache-Control"] == "no-store"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- arm moving: never poll an image

def test_no_image_call_while_state_says_moving(tmp_path):
    v, cell, clock = make(tmp_path)
    run_for(v, clock, 10)
    assert cell.names("cam1") and cell.names("cam2")
    cell.moving = True
    t_move, n1, n2 = clock.t, len(cell.names("cam1")), len(cell.names("cam2"))
    run_for(v, clock, 30)
    assert len(cell.names("cam1")) == n1 and len(cell.names("cam2")) == n2
    assert not [c for c in cell.calls if c[0] in ("cam1", "cam2") and c[1] >= t_move]
    assert len(cell.names("state")) >= 25                      # state keeps polling
    doc = json.loads((tmp_path / "live" / "state.json").read_text())
    assert doc["pause_text"] == "paused: arm moving" and doc["state"]["moving"] is True
    cell.moving = False
    run_for(v, clock, 10)
    assert len(cell.names("cam1")) > n1 and json.loads((tmp_path / "live" / "state.json").read_text())["paused"] is None


def test_moving_blocks_image_even_with_ignore_lock(tmp_path):
    v, cell, clock = make(tmp_path, ignore_lock=True)
    cell.moving = True
    run_for(v, clock, 20)
    assert not cell.names("cam1") and not cell.names("cam2")


# ---------------------------------------------------------------- shared grabs

def test_grab_saves_full_size_held_frames_without_cell_call(tmp_path):
    v, cell, clock = make(tmp_path, grab_dir=tmp_path / "grabs")
    with pytest.raises(ValueError):
        v.grab("x")                                           # nothing held yet
    run_for(v, clock, 10)
    n_calls = len(cell.calls)
    r = v.grab("My Label!")
    assert len(cell.calls) == n_calls                         # no extra cell call
    assert r["counter"] == 1 and r["name"] == "000001_my-label"
    for cam in ("cam1", "cam2"):
        f = tmp_path / "grabs" / cam / "000001_my-label.jpg"
        assert cv2.imread(str(f)).shape[1] == 1280            # full received size, not 960
    rec = json.loads((tmp_path / "grabs" / "grabs.jsonl").read_text().splitlines()[0])
    assert rec["counter"] == 1 and rec["cams"]["cam1"]["state_before"] and rec["cams"]["cam2"]["state_after"]
    assert rec["gripper_width_m"] == 0.0947
    assert v.grab(None)["name"] == "000002_grab"
    v2, _, _ = make(tmp_path, grab_dir=tmp_path / "grabs")
    assert v2.grab_count == 2                                 # restart continues the counter


def test_http_grab_and_page_controls(tmp_path):
    import urllib.request, urllib.error
    v, cell, clock = make(tmp_path, grab_dir=tmp_path / "grabs")
    run_for(v, clock, 10)
    srv = L.serve(tmp_path / "live", 0, "127.0.0.1", v)
    try:
        port = srv.server_address[1]
        H = {"Content-Type": "application/json", "X-Grab-Token": L.GRAB_TOKEN}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/grab", data=json.dumps({"label": "a"}).encode(), headers=H, method="POST")
        d = json.load(urllib.request.urlopen(req, timeout=5))
        assert d["ok"] and d["counter"] == 1
        v._last_grab_http = -1e9
        req = urllib.request.Request(f"http://127.0.0.1:{port}/grab", data=b"", headers=H, method="POST")
        assert json.load(urllib.request.urlopen(req, timeout=5))["counter"] == 2
        # security review 2026-12-12: no token -> 403, wrong type -> 415, negative length -> 400
        for hdr, code in (({"Content-Type": "application/json"}, 403), ({"X-Grab-Token": L.GRAB_TOKEN, "Content-Type": "text/plain"}, 415),
                          ({**H, "Content-Length": "-1"}, 400)):
            v._last_grab_http = -1e9
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/grab", data=b"", headers=hdr, method="POST"), timeout=5)
            assert e.value.code == code
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/other", data=b"", method="POST"), timeout=5)
        assert e.value.code == 404
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/index.html", timeout=5).read().decode()
        assert "Save frame" in html and "'grab'" in html and "e.key==='s'" in html and L.GRAB_TOKEN in html
    finally:
        srv.shutdown()
        srv.server_close()


def test_grab_while_moving_still_no_cell_call(tmp_path):
    v, cell, clock = make(tmp_path, grab_dir=tmp_path / "grabs")
    run_for(v, clock, 10)
    cell.moving = True
    run_for(v, clock, 3)
    n = len(cell.calls)
    assert v.grab("m")["ok"] and len(cell.calls) == n


def test_auto_save_only_while_still_and_only_new_frames(tmp_path):
    v, cell, clock = make(tmp_path, grab_dir=tmp_path / "grabs", auto_save_every=10.0)
    run_for(v, clock, 35)
    n = v.grab_count
    assert 2 <= n <= 4
    cell.moving = True
    run_for(v, clock, 40)
    assert v.grab_count == n                                   # nothing saved while moving
    cell.moving = False
    run_for(v, clock, 15)
    assert v.grab_count > n


# ---------------------------------------------------------------- no secrets on the page

def test_no_env_value_on_page_or_json(tmp_path, monkeypatch):
    import urllib.request
    monkeypatch.setenv("CELL_TOKEN", "SECRET-TOKEN-1234")
    monkeypatch.setenv("CELL_HOST", "192.0.2.77")
    v, cell, clock = make(tmp_path, grab_dir=tmp_path / "grabs")

    def boom(camera):
        cell._tick(camera)
        raise RuntimeError("GET http://192.0.2.77/image?token=SECRET-TOKEN-1234 failed")
    cell.image = boom
    run_for(v, clock, 10)
    srv = L.serve(tmp_path / "live", 0, "127.0.0.1", v)
    try:
        port = srv.server_address[1]
        bodies = [urllib.request.urlopen(f"http://127.0.0.1:{port}/{p}", timeout=5).read().decode()
                  for p in ("index.html", "state.json")]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/grab", data=b"{}", method="POST")
        try:
            bodies.append(urllib.request.urlopen(req, timeout=5).read().decode())
        except Exception as e:  # 409 without frames is fine, its body is still checked
            bodies.append(e.read().decode())
        assert "image failed" in bodies[1] or "cam" in bodies[1]
        for b in bodies:
            assert "SECRET-TOKEN-1234" not in b and "192.0.2.77" not in b
        assert L.env_leaks(tmp_path / "live") == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_env_leaks_detects_and_lan_ip(tmp_path, monkeypatch):
    monkeypatch.setenv("CELL_TOKEN", "SECRET-TOKEN-1234")
    (tmp_path / "state.json").write_text('{"x": "SECRET-TOKEN-1234"}')
    assert L.env_leaks(tmp_path) == ["state.json"]
    assert L.scrub("a SECRET-TOKEN-1234 b") == "a *** b"
    assert L.lan_ip("127.0.0.1").count(".") == 3
