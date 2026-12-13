#!/usr/bin/env python3
"""Live page with cam1 + cam2 + robot state, optional goal overlay (READ ONLY: never commands the arm or the gripper).

    set -a; . ~/.config/forgis/cell.env; set +a
    ~/venvs/cell/bin/python live_two_cams.py [--cam1-every 3] [--cam2-every 6] [--state-every 1]
        [--goal-program programs/pullplace-reference --goal-pose lin_at_port2 | --auto-goal] [--save-dir DIR]

Only state(), gripper_state() and image() are called, one call at a time (never two grabs in parallel), so the link stays
free for the program that moves the arm. While the motion lock (local-only/vision/motion.lock of the main checkout) exists,
OR the last state() read says moving=True, image grabs are paused and the page says "paused: ..."; state at 1 Hz goes on.
Sharing: --bind 0.0.0.0 makes the page reachable at http://<this laptop's IP>:8090/ ; "Save frame" (POST /grab, key s) stores the
frames the viewer already holds (no extra cell call) under local-only/datasets/<date>-shared-grabs/ of the main checkout. Output (default
local-only/vision/live/ of the main checkout): cam1.jpg, cam2.jpg, cam2_overlay.jpg (<= 960 px wide, atomic replace),
state.json, index.html; served on http://127.0.0.1:8090/ . Token and host from CELL_TOKEN and CELL_HOST only.
"""
import argparse, datetime, glob, http.server, importlib, json, math, os, pathlib, re, signal, socket, subprocess, sys, threading, time
import functools
import secrets

# per-run token for POST /grab, embedded in the served page: a page from another origin cannot read it (security review 2026-12-12)
GRAB_TOKEN = secrets.token_hex(16)
GRAB_MIN_INTERVAL_S = 0.5

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
MAX_W = 960
STATE_KEYS = ("stamp", "tcp_pose", "mode", "moving", "current")
DEFAULT_RUNS_GLOB = "_tasks/*/*/*/runs"

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Cell 04 live (two cameras)</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif}.row{display:flex}.row div{width:50%}
img{width:100%;height:auto;display:block;background:#222;min-height:60px}p,h4{margin:4px 8px}
table{border-collapse:collapse;margin:6px 8px}td{padding:2px 10px;border-bottom:1px solid #333}
#pause{margin:6px 8px;padding:6px;background:#a60;color:#fff;font-weight:bold;display:none}
#bar{margin:6px 8px}#bar button,#bar input{font-size:14px;padding:4px 8px}</style></head><body>
<div id="bar"><input id="label" placeholder="label (optional)" maxlength="40"> <button id="save">Save frame (s)</button>
 grabs: <b id="gn">0</b> last: <span id="gl">-</span> <span id="gm"></span></div>
<div id="pause"></div><div class="row"><div><h4>cam1 <span id="a1"></span></h4><img id="c1" src="cam1.jpg"></div>
<div><h4>cam2 <span id="a2"></span></h4><img id="c2" src="cam2.jpg"></div></div>
<div class="row"><div><h4>cam2 goal overlay: <span id="goal">-</span></h4><img id="c3" src="cam2_overlay.jpg"></div>
<div><table id="t"></table></div></div>
<script>
function row(k,v){return '<tr><td>'+k+'</td><td>'+v+'</td></tr>';}
function f(v,n){return (typeof v==='number')?v.toFixed(n):(v===null||v===undefined?'-':v);}
function fl(a,n){return a?a.map(function(x){return f(x,n);}).join(', '):'-';}
function grab(){var l=document.getElementById('label').value;
 fetch('grab',{method:'POST',headers:{'Content-Type':'application/json','X-Grab-Token':'__GRAB_TOKEN__'},body:JSON.stringify({label:l})})
 .then(function(r){return r.json();}).then(function(d){
  document.getElementById('gm').textContent=d.ok?'saved #'+d.counter:'not saved: '+d.error;
  if(d.ok){document.getElementById('gn').textContent=d.counter;document.getElementById('gl').textContent=d.name;}
 }).catch(function(e){document.getElementById('gm').textContent='not saved: '+e;});}
document.getElementById('save').onclick=grab;
document.addEventListener('keydown',function(e){if((e.key==='s'||e.key==='S')&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&
 document.activeElement.tagName!=='INPUT'){e.preventDefault();grab();}});
function tick(){var t=Date.now();
 ['c1:cam1','c2:cam2','c3:cam2_overlay'].forEach(function(s){var p=s.split(':');
  document.getElementById(p[0]).src=p[1]+'.jpg?'+t;});
 fetch('state.json?'+t,{cache:'no-store'}).then(function(r){return r.json();}).then(function(s){
  var p=document.getElementById('pause');
  if(s.paused){p.style.display='block';p.textContent=s.pause_text||('paused: '+s.paused.program+' moving');}else{p.style.display='none';}
  var st=s.state||{};var o=s.offset;var g=s.goal;
  if(s.grabs){document.getElementById('gn').textContent=s.grabs.count;document.getElementById('gl').textContent=s.grabs.last||'-';}
  document.getElementById('a1').textContent=s.cams&&s.cams.cam1?'age '+f(s.cams.cam1.age_s,1)+' s':'';
  document.getElementById('a2').textContent=s.cams&&s.cams.cam2?'age '+f(s.cams.cam2.age_s,1)+' s':'';
  document.getElementById('goal').textContent=g?g.name+(g.dist_deg!==null?' ('+f(g.dist_deg,2)+' deg)':''):'none';
  document.getElementById('t').innerHTML=
   row('time',s.time)+row('mode',f(st.mode))+row('moving',f(st.moving))+
   row('tcp x y z (m)',fl((st.tcp_pose||[]).slice(0,3),4))+row('tcp quat',fl((st.tcp_pose||[]).slice(3),4))+
   row('joints (deg)',fl(st.joints_deg,2))+row('current (A)',fl(st.current,2))+
   row('gripper width (m)',f(st.gripper_width_m,4))+
   row('offset',o?('dx '+f(o.dx,1)+' px, dy '+f(o.dy,1)+' px, rot '+f(o.rot,2)+', conf '+f(o.conf,2)):'offset: n/a')+
   row('bundles',s.bundles)+row('last error',s.last_error||'-');
 }).catch(function(){});}
setInterval(tick,1000);tick();
</script></body></html>"""


# ---------------------------------------------------------------- helpers

def clean(v):
    """JSON has no NaN/inf: nothing measured becomes null."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def pick_state(sample: dict) -> dict:
    out = {k: clean(sample.get(k)) for k in STATE_KEYS}
    pos = sample.get("position")
    out["position"] = clean(list(pos)) if pos is not None else None
    cur = sample.get("current")
    out["current"] = clean(list(cur)) if cur is not None else None
    out["joints_deg"] = [None if v is None else math.degrees(v) for v in out["position"]] if out["position"] else None
    return out


def write_atomic(path, data) -> None:
    """Write bytes (or str) so that a reader sees the old or the new file, never half of one."""
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def downscale_jpeg(jpg: bytes, max_w: int = MAX_W):
    """Return (jpeg bytes at most max_w wide, full-size BGR array)."""
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a decodable JPEG")
    return encode_small(img, max_w), img


def encode_small(img, max_w: int = MAX_W) -> bytes:
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, max(1, round(h * max_w / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes()


def scrub(text) -> str:
    """Remove CELL_TOKEN / CELL_HOST values from text that goes to the page (error messages can echo them)."""
    text = str(text)
    for key, repl in (("CELL_TOKEN", "***"), ("CELL_HOST", "<cell>")):
        v = os.environ.get(key)
        if v and len(v) >= 3:
            text = text.replace(v, repl)
    return text


def env_leaks(out) -> list:
    """Files under out that contain the value of CELL_TOKEN or CELL_HOST (must stay empty)."""
    vals = [os.environ[k].encode() for k in ("CELL_TOKEN", "CELL_HOST") if len(os.environ.get(k, "")) >= 3]
    bad = []
    for p in pathlib.Path(out).iterdir():
        if p.is_file() and p.suffix in (".html", ".json"):
            data = p.read_bytes()
            if any(v in data for v in vals):
                bad.append(p.name)
    return bad


def lan_ip(cell_host) -> str:
    """IP of the interface that routes toward the cell (UDP connect sends no packet); 127.0.0.1 when unknown."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((cell_host or "10.255.255.255", 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def safe_label(label) -> str:
    lab = re.sub(r"[^a-z0-9_-]+", "-", str(label or "").strip().lower()).strip("-")[:40]
    return lab or "grab"


def main_root() -> pathlib.Path:
    """TASK-realization of the MAIN checkout (local-only/ is not synced and must not vanish with a worktree)."""
    try:
        common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        root = pathlib.Path(common).parent / "TASK-realization"
        if root.is_dir():
            return root
    except (OSError, subprocess.CalledProcessError):
        pass
    return HERE.parents[2]


def roots_for_files() -> list:
    """Where program and run folders are looked up: this checkout first, then the main checkout."""
    here = HERE.parents[2]
    out = [here]
    m = main_root()
    if m != here:
        out.append(m)
    return out


# ---------------------------------------------------------------- motion lock

def read_lock(path) -> dict | None:
    """None when there is no lock; else {'program': ..., 'pid': ..., 'since': ...} (unreadable content: program 'unknown')."""
    path = pathlib.Path(path)
    try:
        raw = path.read_text()
    except FileNotFoundError:
        return None
    except OSError:
        return {"program": "unknown", "pid": None, "since": None}
    try:
        d = json.loads(raw)
        if isinstance(d, dict):
            return {"program": str(d.get("program", "unknown")), "pid": d.get("pid"), "since": d.get("since")}
    except ValueError:
        pass
    return {"program": "unknown", "pid": None, "since": None}


# ---------------------------------------------------------------- schedule

class Schedule:
    """Periodic jobs run one at a time on one thread. The job due first runs first (no job starves)."""

    def __init__(self, periods: dict, now: float):
        self.periods = dict(periods)
        self.due = {k: now for k in periods}

    def pick(self, now: float, allowed=None):
        ready = [(t, k) for k, t in self.due.items() if t <= now and (allowed is None or k in allowed)]
        return min(ready)[1] if ready else None

    def wait(self, now: float, allowed=None) -> float:
        ts = [t for k, t in self.due.items() if allowed is None or k in allowed]
        return max(0.0, min(ts) - now) if ts else 1.0

    def done(self, job: str, start: float, end: float, failed: bool = False) -> None:
        """Next run one period after the start, but never before the end (no catch-up burst after a slow call)."""
        gap = max(self.periods[job], 2.0) if failed else self.periods[job]
        self.due[job] = max(start + gap, end)


# ---------------------------------------------------------------- goals

def angdiff_deg(a, b) -> float:
    """Largest per-joint difference in degrees, angles wrapped to +-180 (joints are in radians)."""
    worst = 0.0
    for x, y in zip(a, b):
        d = (math.degrees(x - y) + 180.0) % 360.0 - 180.0
        worst = max(worst, abs(d))
    return worst


class GoalSet:
    """Key poses of one recorded program with a goal frame (cam1/cam2) each; images are loaded on first use."""

    def __init__(self, program_dir: pathlib.Path, roots):
        self.program_dir = program_dir
        kp = json.loads((program_dir / "key_poses.json").read_text())
        self.run_id = kp["run_id"]
        self.run_dir = self._find_run(self.run_id, roots)
        seqs = {f["seq"]: f for f in kp.get("frames", [])}
        self.items = []
        for it in kp.get("items", []):
            fs = it.get("frame_seq")
            if it.get("kind") == "pose" and it.get("name") and it.get("joints") and fs in seqs:
                self.items.append({"name": it["name"], "joints": it["joints"], "files": seqs[fs].get("files", {})})
        self._cache = {}

    @staticmethod
    def _find_run(run_id, roots):
        for r in roots:
            for hit in sorted(glob.glob(str(pathlib.Path(r) / DEFAULT_RUNS_GLOB / run_id))):
                return pathlib.Path(hit)
        raise FileNotFoundError(f"run folder {run_id} not found under {[str(r) for r in roots]}")

    def names(self):
        return [i["name"] for i in self.items]

    def get(self, name):
        for i in self.items:
            if i["name"] == name:
                return i
        return None

    def nearest(self, joints, max_deg: float = 3.0):
        """(item or None, distance in deg to the nearest pose whatever it is). Item only within max_deg."""
        best, dist = None, None
        for i in self.items:
            d = angdiff_deg(joints, i["joints"])
            if dist is None or d < dist:
                best, dist = i, d
        return (best if dist is not None and dist <= max_deg else None), dist

    def images(self, item):
        """{'cam1': bgr, 'cam2': bgr} of that goal (a missing file is left out)."""
        key = item["name"]
        if key not in self._cache:
            out = {}
            for cam, rel in item["files"].items():
                img = cv2.imread(str(self.run_dir / rel), cv2.IMREAD_COLOR)
                if img is not None:
                    out[cam] = img
            self._cache[key] = out
        return self._cache[key]


def make_overlay(live, goal, mode: str = "edges"):
    """Goal edges in green on the live frame ('edges') or a 50/50 blend ('blend'). Sizes may differ."""
    if goal.shape[:2] != live.shape[:2]:
        goal = cv2.resize(goal, (live.shape[1], live.shape[0]), interpolation=cv2.INTER_AREA)
    if mode == "blend":
        return cv2.addWeighted(live, 0.5, goal, 0.5, 0)
    gray = cv2.GaussianBlur(cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((2, 2), np.uint8))
    out = live.copy()
    out[edges > 0] = (0, 255, 0)
    return out


def normalise_offset(r):
    """estimate_offset() result (dict, object or tuple dx, dy, rot, conf) -> {'dx','dy','rot','conf'} or None."""
    if r is None:
        return None
    names = {"dx": ("dx", "dx_px"), "dy": ("dy", "dy_px"),
             "rot": ("rot", "rot_deg", "rotation_deg", "rotation", "angle_deg"), "conf": ("conf", "confidence")}
    if isinstance(r, (list, tuple)):
        return {k: clean(float(v)) for k, v in zip(names, r[:4])}
    out = {}
    for k, alts in names.items():
        v = None
        for a in alts:
            v = r.get(a) if isinstance(r, dict) else getattr(r, a, None)
            if v is not None:
                break
        out[k] = clean(float(v)) if v is not None else None
    return out


def load_estimator():
    """servo.offset.estimate_offset or None while that module does not exist (written by another session)."""
    try:
        if str(VISION) not in sys.path:
            sys.path.insert(0, str(VISION))
        mod = importlib.import_module("servo.offset")
        return getattr(mod, "estimate_offset", None)
    except Exception:  # missing module, or a half-written one
        sys.modules.pop("servo.offset", None)
        return None


# ---------------------------------------------------------------- the viewer

class Viewer:
    """Calls only cell.state(), cell.gripper_state() and cell.image()."""

    def __init__(self, cell, out, lock_path, periods=None, ignore_lock=False, goals: GoalSet | None = None,
                 goal_pose=None, auto_goal=False, auto_max_deg=3.0, overlay_mode="edges", save_dir=None,
                 gripper_every=5.0, grab_dir=None, auto_save_every=0.0, clock=time.monotonic, wall=time.time, log=print, estimator=load_estimator):
        self.cell, self.out, self.lock_path = cell, pathlib.Path(out), pathlib.Path(lock_path)
        self.periods = periods or {"state": 1.0, "cam1": 3.0, "cam2": 6.0}
        self.ignore_lock, self.goals, self.goal_pose, self.auto_goal = ignore_lock, goals, goal_pose, auto_goal
        self.auto_max_deg, self.overlay_mode = auto_max_deg, overlay_mode
        self.save_dir = pathlib.Path(save_dir) if save_dir else None
        self.gripper_every, self.clock, self.wall, self.log = gripper_every, clock, wall, log
        self.estimator_fn = estimator
        self.estimator, self.estimator_tried = None, -1e9
        self.sched = Schedule(self.periods, clock())
        self.state = None            # last picked state
        self.gripper_width = None
        self.gripper_t = -1e9
        self.cams = {}               # cam -> {t (clock), call_s, bytes}
        self.bundles = 0
        self.last_error = None
        self.fails = 0
        self.offset = None
        self.goal_info = None
        self.cam2_full = None
        self.lock = None
        self.grab_dir = pathlib.Path(grab_dir) if grab_dir else None
        self.auto_save_every, self.auto_t = auto_save_every, clock()
        self.held = {}               # cam -> last bundle (full-size jpeg, states, times); read by grab()
        self.held_seq = 0
        self.grabbed_seq = 0
        self._held_lock, self._grab_lock = threading.Lock(), threading.Lock()
        self.grab_count, self.grab_last = 0, None
        if self.grab_dir:
            try:
                self.grab_count = len((self.grab_dir / "grabs.jsonl").read_text().splitlines())
            except OSError:
                pass
        self.out.mkdir(parents=True, exist_ok=True)
        if self.save_dir:
            (self.save_dir / "images").mkdir(parents=True, exist_ok=True)
        write_atomic(self.out / "index.html", HTML.replace("__GRAB_TOKEN__", GRAB_TOKEN))
        if self.goals and self.goal_pose and not self.goals.get(self.goal_pose):
            raise ValueError(f"goal pose {self.goal_pose!r} not in {self.goals.names()}")
        self._select_goal()

    # --- one step of the loop
    def is_moving(self) -> bool:
        return bool(self.state and self.state.get("moving") is True)

    def paused(self):
        """Motion lock (unless ignored) or the last state() says moving: no image() call then."""
        self.lock = None if self.ignore_lock else read_lock(self.lock_path)
        if self.lock:
            self.lock["text"] = f"paused: {self.lock['program']} moving"
        elif self.is_moving():
            self.lock = {"program": "arm", "pid": None, "since": None, "text": "paused: arm moving"}
        return self.lock

    def step(self) -> str | None:
        """Run the job that is due first (or none). Returns its name."""
        now = self.clock()
        allowed = ("state",) if self.paused() else None
        job = self.sched.pick(now, allowed)
        if job is None:
            self._auto_save()
            self._write_state_json()   # keeps pause/age on the page current
            return None
        start = self.clock()
        failed = False
        try:
            if job == "state":
                self._fetch_state()
            else:
                self._bundle(job)
            self.fails = 0
            if self.last_error and self.last_error.startswith((job + ":", "offset:") if job == "cam2" else job + ":"):   # a state read must not hide a cam error
                self.last_error = None
        except Exception as e:  # a cell or decode problem must not stop the viewer
            failed = True
            self.fails += 1
            self.last_error = scrub(f"{job}: {type(e).__name__}: {e}")
            self.log(scrub(f"{job} failed ({self.fails}): {e}"))
        self.sched.done(job, start, self.clock(), failed)
        self._auto_save()
        self._write_state_json()
        return job

    def idle_wait(self) -> float:
        allowed = ("state",) if self.lock else None
        return min(self.sched.wait(self.clock(), allowed), 0.5)

    def run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if self.step() is None:
                stop.wait(self.idle_wait())

    # --- state
    def _fetch_state(self):
        raw = self.cell.state()
        st = pick_state(raw)
        now = self.clock()
        if now - self.gripper_t >= self.gripper_every:
            g = self.cell.gripper_state()
            self.gripper_width = clean(g.get("width")) if isinstance(g, dict) else None
            self.gripper_t = now
        st["gripper_width_m"] = self.gripper_width
        st["wall"] = datetime.datetime.fromtimestamp(self.wall()).isoformat(timespec="milliseconds")
        self.state = st
        self.sched.due["state"] = max(self.sched.due["state"], now + self.periods["state"])  # any state call counts
        self._select_goal()
        return st

    # --- image bundle: state before, frame, state after
    def _bundle(self, cam):
        t0 = self.clock()
        before = self._fetch_state()
        if self.is_moving():       # safety: the arm moves now, never poll an image (stutter on 2026-12-12)
            return
        ti = self.clock()
        jpg = self.cell.image(cam)
        call_s = round(self.clock() - ti, 3)
        small, full = downscale_jpeg(jpg)
        got = self.clock()
        after = self._fetch_state()
        write_atomic(self.out / f"{cam}.jpg", small)
        self.cams[cam] = {"t": got, "call_s": call_s, "bytes": len(jpg), "wall": self.wall()}
        if cam == "cam2":
            self.cam2_full = full
            self._update_overlay(full)
        self.bundles += 1
        with self._held_lock:
            self.held_seq += 1
            self.held[cam] = {"jpg": jpg, "before": before, "after": after, "call_s": call_s, "t": got,
                              "wall": self.wall(), "seq": self.held_seq}
        if self.save_dir:
            self._save(cam, jpg, before, after, call_s, t0)
        if self.bundles % 10 == 0:
            self.log(f"{datetime.datetime.now():%H:%M:%S} {self.bundles} bundles, last {cam} {call_s:.2f} s"
                     + (f", goal {self.goal_info['name']}" if self.goal_info else ""))

    def _save(self, cam, jpg, before, after, call_s, t0):
        name = f"images/{cam}-{self.bundles - 1:06d}.jpg"
        (self.save_dir / name).write_bytes(jpg)
        rec = {"index": self.bundles - 1, "time": datetime.datetime.fromtimestamp(self.wall()).isoformat(timespec="milliseconds"),
               "camera": cam, "file": name, "bytes": len(jpg), "call_s": call_s, "state": before,
               "state_after": after, "gripper_width_m": self.gripper_width}
        with open(self.save_dir / "frames.jsonl", "a") as fh:
            fh.write(json.dumps(clean(rec), allow_nan=False) + "\n")

    # --- shared grabs: store what the viewer already holds, never a cell call
    def grab(self, label=None, source="manual") -> dict:
        if not self.grab_dir:
            raise ValueError("no grab directory")
        with self._grab_lock:
            with self._held_lock:
                held = {c: dict(h) for c, h in self.held.items()}
                seq = self.held_seq
            if not held:
                raise ValueError("no frame received yet")
            lab = safe_label(label)
            n = self.grab_count + 1
            now = self.clock()
            files, cams = {}, {}
            for cam, h in sorted(held.items()):
                rel = f"{cam}/{n:06d}_{lab}.jpg"
                (self.grab_dir / cam).mkdir(parents=True, exist_ok=True)
                write_atomic(self.grab_dir / rel, h["jpg"])
                files[cam] = rel
                cams[cam] = {"bytes": len(h["jpg"]), "age_s": round(now - h["t"], 2), "call_s": h["call_s"],
                             "state_before": h["before"], "state_after": h["after"]}
            rec = {"counter": n, "label": lab, "source": source,
                   "time": datetime.datetime.fromtimestamp(self.wall()).isoformat(timespec="milliseconds"),
                   "files": files, "cams": cams, "gripper_width_m": self.gripper_width, "state_now": self.state,
                   "moving": self.is_moving()}
            with open(self.grab_dir / "grabs.jsonl", "a") as fh:
                fh.write(json.dumps(clean(rec), allow_nan=False) + "\n")
            self.grab_count, self.grab_last, self.grabbed_seq = n, f"{n:06d}_{lab}", seq
            return {"ok": True, "counter": n, "name": self.grab_last, "files": files}

    def _auto_save(self):
        if not (self.auto_save_every and self.grab_dir):
            return
        now = self.clock()
        if now - self.auto_t < self.auto_save_every:
            return
        if self.paused() or self.held_seq == self.grabbed_seq:   # arm not still, or nothing new since the last save
            return
        self.auto_t = now
        try:
            self.grab("auto", "auto")
        except Exception as e:
            self.last_error = scrub(f"auto-save: {type(e).__name__}: {e}")

    # --- goal
    def _select_goal(self):
        """Fixed --goal-pose, or (--auto-goal) the pose nearest to the joints within auto_max_deg; fixed one is the fallback."""
        if not self.goals:
            self.goal_info = None
            return
        item, dist = None, None
        if self.auto_goal and self.state and self.state.get("position"):
            item, dist = self.goals.nearest(self.state["position"], self.auto_max_deg)
        if item is None and self.goal_pose:
            item = self.goals.get(self.goal_pose)
            if self.state and self.state.get("position") and item:
                dist = angdiff_deg(self.state["position"], item["joints"])
        self.goal_info = {"name": item["name"], "dist_deg": clean(dist)} if item else None
        self._goal_item = item

    def _update_overlay(self, live):
        self.offset = None
        if not self.goal_info:
            return
        goal = self.goals.images(self._goal_item).get("cam2")
        if goal is None:
            return
        write_atomic(self.out / "cam2_overlay.jpg", encode_small(make_overlay(live, goal, self.overlay_mode)))
        now = self.clock()
        if self.estimator is None and now - self.estimator_tried > 30.0:
            self.estimator, self.estimator_tried = self.estimator_fn(), now
        if self.estimator:
            try:
                self.offset = normalise_offset(self.estimator(live, goal))
            except Exception as e:
                self.last_error = f"offset: {type(e).__name__}: {e}"

    # --- output for the page
    def _write_state_json(self):
        now = self.clock()
        cams = {c: {"age_s": round(now - v["t"], 2), "call_s": v["call_s"], "bytes": v["bytes"]}
                for c, v in self.cams.items()}
        doc = {"time": datetime.datetime.fromtimestamp(self.wall()).isoformat(timespec="seconds"),
               "paused": self.lock, "pause_text": self.lock["text"] if self.lock else None,
               "grabs": {"count": self.grab_count, "last": self.grab_last}, "state": self.state, "cams": cams, "goal": self.goal_info,
               "offset": self.offset, "bundles": self.bundles, "last_error": self.last_error}
        write_atomic(self.out / "state.json", json.dumps(clean(doc), allow_nan=False))


# ---------------------------------------------------------------- http

class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(out, port: int, host: str = "127.0.0.1", viewer=None):
    class Handler(_Quiet):
        def _reply(self, code, doc):
            body = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path.split("?")[0] != "/grab" or viewer is None:
                return self._reply(404, {"ok": False, "error": "not found"})
            if not secrets.compare_digest(self.headers.get("X-Grab-Token") or "", GRAB_TOKEN):
                return self._reply(403, {"ok": False, "error": "bad or missing grab token"})
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._reply(415, {"ok": False, "error": "Content-Type must be application/json"})
            now = time.monotonic()
            if now - getattr(viewer, "_last_grab_http", -1e9) < GRAB_MIN_INTERVAL_S:
                return self._reply(429, {"ok": False, "error": "too many grabs"})
            viewer._last_grab_http = now
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n < 0 or n > 4096:
                    return self._reply(413 if n > 4096 else 400, {"ok": False, "error": "bad Content-Length"})
                raw = self.rfile.read(n) if n else b""
                label = (json.loads(raw) if raw.strip() else {}).get("label")
                self._reply(200, viewer.grab(label))
            except (ValueError, AttributeError, TypeError) as e:
                self._reply(409, {"ok": False, "error": scrub(e)})
            except Exception as e:
                self._reply(500, {"ok": False, "error": scrub(f"{type(e).__name__}: {e}")})

    handler = functools.partial(Handler, directory=str(out))
    srv = http.server.ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="http").start()
    return srv


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cam1-every", type=float, default=3.0)
    ap.add_argument("--cam2-every", type=float, default=6.0)
    ap.add_argument("--state-every", type=float, default=1.0)
    ap.add_argument("--out", help="default local-only/vision/live of the main checkout")
    ap.add_argument("--lock", help="motion lock file (default local-only/vision/motion.lock of the main checkout)")
    ap.add_argument("--ignore-lock", action="store_true", help="grab images even while the motion lock exists")
    ap.add_argument("--port", "--http-port", dest="http_port", type=int, default=8090, help="port of the page; 0: no server")
    ap.add_argument("--bind", default="127.0.0.1", help="address of the page; 0.0.0.0 shares it on the Wi-Fi")
    ap.add_argument("--grab-dir", help="default local-only/datasets/<date>-shared-grabs of the main checkout")
    ap.add_argument("--auto-save-every", type=float, default=0.0, help="also save a bundle every SEC s while the arm is still")
    ap.add_argument("--token-free-only", action="store_true", help="refuse to start if a served file holds CELL_TOKEN/CELL_HOST")
    ap.add_argument("--goal-program", help="program folder with key_poses.json, e.g. programs/pullplace-reference")
    ap.add_argument("--goal-pose", help="key pose name used as the goal, e.g. lin_at_port2")
    ap.add_argument("--auto-goal", action="store_true", help="goal = pose nearest to the current joints (within --auto-max-deg)")
    ap.add_argument("--auto-max-deg", type=float, default=3.0)
    ap.add_argument("--overlay", choices=("edges", "blend"), default="edges")
    ap.add_argument("--save-dir", help="also append every bundle (jpg + frames.jsonl) here")
    ap.add_argument("--cell-port", type=int, default=int(os.environ.get("CELL_PORT", 0)) or None)
    a = ap.parse_args()
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        print("set CELL_HOST and CELL_TOKEN first")
        return 2
    if (a.goal_pose or a.auto_goal) and not a.goal_program:
        print("--goal-pose / --auto-goal need --goal-program")
        return 2
    from cell_api import PORT, Cell
    root = main_root()
    out = pathlib.Path(a.out) if a.out else root / "local-only" / "vision" / "live"
    lock = pathlib.Path(a.lock) if a.lock else root / "local-only" / "vision" / "motion.lock"
    goals = None
    if a.goal_program:
        prog = pathlib.Path(a.goal_program)
        cands = [prog] if prog.is_absolute() else [r / prog for r in roots_for_files()]
        found = next((c for c in cands if (c / "key_poses.json").is_file()), None)
        if not found:
            print(f"no key_poses.json in {[str(c) for c in cands]}")
            return 2
        goals = GoalSet(found, roots_for_files())
    cell = Cell(host, token, port=a.cell_port or PORT, timeout_s=10.0)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    v = Viewer(cell, out, lock, {"state": a.state_every, "cam1": a.cam1_every, "cam2": a.cam2_every}, a.ignore_lock,
               goals, a.goal_pose, a.auto_goal, a.auto_max_deg, a.overlay, a.save_dir,
               grab_dir=a.grab_dir or root / "local-only" / "datasets" / f"{datetime.date.today():%Y%m%d}-shared-grabs",
               auto_save_every=a.auto_save_every)
    if a.token_free_only and env_leaks(out):
        print(f"refusing to start: {env_leaks(out)} hold an env value")
        return 2
    srv = serve(out, a.http_port, a.bind, v) if a.http_port else None
    where = lan_ip(host) if a.bind in ("0.0.0.0", "") else a.bind
    print(f"live two cameras -> {out}" + (f" (open http://{where}:{srv.server_address[1]}/)" if srv else "")
          + f"; grabs -> {v.grab_dir}" 
          + f"; lock {lock}{' (ignored)' if a.ignore_lock else ''}; Ctrl-C stops", flush=True)
    try:
        v.run(stop)
    finally:
        if srv:
            srv.shutdown()
    print(f"stopped after {v.bundles} bundles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
