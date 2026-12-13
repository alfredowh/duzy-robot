"""HTTP skill server: the robot skills (fusion_skills.Skills + coarse moves) for an orchestrator on ANOTHER machine (e.g. Cosmos).

Runs on the laptop that has the cell token; the other machine only sends skill requests and gets JSON back. See SKILL_SERVER.md.

    set -a; . ~/.config/forgis/cell.env; set +a              # CELL_HOST, CELL_TOKEN (never in the repo)
    export SKILL_SERVER_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(16))")   # share it privately
    PYTHONPATH=<repo>/Hackathon-NvidiaxForgis-CellsAPI cable-sim/.venv/bin/python cable-sim/skill_server.py \
        --weights cable-sim/fusion_runs/<run>/results --moves cable-sim/cosmos_moves.json

    --dry-run       no cell: every skill returns a simulated result (for wiring up the client)
    --auto          no Enter in THIS terminal before each motion (default: every motion waits for Enter here)

Endpoints (all need the header  Authorization: Bearer <SKILL_SERVER_TOKEN>):
    GET  /health                        {"ok": true, "busy": false, "dry_run": ...}
    GET  /skills                        the skills in the OpenAI "tools" format (for the LLM)
    POST /skill/<name>   JSON args      runs one skill, answers its JSON result when it has finished
         names: ready, align_and_insert, align_and_pick, move, abort
One skill at a time (another request gets 409 busy); abort is always accepted and stops the arm at once.
"""
import argparse
import hmac
import json
import os
import pathlib
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ARGS = {"ready": ("plug", "target", "mode"), "align_and_insert": ("plug", "target"), "align_and_pick": ("plug", "target"),
        "move": ("name",), "abort": ("why",)}
ENUMS = {"plug": ("SFP", "SC"), "target": ("port", "holder"), "mode": ("insert", "pick")}


class Server:
    def __init__(self, a):
        self.a, self.lock, self.busy = a, threading.Lock(), None
        self.token = os.environ.get("SKILL_SERVER_TOKEN", "")
        if len(self.token) < 12:
            raise SystemExit("set SKILL_SERVER_TOKEN (at least 12 characters) and share it privately with the client")
        self.moves = {k: v for k, v in (json.loads(a.moves.read_text()) if a.moves else {}).items() if not k.startswith("_")}
        if a.dry_run:
            from cosmos_orchestrator import DrySkills
            self.skills = DrySkills()
        else:
            from fusion_skills import Skills
            self.skills = Skills(weights=a.weights, log_dir=a.log)
            self.skills.cell   # connect now: fail at start, not on the first request
        import fusion_skills
        self.tools = fusion_skills.TOOLS + ([dict(type="function", function=dict(
            name="move", description="Coarse move without vision, by name: " + ", ".join(sorted(self.moves)),
            parameters=dict(type="object", properties=dict(name=dict(type="string", enum=sorted(self.moves))),
                            required=["name"])))] if self.moves else [])

    def run(self, name, args):
        if name not in ARGS:
            return 404, dict(error=f"unknown skill {name!r}", skills=sorted(ARGS))
        bad = [k for k in args if k not in ARGS[name]]
        if bad:
            return 400, dict(error=f"unknown arguments {bad} for {name}", allowed=ARGS[name])
        for k, v in args.items():
            if k in ENUMS and v not in ENUMS[k]:
                return 400, dict(error=f"{k} must be one of {ENUMS[k]}")
        if name == "abort":   # never waits for the lock
            print(f"{time.strftime('%H:%M:%S')} ABORT requested: {args}", flush=True)
            return 200, self.skills.abort(args.get("why", "client abort"))
        if not self.lock.acquire(blocking=False):
            return 409, dict(error="busy", running=self.busy)
        try:
            self.busy = name
            print(f"{time.strftime('%H:%M:%S')} skill {name} {args}", flush=True)
            if name == "move":
                cmd = self.moves.get(args.get("name"))
                if cmd is None:
                    return 400, dict(error=f"unknown move {args.get('name')!r}", moves=sorted(self.moves))
                if self.a.dry_run:
                    return 200, dict(skill="move", status="done", name=args["name"], dry_run=True)
                if not self.a.auto and input(f"   run move {args['name']}: {cmd}?  [Enter / q] ").strip().lower() == "q":
                    return 200, dict(skill="move", status="refused_by_operator", name=args["name"])
                rc = subprocess.run(shlex.split(cmd) if isinstance(cmd, str) else cmd).returncode
                return 200, dict(skill="move", status="done" if rc == 0 else "failed", name=args["name"], rc=rc)
            kw = dict(args)
            if name in ("align_and_insert", "align_and_pick"):
                kw["confirm"] = not self.a.auto
            result = getattr(self.skills, name)(**kw)
            print(f"   -> {json.dumps(result)}", flush=True)
            return 200, result
        except Exception as e:   # noqa: BLE001 - reported to the client
            return 500, dict(skill=name, status="error", error=str(e))
        finally:
            self.busy = None
            self.lock.release()


def handler(srv):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self):
            got = self.headers.get("Authorization", "")
            ok = got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), srv.token.encode())
            if not ok:
                self._send(401, dict(error="missing or wrong token"))
            return ok

        def do_GET(self):
            if not self._authorised():
                return
            if self.path == "/health":
                return self._send(200, dict(ok=True, busy=srv.busy, dry_run=srv.a.dry_run, auto=srv.a.auto))
            if self.path == "/skills":
                return self._send(200, dict(tools=srv.tools))
            self._send(404, dict(error="GET /health or /skills"))

        def do_POST(self):
            if not self._authorised():
                return
            if not self.path.startswith("/skill/"):
                return self._send(404, dict(error="POST /skill/<name>"))
            try:
                n = int(self.headers.get("Content-Length") or 0)
                args = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(args, dict):
                    raise ValueError("body must be a JSON object")
            except Exception as e:   # noqa: BLE001
                return self._send(400, dict(error=f"bad JSON body: {e}"))
            self._send(*srv.run(self.path[len("/skill/"):], args))

        def log_message(self, fmt, *args):
            print(f"{time.strftime('%H:%M:%S')} {self.client_address[0]} {fmt % args}", flush=True)
    return H


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--weights", default=os.environ.get("FUSION_WEIGHTS"))
    p.add_argument("--moves", type=pathlib.Path, help="JSON {name: command} of coarse moves (cosmos_moves.example.json)")
    p.add_argument("--log", type=pathlib.Path, help="save every network look (images + pose) here")
    p.add_argument("--auto", action="store_true", help="no Enter here before motions: someone MUST be at the e-stop")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    srv = Server(a)
    print(f"skill server on http://{a.host}:{a.port}  ({'DRY RUN' if a.dry_run else 'CELL'}, "
          f"{'AUTO: e-stop!' if a.auto else 'Enter here before every motion'}); moves: {sorted(srv.moves) or 'none'}", flush=True)
    ThreadingHTTPServer((a.host, a.port), handler(srv)).serve_forever()


if __name__ == "__main__":
    main()
