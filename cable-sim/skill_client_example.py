"""Minimal client for skill_server.py (standard library only): what the orchestrator on the other machine calls.

    export SKILL_SERVER=http://<robot-laptop-ip>:8765
    export SKILL_SERVER_TOKEN=<the token you were given>
    python skill_client_example.py                    # health, skills, then a dry ready + insert
"""
import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("SKILL_SERVER", "http://127.0.0.1:8765").rstrip("/")
TOKEN = os.environ["SKILL_SERVER_TOKEN"]


def call(method, path, body=None, timeout=900):
    """returns (http status, JSON). A skill answers when it has finished (insert: up to minutes): keep the timeout long."""
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def skill(name, **args):
    return call("POST", f"/skill/{name}", args)


if __name__ == "__main__":
    print(call("GET", "/health"))
    print([t["function"]["name"] for t in call("GET", "/skills")[1]["tools"]])
    print(skill("ready", plug="SFP", target="port", mode="insert"))
    status, result = skill("align_and_insert", plug="SFP", target="port")
    print(status, result)
    if result.get("status") not in ("inserted",):
        print(skill("abort", why="insert did not succeed"))
