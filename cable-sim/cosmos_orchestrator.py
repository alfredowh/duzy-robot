"""Cosmos Reason as the orchestrator: it looks at cam1 + cam2, reads what happened so far and picks the next skill; this loop runs
the skill and feeds the result back. Cosmos never steers the last centimetres: the fused networks (fusion_skills.py) do.

    set -a; . ~/.config/forgis/cell.env; set +a                  # CELL_HOST, CELL_TOKEN (never in the repo)
    export COSMOS_ENDPOINT=http://127.0.0.1:8000/v1              # Cosmos Reason, OpenAI-compatible (vLLM)
    export FUSION_WEIGHTS=cable-sim/fusion_runs/<run>/results    # the four networks
    PYTHONPATH=<repo>/Hackathon-NvidiaxForgis-CellsAPI python cable-sim/cosmos_orchestrator.py \
        --moves cable-sim/cosmos_moves.json --goal "Put the SFP from its holder into Port A."

    # no robot, no cell: Cosmos decides on saved images, every skill is simulated (checks the prompt and the parsing)
    python cable-sim/cosmos_orchestrator.py --dry-run --cam1 a.jpg --cam2 b.jpg

Skills: ready / align_and_insert / align_and_pick / abort (networks, fusion_skills.Skills), move (a coarse move from --moves:
name -> command, e.g. PR #11's rounds.py), done. The code, not Cosmos, enforces the rules: only known skills and arguments, at
most --max-steps steps, a failed skill twice in a row stops the run. Every motion asks for Enter unless --auto (then someone
MUST be at the e-stop). Log: --log DIR (decisions, results and the images Cosmos saw).
"""
import argparse
import base64
import json
import os
import pathlib
import re
import shlex
import subprocess
import time
import urllib.request

import cv2

HERE = pathlib.Path(__file__).resolve().parent

SYSTEM = """You are the orchestrator of a robot cell (UFactory 850 arm, parallel gripper, cam1 fixed overhead, cam2 on the wrist).
Task pieces: an SFP module and an SC fibre plug start in their holders on the board. The SFP goes into Port A (the left SFP cage on
the network card), the SC into the SC port. A plug can also be taken out of a port and put back into its holder.
The final alignment and insertion are done by precise vision networks; you decide WHAT happens next and check the result.

Answer with ONE JSON object and nothing else:
{{"skill": "<name>", "args": {{...}}, "why": "<one short sentence>"}}

Skills:
{skills}
- done(): the goal is reached.

Rules: call ready(plug, target, mode) before align_and_insert / align_and_pick; if in_range is false, use a move first. After a
pick, check that the gripper holds the plug before carrying it. If a skill fails twice, call abort()."""


def skill_text(moves):
    lines = [
        "- ready(plug, target, mode): one look, no motion. plug SFP|SC, target port|holder, mode insert|pick. Returns in_range.",
        "- align_and_pick(plug, target): open gripper in front of a plug that sits in the target; aligns, grasps, pulls out.",
        "- align_and_insert(plug, target): plug held in the gripper in front of the target; aligns, inserts, releases, backs out.",
        "- abort(): stop the arm now.",
    ]
    if moves:
        lines.append("- move(name): coarse move, no vision. name one of: " + ", ".join(sorted(moves)))
    return "\n".join(lines)


def jpeg_url(img, size=512):
    h, w = img.shape[:2]
    s = size / max(h, w)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def post(url, payload, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cosmos_model(endpoint):
    m = os.environ.get("COSMOS_MODEL")
    if m:
        return m
    with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=10) as r:
        return json.loads(r.read())["data"][0]["id"]


def ask_cosmos(endpoint, model, system, goal, history, cam1, cam2):
    content = [dict(type="text", text=f"Goal: {goal}\nSteps so far (oldest first):\n"
                    + ("\n".join(json.dumps(h) for h in history[-8:]) or "none") + "\nImages: cam1 (overhead), cam2 (wrist).")]
    for img in (cam1, cam2):
        if img is not None:
            content.append(dict(type="image_url", image_url=dict(url=jpeg_url(img))))
    r = post(endpoint.rstrip("/") + "/chat/completions",
             dict(model=model, temperature=0.1, max_tokens=400,
                  messages=[dict(role="system", content=system), dict(role="user", content=content)]))
    text = r["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in Cosmos's answer: {text[:200]!r}")
    return json.loads(m.group(0)), text


class DrySkills:
    """no cell: plausible results so the loop and the prompt can be tested"""
    def ready(self, plug, target, mode="insert"):
        return dict(skill="ready", ok=True, in_range=True, plug=plug, target=target, mode=mode, predicted_offset_mm=6.0)

    def align_and_insert(self, plug, target="port", confirm=True):
        return dict(skill="align_and_insert", status="inserted", looks=5, dry_run=True)

    def align_and_pick(self, plug, target="holder", confirm=True):
        return dict(skill="align_and_pick", status="picked", gripper_width_mm=14.6, looks=5, dry_run=True)

    def abort(self, why="abort"):
        return dict(skill="abort", status="stopped", why=why, dry_run=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--goal", default="Take the SFP out of its start holder and insert it into Port A.")
    p.add_argument("--endpoint", default=os.environ.get("COSMOS_ENDPOINT", "http://127.0.0.1:8000/v1"))
    p.add_argument("--weights", default=os.environ.get("FUSION_WEIGHTS"))
    p.add_argument("--moves", type=pathlib.Path, help="JSON {name: command} of coarse moves (see cosmos_moves.example.json)")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--auto", action="store_true", help="no Enter before motions: someone MUST be at the e-stop")
    p.add_argument("--dry-run", action="store_true", help="no cell: simulated skills, images from --cam1/--cam2")
    p.add_argument("--cam1")
    p.add_argument("--cam2")
    p.add_argument("--log", type=pathlib.Path)
    a = p.parse_args()

    moves = {k: v for k, v in (json.loads(a.moves.read_text()) if a.moves else {}).items() if not k.startswith("_")}
    system = SYSTEM.format(skills=skill_text(moves))
    model = cosmos_model(a.endpoint)
    if a.dry_run:
        skills, cell = DrySkills(), None
    else:
        from fusion_skills import Skills
        skills = Skills(weights=a.weights, log_dir=a.log / "looks" if a.log else None)
        cell = skills.cell
    if a.log:
        a.log.mkdir(parents=True, exist_ok=True)
    history, fails = [], 0
    print(f"Cosmos {model} at {a.endpoint}; goal: {a.goal}; {'DRY RUN' if a.dry_run else 'CELL'}; "
          f"{'AUTO (e-stop!)' if a.auto else 'Enter before every motion'}")
    for step in range(1, a.max_steps + 1):
        cam1 = cv2.imread(a.cam1) if a.dry_run and a.cam1 else (None if a.dry_run else cell.image_array("cam1"))
        cam2 = cv2.imread(a.cam2) if a.dry_run and a.cam2 else (None if a.dry_run else cell.image_array("cam2"))
        try:
            act, raw = ask_cosmos(a.endpoint, model, system, a.goal, history, cam1, cam2)
        except Exception as e:   # noqa: BLE001
            history.append(dict(step=step, error=f"Cosmos: {e}"))
            print("Cosmos error:", e)
            fails += 1
            if fails >= 2:
                break
            continue
        name, args = act.get("skill"), act.get("args") or {}
        print(f"\nstep {step}: Cosmos -> {name} {args}  ({act.get('why', '')})", flush=True)
        if name == "done":
            history.append(dict(step=step, skill="done"))
            break
        try:
            if name == "move":
                cmd = moves.get(args.get("name"))
                if cmd is None:
                    raise ValueError(f"unknown move {args.get('name')!r}")
                if a.dry_run:
                    result = dict(skill="move", status="done", name=args["name"], dry_run=True)
                else:
                    if not a.auto and input(f"   run {cmd}?  [Enter / q] ").strip().lower() == "q":
                        raise KeyboardInterrupt
                    rc = subprocess.run(shlex.split(cmd) if isinstance(cmd, str) else cmd).returncode
                    result = dict(skill="move", status="done" if rc == 0 else "failed", name=args["name"], rc=rc)
            elif name in ("ready", "align_and_insert", "align_and_pick", "abort"):
                kw = {k: v for k, v in args.items() if k in ("plug", "target", "mode", "why")}
                if name in ("align_and_insert", "align_and_pick"):
                    kw["confirm"] = not a.auto
                result = getattr(skills, name)(**kw)
            else:
                raise ValueError(f"unknown skill {name!r}")
        except KeyboardInterrupt:
            result = skills.abort("interrupted")
        except Exception as e:   # noqa: BLE001
            result = dict(skill=name, status="error", error=str(e))
        bad = result.get("status") in ("error", "failed", "give_up", "grip_failed", "out_of_range") or result.get("ok") is False
        fails = fails + 1 if bad else 0
        history.append(dict(step=step, skill=name, args=args, result=result))
        print("   ->", json.dumps(result), flush=True)
        if a.log:
            stem = a.log / f"{step:02d}_{time.strftime('%H%M%S')}"
            for tag, img in (("cam1", cam1), ("cam2", cam2)):
                if img is not None:
                    cv2.imwrite(f"{stem}_{tag}.jpg", img)
            pathlib.Path(f"{stem}.json").write_text(json.dumps(dict(cosmos=raw, action=act, result=result), indent=1))
        if name == "abort" or result.get("status") == "stopped":
            break
        if fails >= 2:
            print("two failures in a row: stopping")
            skills.abort("two failures")
            break
    print("\nhistory:", json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
