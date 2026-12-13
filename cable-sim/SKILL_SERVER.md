# Robot skills over HTTP (for Cosmos or any orchestrator on another machine)

The robot laptop runs [`skill_server.py`](skill_server.py). Your orchestrator (for example a Cosmos Reason loop) runs on your own machine. It sends one skill request at a time and gets a JSON result back. Only the robot laptop holds the cell token and talks to the robot. Every motion also waits for Enter in the server's terminal, unless the server was started with `--auto`.

```
your machine (Cosmos + your loop)                       robot laptop
POST /skill/align_and_insert {"plug":"SFP",...}  ──▶  skill_server.py ──▶ fusion_skills / PR #11 moves ──▶ cell
                                                ◀──  {"status": "inserted", ...}
```

## What you need from the robot laptop's owner

- **`SKILL_SERVER`:** the server's address, `http://<robot-laptop-ip>:8765`. The owner finds the IP with `hostname -I`.
- **`SKILL_SERVER_TOKEN`:** a shared secret, sent to you privately. It's never in the repo.
- **Network:** both machines must be on the same Wi-Fi. Check that the two machines can reach each other before you start:

```bash
export SKILL_SERVER=http://<robot-laptop-ip>:8765
export SKILL_SERVER_TOKEN=<token>
curl -H "Authorization: Bearer $SKILL_SERVER_TOKEN" $SKILL_SERVER/health
# {"ok": true, "busy": null, "dry_run": false, "auto": false}
```

## Endpoints

Every request needs the header `Authorization: Bearer <SKILL_SERVER_TOKEN>`.

| Request | Body | Answer |
| --- | --- | --- |
| `GET /health` | — | `ok`, `busy` (the skill running now, or null), `dry_run`, `auto` |
| `GET /skills` | — | `{"tools": [...]}`: the skills in the OpenAI tools format. Pass them to the LLM as `tools`, or paste their descriptions into the prompt. |
| `POST /skill/ready` | `{"plug": "SFP", "target": "port", "mode": "insert"}` | One look with the networks, **no motion**. `in_range` says whether the network can take over from here. |
| `POST /skill/align_and_insert` | `{"plug": "SFP", "target": "port"}` | The plug is held roughly 25–50 mm in front of the target. Aligns, slides in, releases, backs out. |
| `POST /skill/align_and_pick` | `{"plug": "SFP", "target": "holder"}` | The open gripper is roughly in front of a plug sitting in the target. Aligns, grasps, checks the grip width, pulls out. |
| `POST /skill/move` | `{"name": "pick_and_carry_sfp_to_port_a"}` | A coarse move by name, without vision. Only the names the server lists in `/skills` are allowed. |
| `POST /skill/abort` | `{"why": "..."}` | **Stops the arm at once**, even while another skill runs. |

- **Arguments:** `plug` is `SFP` or `SC`. `target` is `port` (SFP: Port A; SC: the SC port) or `holder` (the start holder). `mode` is `insert` or `pick`.
- **Timing:** a skill answers when it has **finished**, which can take minutes, so use a long HTTP timeout (900 s).
- **One skill at a time:** a second request while one runs gets `409 {"error": "busy"}`.
- **Errors:** `400` for a bad argument, `401` for a wrong token, `404` for an unknown skill. Otherwise `500 {"status": "error", ...}`.

Result `status` values:

| Skill | `status` values |
| --- | --- |
| `ready` | — (it returns `in_range` instead) |
| `align_and_insert` | `inserted`, `give_up`, `out_of_range`, `skipped_slide`, `error` |
| `align_and_pick` | `picked`, `grip_failed` (with `gripper_width_mm`), `give_up`, `out_of_range`, `error` |
| `move` | `done`, `failed`, `refused_by_operator` |
| `abort` | `stopped` |

## Client

[`skill_client_example.py`](skill_client_example.py) uses only the standard library:

```python
from skill_client_example import call, skill
call("GET", "/health")
tools = call("GET", "/skills")[1]["tools"]          # give these to Cosmos
status, r = skill("ready", plug="SFP", target="port", mode="insert")
if r.get("in_range"):
    status, r = skill("align_and_insert", plug="SFP", target="port")
if r.get("status") != "inserted":
    skill("abort", why="insert failed")
```

A typical Cosmos loop:
1. Send the goal, the last results and the camera images to Cosmos, together with the `tools` from `/skills`.
2. Cosmos answers one tool call (or one JSON action).
3. Send it as `POST /skill/<name>` and give the result back to Cosmos.
4. Stop when Cosmos says done, after a fixed number of steps, or after two failures (then call `abort`).

[`cosmos_orchestrator.py`](cosmos_orchestrator.py) is a complete example of such a loop, running locally.

**Your loop also needs images.** The skill server does not serve camera images yet, so ask the robot laptop's owner for them. A `GET /images` endpoint is easy to add.

## On the robot laptop (owner only)

```bash
cd ~/ws/insertion-net
set -a; . ~/.config/forgis/cell.env; set +a                          # CELL_HOST, CELL_TOKEN
export SKILL_SERVER_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(16))")
echo $SKILL_SERVER_TOKEN                                             # send it to the client privately
PYTHONPATH=~/Documents/DuzyRobot/duzy-robot/Hackathon-NvidiaxForgis-CellsAPI cable-sim/.venv/bin/python cable-sim/skill_server.py \
    --weights cable-sim/fusion_runs/<run>/results --moves cable-sim/cosmos_moves.json --log ~/ws/skill_looks
```

- **`--dry-run`:** no cell. Every skill returns a simulated result, so the client can be wired up without the robot.
- **`--auto`:** no Enter before motions. Only use it with someone at the e-stop.
- **`--moves`:** the coarse moves, as `{name: command}`. Copy `cosmos_moves.example.json` and adapt it.
- **`--log`:** saves every network look (wrist image plus pose), useful as real training data.
- **The server terminal shows every request** with the client's IP. Ctrl-C stops the server. An `abort` from the client stops the arm.

**Safety:**
- Someone must be at the e-stop during every motion.
- The token is the only thing between the Wi-Fi and the robot. Share it privately, and pick a new one for each session.
- Stop the server when it's not in use.
