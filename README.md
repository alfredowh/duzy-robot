# duzy-robot

Our team's repo for **Challenge 3: switchgear kitting** at the Forgis × NVIDIA Physical AI Hackathon
(Sat 09:00 – Sun 17:00). A robot kits DIN-rail terminal blocks by colour and rejects defective ones.

- The brief: [`_tasks/2026-12-12-c03-kitting/task-design/inputs/kitting_description.md`](_tasks/2026-12-12-c03-kitting/task-design/inputs/kitting_description.md)
- The task, its topics and who does what: [`_tasks/2026-12-12-c03-kitting/task.md`](_tasks/2026-12-12-c03-kitting/task.md)
- Facts of the day: [`NOTES.md`](NOTES.md). Rules for every Claude session: [`CLAUDE.md`](CLAUDE.md)

Our cell is **UFactory_850_3** (table label 04): a UFactory 850 with a WSG 50-110 gripper and one top camera, `cam1`.
Its gateway is `192.168.252.29:5560` on the event Wi-Fi. All of this is in [`configs/cell.yaml`](configs/cell.yaml),
the one place the address is written. We drive it from our laptops through the ForgisX cell API, a git submodule at
`code/cell/forgisx-cell-api`.

The repo is shared through git only: clone it and push your changes, with no OneDrive or SharePoint sync (BB's FNZ-ADR-002: "Hackathon folder synced through a private GitHub repo").

## Install

### Requirements

- Python 3.10 or newer
- git
- [uv](https://docs.astral.sh/uv/)
- The event Wi-Fi, to reach the cell

### 1. Clone, with the submodules

```bash
git clone --recurse-submodules https://github.com/alfredowh/duzy-robot
cd duzy-robot
```

To push, ask alfredowh to add you as a collaborator. If you cloned without `--recurse-submodules`, run
`git submodule update --init`.

### 2. Build the environments

```bash
scripts/setup.sh
```

This builds a separate `.venv` in each Python folder (see [Environments](#environments)). You can re-run it at any time.

### 3. The team token

The token is never written into the repo. Put it in a file in your home folder, readable only by you:

```bash
mkdir -p ~/.config/forgis && chmod 700 ~/.config/forgis
printf 'CELL_HOST=192.168.252.29\nCELL_TOKEN=<team token>\n' > ~/.config/forgis/cell.env
chmod 600 ~/.config/forgis/cell.env
```

Programs get it with `uv run --env-file ~/.config/forgis/cell.env ...`.

### 4. Check the cell

These only read from the cell. **They move nothing.**

```bash
cd code/cell
uv run --env-file ~/.config/forgis/cell.env tools/cell_probe.py --out ../../by-pc/<your PC>/logs
```

`cell_probe.py` saves the capabilities, a state sample and a camera image in your PC's `logs/`. The organisers'
check works too:

```bash
cd code/cell/forgisx-cell-api
set -a; . ~/.config/forgis/cell.env; set +a
uv run examples/check_cell.py --host "$CELL_HOST" --token "$CELL_TOKEN" --cameras cam1
```

`wrong token` means the cell is reachable and only the token is wrong. `isn't reachable` means the laptop isn't on
the event Wi-Fi or the cell isn't running.

### 5. First motion

```bash
cd code/cell/forgisx-cell-api
uv run examples/first_steps.py --host "$CELL_HOST" --token "$CELL_TOKEN"
```

It moves the last wrist joint 5° and back, then opens and closes the gripper, each after you type `go`.
**Have someone standing at the emergency stop** the first time, and whenever a program moves the arm in a new
way. STOP is never gated. Start slow (`speed=0.1`). `cell.stop()` stops the arm at any time.

The other examples, in the order you'll use them (`check_cell` → `first_steps` → `record_freedrive` →
`read_episode` → `policy_loop`), are described in the
[cell API's README](code/cell/forgisx-cell-api/README.md) and at
[cell-api.readthedocs.io](https://cell-api.readthedocs.io).

## Environments

Each Python folder has its own uv environment, so experiments can use different packages or Python versions without
breaking each other. There is no uv workspace: a workspace would share one lockfile and one `.venv` between folders.

| Folder | Environment | Built from |
| --- | --- | --- |
| `code/cell/`, `code/perception/`, `code/defects/`, `code/ui/` | `.venv` there | its own `pyproject.toml` and `uv.lock`, both committed |
| `code/sim/` | `.venv` there (Python 3.11, usd-core) | the same; builds the cable insertion USD scene ([`code/sim/README.md`](code/sim/README.md)) |
| `experiments/<name>/` | `.venv` there | the same; throwaway trials (`experiments/baseline/` to start) |
| `code/cell/forgisx-cell-api/` (submodule) | `.venv` there | `uv sync --all-extras` on upstream's `pyproject.toml`, Python 3.10 (`PYTHON=3.11 scripts/setup.sh` for another) |
| `code/cell/forgisx-december-docs/` (submodule) | none | reference only: `uv-sync = false` in `.gitmodules` |

Every project depends on the cell API submodule as an editable path, so they all see the same cell API code. Run
`uv run ...` and `uv add ...` inside a folder: uv uses the nearest `pyproject.toml`, which is that folder's own.
Submodules never show up as modified: their `uv.lock`, `.venv` and `.python-version` stay out of git.

**A new environment** (a code topic or an experiment):

```bash
scripts/new-env.sh experiments/grasp-vla          # Python 3.10
scripts/new-env.sh experiments/isaac-sim 3.11     # or another version
cd experiments/grasp-vla
uv add torch                                      # only in this folder
uv run --env-file ~/.config/forgis/cell.env main.py   # connects and prints what the cell has; moves nothing
```

Commit the new folder's `pyproject.toml`, `uv.lock` and `.python-version`, so `scripts/setup.sh` builds it on every
PC. Don't add a `pyproject.toml` at the repo root: folders without their own would pick it up.

## Folders

| Folder | What goes here |
|---|---|
| `code/cell/` | `cell_api` wrappers: connect, state, gripper, safe moves, pick/place primitives, the kitting state machine. `tools/cell_probe.py`: read-only first contact. `examples/`: BB's copies of the cell API examples |
| `code/cell/forgisx-cell-api/` | the ForgisX cell API (submodule) |
| `code/cell/forgisx-december-docs/` | the organisers' cell repo (submodule, pinned at `9e1d78d`), for its docs and `cells/UFactory_850_3/` |
| `code/perception/` | camera capture, calibration (camera -> robot), block detection and pose |
| `code/defects/` | defect classifier / anomaly model (Michal), gripper width and force check (BB) |
| `code/ui/` | demo UI: start/stop, counters, live verdict per block |
| `configs/` | per-cell settings (address, joint poses, bin positions); NO tokens |
| `data/episodes/`, `data/images/` | recorded episodes (`record_start/stop`) and labelled images (small sets; big sets go to `local-only/`) |
| `models/` | trained weights (small; anything over ~200 MB goes to `local-only/`) |
| `notebooks/` | analysis and plots for the judges |
| `docs/` | pitch decks (`docs/deck/`), explainers, demo script |
| `runs/` | one line per run in `runs/RUNS.md`: time, PC, cell, code version, result, video file |
| `by-pc/<PC>/` | per-PC area (PC1-WSL, PC2-LENOVO-V15-G4, PC2B-THINKBOOK-15-G4, PC3-HP-ZBOOK-FURY-16-G9): Claude session notes, own notes, data, policies, logs. Each PC writes only its own |
| `experiments/<name>/` | throwaway trials, each with its own environment |
| `scripts/` | `setup.sh` builds every environment; `new-env.sh` creates one |
| `local-only/` | git-ignored: big datasets, model checkpoints, manuals, videos |

## Task structure

| Path | What |
|---|---|
| `CLAUDE.md`, `.claude/rules/`, `NOTES.md` | project rules and facts of the day |
| `_tasks/2026-12-12-c03-kitting/` | the task: `task.md`, `coord/`, `task-design/` (README, briefs, inputs, scripts, _review), `preview/`, `architecture/` (ARCHITECTURE.md, adr KIT-ADR, tools), `review/` (GO / NO-GO), topics 01-05 each with its own CLAUDE.md, NOTES.md, architecture, preview, task-design, tools and part-N (plan, analysis, runs) |
| `requirements/` | KIT-REQ requirements |
| `_analysis/ _research/ _plans/ _knowledge/` | folder policy (see each folder's `CLAUDE.md`) |

BB coordinates in `task.md` and `coord/` and gives each Claude session one topic part (part-1, part-2, ...).
Decisions are KIT-ADR records in `_tasks/2026-12-12-c03-kitting/architecture/adr/`.

## GPU instance (NVIDIA Brev)

From the organizers' setup doc. Steps 1–4 are for the team captain; they are all in the [Brev console](https://brev.nvidia.com).

1. Sign up at brev.nvidia.com with your email.
2. **Billing** tab → scroll down → **Redeem Code** → enter the team coupon → **Redeem**.
3. **Team** tab → **Generate Invite Link** (choose *Admin* for org-level access) → send it to teammates. Links expire after 7 days; generate a new one if needed.
4. Create the GPU instance under **Compute**.
5. To share the instance (teammates must have joined the org first):
   - SSH: **Compute** → the instance → **Share SSH Access** at the bottom → add them. The instance must be running.
   - Jupyter: **HTTP Ports** → **Share** → add their username or email → **Add user**. The container must be fully built.

From a laptop, with the [Brev CLI](https://github.com/brevdev/brev-cli):

```bash
brev login
brev ls                    # list instances
brev shell <instance>      # SSH in
```

Problems: brev-support@nvidia.com

## Updating the cell API

When the organisers announce a new version:

```bash
cd code/cell/forgisx-cell-api
git pull origin main
cd ../../..
git add code/cell/forgisx-cell-api
git commit -m "Bump cell API"
```

Everyone else then runs `git pull && git submodule update`. The editable installs pick up the new code with no reinstall.

## Troubleshooting

- **`git clone` fails with `Could not resolve proxy`**: your global git config points at a corporate proxy that
  isn't reachable on this network. Skip it for one command with
  `git -c http.proxy= -c https.proxy= clone --recurse-submodules ...`, or for this repo only with
  `git config http.proxy ""` and `git config https.proxy ""`.
- **The cell refuses a call**: check `cell.capabilities()["commands"]` first. Not every robot supports every call.
  The UFactory 850 isn't listed in the cell API's own docs, so tell the organisers if a call behaves oddly.
- **`cam2` doesn't answer**: expected. This cell has only `cam1`. Its second camera went to Dobot_CR5A_1 on Dec 10
  (`code/cell/forgisx-december-docs/cells/UFactory_850_3/cell.yaml`).
