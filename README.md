# duzy-robot

The team selected **Challenge 2, cable insertion**, at the Forgis × NVIDIA Physical AI Hackathon. The robot picks the SFP module and the SC plug from their holders and inserts each one into its socket. Open [the complete cable cell](cable-sim/cable_cell.usda) in Isaac Sim to inspect the complete cell. See the [simulation guide](cable-sim/README.md) for the ground-truth demo, build commands, and physics checks.

For the vision skills an orchestrator such as Cosmos can call (align and insert, align and pick, for both plugs, ports and start holders), see [Fused networks as skills](cable-sim/README.md#fused-networks-as-skills-for-an-orchestrator-cosmos).

The repository also contains earlier work for [Challenge 3, switchgear kitting](docs/kitting_description.md).

Our cell is a **UFactory 850** (cell 3). We drive it from a laptop through the ForgisX cell API
([ForgisX/Hackathon-NvidiaxForgis-CellsAPI](https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI)), which is
included here as a git submodule.

## Install

### Requirements

- Python 3.10 or newer
- git
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- The event Wi-Fi, to reach the cell

### 1. Clone, with the submodule

```bash
git clone --recurse-submodules https://github.com/alfredowh/duzy-robot
cd duzy-robot
```

If you cloned without `--recurse-submodules`, the `Hackathon-NvidiaxForgis-CellsAPI/` folder is empty. Fetch it with:

```bash
git submodule update --init
```

### 2. Build the environments

```bash
scripts/setup.sh
```

This builds a separate `.venv` in each Python folder (see [Environments](#environments)). Every one gets the cell API
with `[images]` (numpy and opencv, which you need to get camera frames as arrays). You can re-run it at any time.

### 3. Check the cell

This only reads from the cell. **It moves nothing.**

```bash
cd Hackathon-NvidiaxForgis-CellsAPI
uv run examples/check_cell.py --host 192.168.252.29 --token <team token>
```

| | |
| --- | --- |
| Cell gateway | `192.168.252.29`, port `5560` |
| Robot | UFactory 850 |
| Token | from the organisers; not stored in this repo |

`wrong token` means the cell is reachable and only the token is wrong. `isn't reachable` means the laptop isn't on
the event Wi-Fi or the cell isn't running.

### 4. First motion

```bash
uv run examples/first_steps.py --host 192.168.252.29 --token <team token>
```

It moves the last wrist joint 5° and back, then opens and closes the gripper, each after you type `go`.
**Have someone standing at the emergency stop** the first time, and whenever a program moves the arm in a new
way. Start slow (`speed=0.1`). `cell.stop()` stops the arm at any time.

The other examples, in the order you'll use them (`check_cell` → `first_steps` → `record_freedrive` →
`read_episode` → `policy_loop`), are described in the
[submodule's README](Hackathon-NvidiaxForgis-CellsAPI/README.md) and at
[cell-api.readthedocs.io](https://cell-api.readthedocs.io).

## Environments

Each Python folder has its own uv environment. Experiments can then use different packages or Python versions
without breaking each other.

| Folder | Environment | Built from |
| --- | --- | --- |
| each submodule with a `pyproject.toml` (now `Hackathon-NvidiaxForgis-CellsAPI/`) | `.venv` there | `uv sync --all-extras` on its own `pyproject.toml`, Python 3.10 (`PYTHON=3.11 scripts/setup.sh` for another) |
| `experiments/<name>/` | `.venv` there | its own `pyproject.toml` and `uv.lock`, both committed |

Inside a submodule, `uv run examples/check_cell.py ...` works like in an experiment. Its `uv.lock`, `.venv` and
`.python-version` stay out of git through the submodule's own `.gitignore` and your clone's local exclude file, so
the submodule never shows up as modified. A submodule added later is picked up by `scripts/setup.sh` automatically.

The repo root has no Python environment. There is no uv workspace either, because a workspace would share one
lockfile and one `.venv` between all the folders.

**A new experiment:**

```bash
scripts/new-experiment.sh grasp-vla          # Python 3.10
scripts/new-experiment.sh isaac-sim 3.11     # or another version
cd experiments/grasp-vla
uv add torch                                 # only in this experiment
CELL_TOKEN=<team token> uv run main.py       # connects to the cell and prints what it has; moves nothing
```

Every experiment depends on the submodule as an editable path (`../../Hackathon-NvidiaxForgis-CellsAPI`), so all of
them see the same cell API code. Run `uv run ...` or `uv add ...` inside an experiment's folder: uv uses the nearest
`pyproject.toml`, which is that experiment's own. `experiments/baseline/` is the plain starting point.

Don't add a `pyproject.toml` at the repo root. Folders without their own `pyproject.toml` would then pick it up.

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
cd Hackathon-NvidiaxForgis-CellsAPI
git pull origin main
cd ..
git add Hackathon-NvidiaxForgis-CellsAPI
git commit -m "Bump cell API"
```

Everyone else then runs `git pull && git submodule update`.

## Troubleshooting

- **`git clone` fails with `Could not resolve proxy`**: your global git config points at a corporate proxy that
  isn't reachable on this network. Skip it for one command with
  `git -c http.proxy= -c https.proxy= clone --recurse-submodules ...`, or for this repo only with
  `git config http.proxy ""` and `git config https.proxy ""`.
- **The cell refuses a call**: check `cell.capabilities()["commands"]` first. Not every robot supports every call.
  The UFactory 850 isn't listed in the cell API's own docs, so tell the organisers if a call behaves oddly.

## Layout

```
Hackathon-NvidiaxForgis-CellsAPI/   ForgisX cell API (submodule): client, examples, docs
experiments/<name>/                 one isolated uv project per experiment (baseline/ to start)
scripts/setup.sh                    builds every environment
scripts/new-experiment.sh           creates a new experiment
docs/kitting_description.*          the challenge brief (original .docx and Markdown)
docs/research/                      notes on the cell API, the NVIDIA stack, defects and hardware
docs/plan/                          plan review and work packages
docs/deck/                          concept decks and the scripts that build them
docs/explainers/                    explainers (e.g. the reject threshold)
```
