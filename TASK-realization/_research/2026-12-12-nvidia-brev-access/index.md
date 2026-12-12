# NVIDIA Brev access and credits: one-page summary (2026-12-12)

Raw captures are in `pages/`, ledger in `sources.md`. Base URL: https://docs.nvidia.com/brev/latest/ (append `.md` for clean text). Items marked UNVERIFIED are not in any page we could read.

## 1. Accounts, organisations, credits
- Credits belong to the organisation, not the person: "Your credit balance is shared across the organization" and the Credits section of Billing offers "Add funds / Redeem a credit code" (guides/console-reference). So whoever redeems puts the credit into the org that was ACTIVE at that moment (every user has a personal org; the CLI/console has an org switcher, `brev org set <org>`, see cli/connectivity).
- Most likely meaning of "already used" (UNVERIFIED, inference): the code was redeemed once already, by someone on the team, by the organiser's test, or into a different org/account. Docs say nothing about transfer, re-issue or a redemption history for codes. The only visible trace documented is Billing: balance indicator, usage dashboard (by user/instance), invoices/payment history (console-reference, "Billing & Usage").
- How to find the org holding the credits: each teammate signs in at https://brev.nvidia.com, checks the org switcher and Billing > Credits balance in EVERY org they belong to (also any org created at first login, and any org they were auto-invited to). Ask each person, not just the captain. A positive balance in some org = the code was used there; then that org's Admin generates an invite link (Team > Generate Invite Link, expires in 7 days) and the others join it.
- Warning from the docs: if the org runs out of credits, instances are paused (stoppable) or deleted, and remaining resources are deleted after 24 h; deleted data is unrecoverable (console-reference, concepts/gpu-instances). Push work to Git.

## 2. Roles (what the docs state)
- Roles seen in the docs: Owner, Admin, Maintainer, Member (guides/secrets, guides/api-keys). Team page: view members, change roles, remove members, Generate Invite Link (console-reference).
- Owner/Admin: manage members and roles, invite links, view and delete other users' API keys, manage all secrets. Member: can create own API keys and secrets. Brev docs do not publish a full permission matrix for instances/billing; whether a Member may create instances or see Billing is UNVERIFIED, so give teammates Admin for the hackathon (matches the organiser guide) or test with one Member account.
- SSH and ports: every instance has an Access tab (SSH command `ssh <name>`, "Using Tunnels" = public Cloudflare URLs per port, browser auth on first use). Anyone who can see the instance in the org can use it; tunnels suit sharing web UIs, `brev port-forward` suits scripts/APIs (cli/connectivity, console-reference).

## 3. Teammates connecting (Ubuntu 24.04, no GPU)
- Install: `bash -c "$(curl -fsSL https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh)"`, then `brev --version`. On "Failed to fetch release info from GitHub API" (shared event Wi-Fi/VPN IP rate limit) export `GITHUB_TOKEN` or use a hotspot (getting-started/quickstart, troubleshooting/cli-installation).
- `brev login` (browser OAuth; headless: `brev login --token` / `--api-key`), `brev org set <org>` / `brev ls`, `brev refresh` (writes `~/.brev/ssh_config`, included from `~/.ssh/config`), then `brev shell <inst>` or plain `ssh <inst>`, `brev exec <inst> "<cmd>"`, `brev open <inst> [code|cursor|tmux]` (VS Code Remote SSH), `brev port-forward <inst> --port 8888:8888` (one mapping per command) (cli/connectivity, guides/development-tools/vscode-setup, jupyter-notebooks).
- Data in/out over any Wi-Fi: `brev copy ./local <inst>:/home/ubuntu/` and `brev copy -r <inst>:/home/ubuntu/outputs ./out`, or `scp`/`rsync` through the generated ssh alias (guides/development-tools/file-transfer-scp). Keep everything under `/home/ubuntu/workspace` (persists on stop, lost on delete). For big datasets/checkpoints use a Git remote or a cloud bucket (Hugging Face Hub, S3) from the instance; do not depend on the venue Wi-Fi uplink.
- Robot data path: laptop on the event Wi-Fi talks to the Jetson via cell_api and writes episodes locally; upload the dataset folder with `brev copy`/rsync; download the trained checkpoint back. Instances cannot reach the cell LAN; only laptops can.

## 4. GPU choices (catalog: reference/gpu-types, Last updated 2026-04-06)
Prices per hour are shown in the console and `brev search`/`brev create --dry-run` (cli/instance-creation); we could not fetch live prices: check the credit amount against the burn rate shown in the Billing balance indicator.
| Job | Pick | Notes |
|---|---|---|
| (a) GR00T post-training | H100 (96 GB per Brev catalog) or A100 80GB; L40S 44GB / L40 48GB / RTX 6000 Ada 48GB is the cheaper floor | NVIDIA: fine-tuning needs 40 GB+ VRAM (H100 or L40 recommended), inference 16 GB+; current base GR00T-N1.7-3B (commercial-OK licence), N1.5/N1.6 non-commercial (developer.nvidia.com/isaac/gr00t/llm-info.md). `brev create` default is 20 GB total VRAM and 500 GB disk; set `--min-vram 40 --min-disk 200`. |
| (b) Isaac Sim / Isaac Lab | L40S, RTX 6000 Ada or A6000 (RT cores needed) | Compute-only GPUs (A100/H100) cannot render Isaac Sim. NVIDIA ships an Isaac Lab / Isaac Sim Brev Launchable (browser VS Code + streamed Isaac Sim): https://forums.developer.nvidia.com/t/nvidia-isaac-lab-and-isaac-sim-on-nvidia-brev/344649 (page behind Cloudflare, content from search snippet only) and https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_advanced_cloud_setup_launchable.html. No dedicated GR00T launchable found; use a PyTorch/CUDA instance and the Isaac-GR00T repo. |
| (c) small defect classifier | T4 16 GB, L4 22 GB or A10G 22 GB; 1 GPU, 50-100 GB disk | A few GPU-hours; a 4x-cheaper tier leaves credits for (a). Could even run on the laptop CPU for a tiny model. |
Plan the budget: 1 H100/A100 session for GR00T (couple of hours), one L40S session for sim, the rest on L4/T4; STOP instances when idle (stopped = no compute charge, but capacity risk; delete after pushing to Git).

## 5. Lost / used code: contact path
- brev-support@nvidia.com (named in console-reference for limit requests; use it also for billing). Also the NVIDIA developer forum (Brev category; coupon threads exist, e.g. https://forums.developer.nvidia.com/t/failed-coupon/352277, content not readable here) and the NVIDIA/Forgis desk at the venue, which is the fastest because the code came from the organisers.
- Send: team name and event (Forgis x NVIDIA Physical AI, Zurich 12-13 Dec 2026); the code (in a private channel or email only); exact error text and a screenshot with timestamp; the Brev account e-mail of the redeemer and of each teammate; the org name(s) where the balance was checked (and that it shows 0 or credits); statement that no one on the team redeemed it; request: re-issue or confirm which org holds it.

## Action list for the team
1. Today, each teammate logs in at https://brev.nvidia.com and checks Billing > Credits in every org in the switcher; note any org with a balance (screenshot).
2. If one holds credits: its Admin uses Team > Generate Invite Link (valid 7 days), everyone joins and runs `brev org set <org>`.
3. If nobody has credits: send the message from section 5 to the NVIDIA desk at the venue and to brev-support@nvidia.com in parallel; attach the screenshots.
4. Meanwhile prepare laptops: install brev CLI (token workaround for rate limit), `brev login`, test `brev ls`; prepare dataset folder and training script locally (CPU-only checks).
5. When credits exist: create one L40S/RTX 6000 Ada instance first (sim + classifier + GR00T smoke test) and add an H100/A100 only for the real post-training run; check the burn rate.
6. Move data with `brev copy`/rsync, keep work in `/home/ubuntu/workspace`, push checkpoints to Git/Hugging Face, stop instances when idle and delete at the end.
