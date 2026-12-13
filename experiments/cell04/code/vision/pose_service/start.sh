#!/usr/bin/env bash
# Start the pose service (KIT-ADR-008 am.10) in the foreground; meant to run inside tmux (see README.md).
# Reads CELL_TOKEN / CELL_HOST from ~/.config/forgis/cell.env (never printed). Extra arguments go to pose_service.py (--cosmos, --duration S).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HOME/.config/forgis/cell.env" ]; then set -a; . "$HOME/.config/forgis/cell.env"; set +a; fi
exec "${POSE_PY:-$HOME/venvs/ml/bin/python}" -u "$HERE/pose_service.py" "$@"
