#!/usr/bin/env bash
# Runs ON the Brev instance: the GR00T policy server (ZeroMQ) for the laptop client. GR00T inference needs a 16 GB+ GPU (README), so it cannot run on the Orin Nano.
#   [GR00T_LINE=n1.6|n1.5|n1.7] bash serve_policy.sh [--checkpoint DIR] [--port 5555] [--detach] [--dry-run]
# n1.6/n1.7: the server binds to 127.0.0.1 ONLY (run_gr00t_server.py has no token and exposes a `kill` endpoint). n1.5: all interfaces + api token (see below).
# Reach it from the laptop with:   brev port-forward vision-servo-l40s -p 5555:5555      then policy_client.py --host 127.0.0.1 --port 5555
# Prints the checkpoint id (the closed-loop gate of policy_client.py compares it with the id in the open-loop report) and writes $VLA_ROOT/serving.json.
. "$(dirname "${BASH_SOURCE[0]}")/_vla_env.sh"
CK=""; DETACH=0
while [ $# -gt 0 ]; do case "$1" in
  --dry-run) DRY=1 ;; --detach) DETACH=1 ;; --checkpoint) CK="$2"; shift ;; --port) PORT="$2"; shift ;;
  *) die "unknown option $1" ;; esac; shift; done
[ -d "$REPO/.git" ] || die "no $REPO: run setup_brev.sh first"
[ -n "$CK" ] || CK="$(latest_ckpt)"
[ -d "$CK" ] || { [ -d "$CKPT_DIR/$CK" ] && CK="$CKPT_DIR/$CK"; }
{ [ -d "$CK" ] || [ "$DRY" = 1 ]; } || die "no checkpoint (looked in $CKPT_DIR)"
CID="$(python3 "$PKG/ckpt_id.py" "$CK" 2>/dev/null || echo "unknown")"
say "serving $CK, checkpoint id: $CID, on 127.0.0.1:$PORT"
[ "$DRY" = 1 ] || printf '{"line": "%s", "checkpoint": "%s", "checkpoint_id": "%s", "port": %s, "started": "%s"}\n' "$GR00T_LINE" "$CK" "$CID" "$PORT" "$(date -Is)" > "$VLA_ROOT/serving.json"
if [ "$GR00T_LINE" = n1.5 ]; then
  # n1.5: scripts/inference_service.py --server (ZeroMQ, RobotInferenceServer): it binds to ALL interfaces (the tag passes no host), so an API token is set:
  # export GR00T_API_TOKEN before starting (a random one is made and written to $VLA_ROOT/serving.token, mode 600, when it is unset); the client sends it as api_token.
  # always write the token IN USE to serving.token (also when GR00T_API_TOKEN was exported) and refuse to start with an empty one (security review 2026-12-12)
  [ -n "${GR00T_API_TOKEN:-}" ] || GR00T_API_TOKEN="$(python3 -c 'import secrets;print(secrets.token_urlsafe(24))')"
  [ -n "$GR00T_API_TOKEN" ] || { echo "ERROR: empty API token, refusing to start"; exit 4; }
  if [ "$DRY" != 1 ]; then (umask 177; printf '%s' "$GR00T_API_TOKEN" > "$VLA_ROOT/serving.token"); [ -s "$VLA_ROOT/serving.token" ] || { echo "ERROR: serving.token not written, refusing to start"; exit 4; }; fi
  CMD="cd '$REPO' && PYTHONPATH='$PKG' CUDA_VISIBLE_DEVICES=0 '$REPO/.venv/bin/python' scripts/inference_service.py --server --model-path '$CK' --embodiment-tag new_embodiment --data-config '$DATA_CONFIG_N15' --port $PORT --api-token \"\$(cat '$VLA_ROOT/serving.token')\""
else
  CMD="cd '$REPO' && CUDA_VISIBLE_DEVICES=0 uv run python gr00t/eval/run_gr00t_server.py --model-path '$CK' --embodiment-tag $EMBODIMENT --device cuda:0 --host 127.0.0.1 --port $PORT"
fi
if [ "$DETACH" = 1 ] && [ "$DRY" = 0 ]; then
  mkdir -p "$LOG_DIR"; tmux kill-session -t vla-serve 2>/dev/null
  tmux new-session -d -s vla-serve "$CMD 2>&1 | tee '$LOG_DIR/serve.log'"
  say "started in tmux session vla-serve; log $LOG_DIR/serve.log (ready when it prints 'Server ready'); stop: tmux kill-session -t vla-serve"
  exit 0
fi
echo "+ $CMD"; [ "$DRY" = 1 ] || bash -c "$CMD"
