#!/usr/bin/env bash
# Offline tests of the stage scripts: mocked brev / ssh / scp, fake venvs, a temp local-only. No network, no ssh, nothing logged in.
#   bash tests/test_stages.sh        (exit 0 = all passed)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; P="$(cd "$HERE/.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export FORGIS_LOCAL_ONLY="$T/lo" FORGIS_VENV_ROOT="$T/venvs" HOME="$T/home" TEAM_KEY="$T/home/team_key.json"
mkdir -p "$T/lo" "$T/home" "$T/bin"
for v in cell ml sim hack; do mkdir -p "$T/venvs/$v/bin"; printf '#!/bin/sh\nexit 0\n' > "$T/venvs/$v/bin/python"; chmod +x "$T/venvs/$v/bin/python"; done
# mocks: brev (logged in unless BREV_LOGGED_OUT), ssh (docker ok unless NO_DOCKER; unreachable if NO_SSH), scp
cat > "$T/bin/brev" <<'M'
#!/bin/sh
echo "brev $*" >> "$MOCK_LOG"
[ -n "$BREV_LOGGED_OUT" ] && { echo "not logged in" >&2; exit 1; }
[ "$1" = ls ] && echo "c02-l40s  RUNNING  L40S"
exit 0
M
cat > "$T/bin/ssh" <<'M'
#!/bin/sh
echo "ssh $*" >> "$MOCK_LOG"
[ -n "$NO_SSH" ] && exit 255
case "$*" in *"docker ps"*) [ -n "$NO_DOCKER" ] && exit 1;; esac
exit 0
M
printf '#!/bin/sh\necho "scp $*" >> "$MOCK_LOG"\nexit 0\n' > "$T/bin/scp"
chmod +x "$T/bin/"*
export BREV_BIN="$T/bin/brev" SSH_BIN="$T/bin/ssh" SCP_BIN="$T/bin/scp" MOCK_LOG="$T/mock.log"
: > "$MOCK_LOG"
FAIL=0
ok()   { echo "PASS $1"; }
bad()  { echo "FAIL $1"; FAIL=$((FAIL + 1)); }
expect() {  # <name> <expected rc> <regex or -> <cmd...>
  local name="$1" want="$2" re="$3"; shift 3
  local out; out="$("$@" 2>&1)"; local rc=$?
  if [ "$rc" -eq "$want" ] && { [ "$re" = - ] || grep -Eq -- "$re" <<<"$out"; }; then ok "$name"; else bad "$name (rc=$rc want $want; pattern '$re')"; echo "$out" | tail -5; fi
}
no_calls() { if [ -s "$MOCK_LOG" ]; then bad "$1 (mock was called: $(head -1 "$MOCK_LOG"))"; else ok "$1"; fi; }

# --- 00
expect "00 dry-run: exit 0, table, key MISSING" 0 'GCS team key.*MISSING' "$P/00_check_access.sh" --dry-run
no_calls "00 dry-run calls neither brev ls nor ssh"
echo '{"type":"service_account","client_email":"a@b","private_key":"x"}' > "$TEAM_KEY"
mkdir -p "$T/lo/solution"; echo ok > "$T/lo/solution/JETSON_OK"
expect "00 real, everything present (mocked): exit 0" 0 'all required items OK' "$P/00_check_access.sh"
NO_DOCKER=1 expect "00 real, no docker group: MISSING docker access (organisers), exit 2" 2 'docker access on the Jetson \(organisers\) +MISSING' "$P/00_check_access.sh"
BREV_LOGGED_OUT=1 expect "00 real, brev logged out: exit 2" 2 "brev login" "$P/00_check_access.sh"
NO_SSH=1 expect "00 real, jetson unreachable: exit 2" 2 'Jetson ssh alias.*MISSING' "$P/00_check_access.sh"
rm "$TEAM_KEY"; echo 'not json' > "$TEAM_KEY"
expect "00 bad key file: MISSING" 2 'not a service-account JSON' "$P/00_check_access.sh"
rm "$TEAM_KEY"

# --- 10
: > "$MOCK_LOG"
expect "10 real without key: MISSING + exit 2" 2 '^MISSING: the team.s read key' "$P/10_fetch_episodes.sh"
expect "10 dry-run without key: exit 0" 0 'dry-run done' "$P/10_fetch_episodes.sh" --dry-run

# --- every stage has a working --dry-run (exit 0, nothing executed)
for s in 10_fetch_episodes.sh 20_to_lerobot.sh 30_synth_on_brev.sh 40_train_c2_yolox.sh 41_train_c1.sh 42_train_act.sh 50_build_engines_jetson.sh 60_deploy_jetson.sh 70_run_cell.sh; do
  expect "$s --dry-run" 0 'dry-run done' "$P/$s" --dry-run --instance c02-l40s
done
expect "50 --cpu-fallback --dry-run" 0 'dry-run done' "$P/50_build_engines_jetson.sh" --dry-run --cpu-fallback
expect "60 --stop --dry-run" 0 'docker rm -f c02-server' "$P/60_deploy_jetson.sh" --dry-run --stop
no_calls "dry-runs never call brev, ssh or scp"

# --- real runs refuse cleanly with exit 2
expect "20 real, no episodes: exit 2" 2 '^MISSING: complete episodes' "$P/20_to_lerobot.sh"
expect "30 real, no instance: exit 2" 2 'MISSING: the Brev instance name' "$P/30_synth_on_brev.sh"
BREV_LOGGED_OUT=1 expect "30 real, brev logged out: exit 2, says brev login" 2 'brev login' "$P/30_synth_on_brev.sh" --instance c02-l40s
expect "41 real, no datasets: exit 2" 2 'MISSING: C1 datasets' "$P/41_train_c1.sh" --instance c02-l40s
expect "42 real, no lerobot dataset: exit 2" 2 'MISSING: the LeRobot dataset' "$P/42_train_act.sh" --instance c02-l40s
expect "40 real, no data: exit 2" 2 'MISSING: COCO training data' "$P/40_train_c2_yolox.sh" --instance c02-l40s
expect "41 unknown instance name: exit 2" 2 "named 'nope'" "$P/41_train_c1.sh" --instance nope
mkdir -p "$T/lo/models/c1"; touch "$T/lo/models/c1/c1.onnx"
expect "50 real, onnx there, no TRT_IMAGE: exit 2" 2 'MISSING: env TRT_IMAGE' "$P/50_build_engines_jetson.sh"
rm -f "$T/lo/solution/JETSON_OK"
expect "60 real without the organisers' OK: exit 2" 2 "organisers' OK" "$P/60_deploy_jetson.sh"
echo ok > "$T/lo/solution/JETSON_OK"
NO_DOCKER=1 TRT_IMAGE=img expect "50 real, no docker access: exit 2" 2 'docker access on the Jetson \(organisers\)' "$P/50_build_engines_jetson.sh"
expect "70 real without CELL_TOKEN: exit 2" 2 'MISSING: env CELL_TOKEN' env -u CELL_TOKEN "$P/70_run_cell.sh"

# --- run_all
expect "run_all --from 60 --dry-run runs only 60 and 70" 0 'all stages finished' "$P/run_all.sh" --from 60 --dry-run --instance c02-l40s
out="$("$P/run_all.sh" --from 60 --dry-run --instance c02-l40s 2>&1)"; grep -q '===== 50_' <<<"$out" && bad "run_all --from 60 must skip 50" || ok "run_all --from 60 skips 50"
expect "run_all real stops at the first MISSING (10), exit 2" 2 'STOP at 10_fetch_episodes.sh rc=2' "$P/run_all.sh" --from 10 --instance c02-l40s
out="$("$P/run_all.sh" --from 10 --instance c02-l40s 2>&1)"; grep -q '===== 11_' <<<"$out" && bad "run_all must not go past the failed stage" || ok "run_all does not run later stages after a MISSING"
expect "run_all --dry-run, all stages" 0 'all stages finished' "$P/run_all.sh" --dry-run --instance c02-l40s

echo; [ "$FAIL" -eq 0 ] && echo "ALL PASSED" || echo "$FAIL FAILED"
exit "$FAIL"
