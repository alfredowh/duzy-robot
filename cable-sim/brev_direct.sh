#!/usr/bin/env bash
# Continue a prepared run on its existing VM using OpenSSH for all data transfers.
set -euo pipefail
cd "$(dirname "$0")"
name=${1:-}
[[ $name =~ ^wrist-[0-9]+-[0-9]+$ ]] || { echo "Usage: $0 wrist-<timestamp>-<number>"; exit 2; }
# Keep archive and remote work directory keyed by run, independently of VM.
vm=${2:-$name}
[[ $# -le 2 && $vm =~ ^wrist-[0-9]+-[0-9]+$ ]] || { echo "Usage: $0 RUN [VM]"; exit 2; }
org=alfredowijaya-6e2f59-hq
epochs=${EPOCHS:-300}
[[ $epochs =~ ^[1-9][0-9]{0,5}$ ]] || exit 2
cd "correction_data/$name"
exec 9>launcher.lock
flock -n 9 || { echo "The old launcher is still active. Wait for it to exit."; exit 1; }
sha256sum -c input.sha256
read -r digest file <input.sha256
[[ $digest =~ ^[0-9a-f]{64}$ && $file == input.tar ]] || exit 1
options=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=20 -o ServerAliveCountMax=6)
shell() { ssh "${options[@]}" "$vm" "$@"; }
control() { timeout 60 brev --org "$org" "$@"; }
ready() { timeout 25 ssh "${options[@]}" "$vm" 'nvidia-smi -L' | grep 'GPU 0:'; }
if ! ready; then
    echo "Refreshing SSH config. The previous launcher may have stopped this VM."
    control refresh || true
    if ! ready; then
        control start "$vm" --detached || true
        for i in {1..40}; do
            sleep 15
            control refresh || true
            if ready; then break; fi
            if (( i==40 )); then echo "Check $vm in Brev. SSH unavailable."; exit 1; fi
        done
    fi
fi
# Do not overwrite another job or stop a VM that is already training.
status=$(shell "cd ~; if test -s $name/results.sha256; then echo done; elif test -d $name; then echo exists; else echo new; fi")
case "$status" in
    new|done) ;;
    *) echo "Remote ~/$name exists without verified results. Check it before retrying."; exit 1 ;;
esac
stop_vm() {
    local rc=$?
    trap - EXIT INT TERM HUP
    for attempt in 1 2 3; do
        if control stop "$vm"; then exit "$rc"; fi
        sleep 10
    done
    echo "Stop unconfirmed. Check $vm in Brev." >&2
    exit 1
}
trap stop_vm EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if [[ $status == new ]]; then
    echo "Uploading $name/input.tar to $vm"
    if command -v rsync >/dev/null && shell 'command -v rsync >/dev/null'; then
        rsync --partial --info=progress2 -e "ssh ${options[*]}" input.tar "$vm:$name.tar"
    else
        scp "${options[@]}" input.tar "$vm:$name.tar"
    fi
    shell "set -eu; cd ~; echo '$digest  $name.tar' | sha256sum -c -; mkdir $name; tar -xf $name.tar -C $name; rm $name.tar; cd $name; bash brev_worker.sh $epochs" 2>&1 | tee run.log
fi
for f in results.sha256 results.tar; do
    scp "${options[@]}" "$vm:$name/$f" "$f"
done
sha256sum -c results.sha256
tar -xf results.tar
sha256sum -c results/labels.sha256
echo "Verified results: $PWD/results"
