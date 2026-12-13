#!/usr/bin/env bash
# Build Kosma's headless M3T tracker (m3t_port_tracker) at a pinned commit of DLR-RM/3DObjectTracking (MIT licence, verified 2026-12-13).
#
#   build_m3t.sh docker [--host <ssh alias>]   build the image `m3t-port-tracker:<pin>` (here, or on a host such as vision-servo-l40s)
#   build_m3t.sh native                        cmake + make on this machine (needs the apt packages listed below)
#
# Why docker is the default: the dependencies (Eigen, GLEW, GLFW, OpenCV with dev headers, cmake, Xvfb) are not installed on the laptop nor on
# the Brev instance, and a container keeps them off both (no apt on the host, no GPU used). Needs docker on the build machine.
# apt packages for `native`: cmake g++ libeigen3-dev libglew-dev libglfw3-dev libopencv-dev libomp-dev xvfb libgl1-mesa-dri
# The binary uses -march=native: build and run on the same CPU type.
# Needs the team code export (fetch_team_code.sh): local-only/team-export/m3t/perception/m3t_app (Kosma's app and the xfeatures2d patch).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK="$(cd "$HERE/../../../../.." && pwd)"
M3T_COMMIT="${M3T_COMMIT:-f02106186a1e756450226b3b793e309506817c58}"   # master 2025-05-21 (merge of PR 66, "CMake: OMP is required")
APP_SRC="${M3T_APP_SRC:-$TASK/local-only/team-export/m3t/perception/m3t_app}"
MODE="${1:-docker}"; shift || true
HOST=""
while [ $# -gt 0 ]; do case "$1" in --host) HOST="$2"; shift 2;; *) echo "unknown arg $1"; exit 2;; esac; done
[ -f "$APP_SRC/CMakeLists.txt" ] || { echo "m3t_app not found in $APP_SRC: run fetch_team_code.sh first"; exit 1; }
IMAGE="m3t-port-tracker:${M3T_COMMIT:0:12}"

stage_context() {
  CTX="$(mktemp -d)"
  cp "$HERE/m3t/Dockerfile" "$HERE/m3t/entrypoint.sh" "$CTX/"
  cp -r "$APP_SRC" "$CTX/m3t_app"
  rm -rf "$CTX/m3t_app/build"
  cp "$APP_SRC/m3t_no_xfeatures2d.patch" "$CTX/"
}

case "$MODE" in
  docker)
    stage_context
    if [ -z "$HOST" ]; then
      docker build --build-arg M3T_COMMIT="$M3T_COMMIT" -t "$IMAGE" "$CTX"
    else
      # throw-away build dir on the host, one image, nothing else on the host is touched; --cpus keeps GPU/CPU jobs of other users alive
      RD="m3t-build-$$"
      ssh "$HOST" "mkdir -p ~/$RD" && tar -C "$CTX" -cf - . | ssh "$HOST" "tar -C ~/$RD -xf -"
      # the build is long (apt + compile, minutes): start it in tmux on the host and follow the log, never a blocking ssh (rule 007)
      ssh "$HOST" "tmux new -d -s m3t-build 'cd ~/$RD && docker build --memory 8g --cpu-quota 400000 --build-arg M3T_COMMIT=$M3T_COMMIT -t $IMAGE . > ~/$RD/build.log 2>&1; echo DONE-m3t-build rc=\$? >> ~/$RD/build.log'"
      echo "build running on $HOST in tmux m3t-build; log: ssh $HOST 'tail -n 20 ~/$RD/build.log' (ends with DONE-m3t-build rc=N); remove ~/$RD afterwards"
      rm -rf "$CTX"; exit 0
    fi
    rm -rf "$CTX"
    echo "built image $IMAGE (host: ${HOST:-local}); run: docker run --rm -v <dir>:/work $IMAGE config.yaml"
    ;;
  native)
    BUILD="${M3T_BUILD_DIR:-$TASK/local-only/m3t-build}"
    mkdir -p "$BUILD" && cd "$BUILD"
    [ -d 3DObjectTracking ] || git clone https://github.com/DLR-RM/3DObjectTracking.git
    git -C 3DObjectTracking checkout "$M3T_COMMIT"
    git -C 3DObjectTracking apply --check "$APP_SRC/m3t_no_xfeatures2d.patch" 2>/dev/null && git -C 3DObjectTracking apply "$APP_SRC/m3t_no_xfeatures2d.patch" || echo "(patch already applied)"
    rm -rf m3t_app && cp -r "$APP_SRC" m3t_app && mkdir -p m3t_app/build && cd m3t_app/build
    cmake .. -DM3T_DIR="$BUILD/3DObjectTracking/M3T" -DCMAKE_BUILD_TYPE=Release
    make -j"$(nproc)" m3t_port_tracker
    echo "built $BUILD/m3t_app/build/m3t_port_tracker (run it as: xvfb-run -a m3t_port_tracker config.yaml)"
    ;;
  *) echo "usage: $0 docker [--host H] | native"; exit 2;;
esac
