#!/usr/bin/env bash
# Reuse an already validated molecular input, model guess and CRT build.
set -euo pipefail
if (( $# != 6 )); then
  echo 'Usage: bash preview.sh PROBE ACTIVE GUESS GPU_LOCK CPU_LIST JOB_BYTES' >&2
  exit 2
fi
dir=$(cd "$(dirname "$0")" && pwd)
probe=$(realpath -e "$1")
active=$(realpath -e "$2")
guess=$(realpath -e "$3")
cores=$5
limit=$6
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || exit 2
exec 9>>"$4"
flock -n 9 || { echo 'Device already reserved' >&2; exit 1; }
gpu_pids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z $gpu_pids ]] || { echo 'GPU already in use' >&2; exit 1; }
export GUGA_ADAPT=1 GUGA_PLAN_ONLY=1
preview() {
  local label=$1
  shift
  echo "case=$label${*:+ $*}"
  env "$@" python3 -B "$dir/limit.py" "$limit" taskset -c "$cores" \
    "$probe" 16 "$active" "${GUGA_TILE_ROWS:-131072}" 14 100 "$guess" oz
}
preview default
preview shared_link GUGA_H2D_BPS=2000000000 GUGA_D2H_BPS=2000000000
preview no_pin GUGA_PIN_BYTES=0
preview gpu_cap GUGA_GPU_BYTES=19000000000
preview host_cap GUGA_HOST_BYTES=16000000000
preview no_spill GUGA_TRANSFER_PCT=0
