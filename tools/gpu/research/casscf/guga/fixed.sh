#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash fixed.sh TABLES NEW_DIR GPU_LOCK" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
mkdir "$2"
python3 -B "$here/overlay.py" paths >"$2/emit.cuh"
nvcc -O3 -std=c++20 -ccbin="${CXX_HOST:-g++}" -arch=native -I"$repo" -I"$2" \
  "$here/check.cu" -lcublas -o "$2/check"
for spec in 8 10-10 12-12; do
  flock "$3" "$2/check" "$1/cas$spec.bgcsf" >"$2/$spec.txt"
  tail -1 "$2/$spec.txt"
done
