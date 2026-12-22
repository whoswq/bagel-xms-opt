#!/usr/bin/env bash
# Run the matched AVAS baseline and the separate fixed-vector checks.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: bash run.sh CUDA_BUILD TABLE14 NEW_DIR GPU_LOCK EIGHT_CORES" >&2
  exit 2
fi
g=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$g/../../../../.." && pwd)
build=$1
table=$2
out=$3
lock=$4
cores=$5
mkdir "$out"
export CUDA_VISIBLE_DEVICES=0
c++ -O3 -std=c++17 -DGUGA_WIDE "$g/check_paths.cc" -o "$out/check"
taskset -c "$cores" "$out/check" "$table" | tee "$out/checked.txt"
bash "$g/../../build.sh" "$build" "$out/control" probe
bash "$g/build.sh" "$build" "$out/control" "$out/wide" trial-wide+csf
taskset -c "$cores" python3 -B "$g/avas14/matched.py" "$out/wide/probe" "$table" "$out/run" --lock "$lock"
python3 -B "$g/avas14/check.py" --single stream "$out/run" "$out/report.json"
nvcc -O3 -arch=native -ccbin="${CXX_HOST:-g++}" -std=c++20 -Xcompiler=-fopenmp \
    -I"$repo" -I"$g" "$g/wide/check.cu" -o "$out/verify" -lcublas
OMP_NUM_THREADS=8 flock "$lock" taskset -c "$cores" "$out/verify" "$table" | tee "$out/operators.txt"
