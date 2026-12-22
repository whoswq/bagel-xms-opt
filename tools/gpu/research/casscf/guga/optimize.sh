#!/usr/bin/env bash
# Rebuild all controls and candidates from one source tree. Process all GPU
# runs serially with the stable driver's device lock. Pin four physical CPUs.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: bash optimize.sh CUDA_BUILD TABLES NEW_DIR GPU_LOCK FOUR_CPUS" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
stable="$here/../stable"
build=$1
tables=$2
work=$3
lock=$4
four=$5
mkdir "$work"
taskset -c "$four" bash "$here/bench.sh" "$build" "$tables" "$work/fixed" "$lock"
python3 -B "$here/bench_report.py" "$work/fixed" >"$work/timing.csv"
bash "$here/../../build.sh" "$build" "$work/control" probe
for variant in auto graph fast split guard verify; do
  bash "$here/build.sh" "$build" "$work/control" "$work/$variant" "$variant"
done
taskset -c "$four" python3 -B "$stable/run.py" "$work/control/probe" "$tables" "$work/base" \
    --cases watertz naphthalene rpsb6 --backend cpu --lock "$lock"
for pass in 1 2 3 4 5; do
  order=(auto split)
  if ((pass<=3)); then order=(auto graph fast split guard verify); fi
  if ((pass%2==0)); then
    reverse=()
    for v in "${order[@]}"; do reverse=("$v" "${reverse[@]}"); done
    order=("${reverse[@]}")
  fi
  for v in "${order[@]}"; do
    cases=()
    if [[ $v == auto || $v == split ]]; then
      cases+=(watertz)
      if ((pass<=3)); then cases+=(naphthalene); fi
    fi
    if ((pass<=3)); then cases+=(rpsb6); fi
    taskset -c "$four" python3 -B "$stable/run.py" "$work/$v/probe" "$tables" "$work/runs-$v" \
        --cases "${cases[@]}" --backend gpu --repeat 1 --lock "$lock"
  done
done
python3 -B "$here/report.py" "$work" "$work/main.json" --variants auto split --cases watertz naphthalene rpsb6
python3 -B "$here/report.py" "$work" "$work/controls.json" --variants graph fast guard verify --cases rpsb6
