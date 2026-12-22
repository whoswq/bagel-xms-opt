#!/usr/bin/env bash
# Run from an initialized BAGEL build environment with an empty output dir.
# Choose physical CPUs for each width on the test host.
set -euo pipefail
if [[ $# != 6 ]]; then
  echo "Usage: bash molecules.sh CUDA_BUILD TABLES NEW_DIR GPU_LOCK FOUR_CPUS EIGHT_CPUS" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
stable="$here/../stable"
build=$1
tables=$2
work=$3
lock=$4
four=$5
eight=$6
mkdir "$work"
bash "$here/../../build.sh" "$build" "$work/control" probe
for variant in auto implicit graph packed pair; do
  bash "$here/build.sh" "$build" "$work/control" "$work/$variant" "$variant"
done
for name in watertz naphthalene rpsb6 dz; do
  cpus=$four
  if [[ $name == dz ]]; then cpus=$eight; fi
  taskset -c "$cpus" python3 -B "$stable/run.py" "$work/control/probe" "$tables" "$work/base" \
    --cases "$name" --backend cpu --lock "$lock"
done
run_gpu() {
  local variant=$1 cpus=$2
  shift 2
  taskset -c "$cpus" python3 -B "$stable/run.py" "$work/$variant/probe" "$tables" "$work/runs-$variant" \
    --cases "$@" --backend gpu --repeat 1 --lock "$lock"
}
for pass in 1 2 3 4 5; do
  order=(auto implicit graph)
  if ((pass%2==0)); then order=(graph implicit auto); fi
  for variant in "${order[@]}"; do
    cases=(watertz)
    if ((pass<=3)); then
      cases+=(naphthalene)
      if [[ $variant != implicit ]]; then cases+=(rpsb6); fi
    fi
    run_gpu "$variant" "$four" "${cases[@]}"
  done
done
for variant in packed pair; do
  for pass in 1 2 3 4 5; do
    cases=(watertz)
    if ((pass<=3)); then cases+=(naphthalene); fi
    run_gpu "$variant" "$four" "${cases[@]}"
  done
done
for pass in 1 2 3 4 5; do
  order=(auto pair graph)
  if ((pass%2==0)); then order=(graph pair auto); fi
  for variant in "${order[@]}"; do
    run_gpu "$variant" "$eight" dz
  done
done
python3 -B "$here/report.py" "$work" "$work/molecules.json"
