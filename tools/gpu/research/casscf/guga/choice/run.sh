#!/usr/bin/env bash
# New directory only. One physical GPU, one lock, no production changes.
set -euo pipefail
if [[ $# != 6 ]]; then
  echo "Usage: bash run.sh CUDA_BUILD TABLES NEW_DIR GPU_LOCK FOUR_CPUS EIGHT_CPUS" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")/.." && pwd)
bench="$here/../stable"
build=$1 tables=$2 work=$3 lock=$4 four=$5 eight=$6
unset BAGEL_GUGA_CI_MIB
mkdir "$work"
bash "$here/../../build.sh" "$build" "$work/control" probe
for variant in auto pair split choice limited; do
  bash "$here/build.sh" "$build" "$work/control" "$work/$variant" "$variant"
done
# Independent CSF references are only for terminal and trajectory checks.
for name in fulvene watertz naphthalene ox dz rpsb6; do
  cpus=$four
  if [[ $name == dz ]]; then cpus=$eight; fi
  taskset -c "$cpus" python3 -B "$bench/run.py" "$work/control/probe" "$tables" "$work/ref" \
    --cases "$name" --backend cpu
done

run_case() {
  local v=$1 cpus=$2
  shift 2
  taskset -c "$cpus" python3 -B "$bench/run.py" "$work/$v/probe" "$tables" "$work/runs-$v" --cases "$@" --backend gpu --repeat 1 --lock "$lock"
}

for pass in 1 2 3 4 5; do
  order=(auto pair split)
  if ((pass%2==0)); then order=(split pair auto); fi
  for v in "${order[@]}"; do
    names=(fulvene watertz)
    if ((pass<=3)); then names+=(naphthalene); fi
    run_case "$v" "$four" "${names[@]}"
    run_case "$v" "$eight" ox
  done
done
for pass in 1 2 3 4 5; do
  order=(auto pair split)
  if ((pass%2==0)); then order=(split pair auto); fi
  for v in "${order[@]}"; do
    run_case "$v" "$eight" dz
  done
done
for pass in 1 2 3; do
  order=(auto split)
  if ((pass%2==0)); then order=(split auto); fi
  for v in "${order[@]}"; do run_case "$v" "$four" rpsb6; done
done
run_case choice "$four" fulvene watertz naphthalene
run_case choice "$eight" ox dz
for pass in 1 2 3 4 5; do
  if ((pass>1)); then
    names=(fulvene watertz)
    if ((pass<=3)); then names+=(naphthalene); fi
    run_case choice "$four" "${names[@]}"
    run_case choice "$eight" ox dz
  fi
  if ((pass<=3)); then run_case choice "$four" rpsb6; fi
done
budget_case() {
  local name=$1 mib=$2 tag=$3 kind=$4
  BAGEL_GUGA_CI_MIB=$mib taskset -c "$four" python3 -B "$bench/run.py" "$work/$kind/probe" "$tables" "$work/runs-$tag" --cases "$name" --backend gpu --repeat 1 --lock "$lock"
}
for pass in 1 2 3 4 5; do
  order=(limited modest tight floor)
  if ((pass%2==0)); then order=(floor tight modest limited); fi
  for tag in "${order[@]}"; do
    case "$tag" in
      limited|modest) small=215; large=1800 ;;
      floor|tight) small=190; large=1024 ;;
    esac
    case "$tag" in
      limited|floor) kind=limited ;;
      modest|tight) kind=choice ;;
    esac
    budget_case watertz "$small" "$tag" "$kind"
    if ((pass<=3)); then budget_case naphthalene "$large" "$tag" "$kind"; fi
  done
done
run_report() {
  local file=$1 variants=$2 cases=$3
  python3 -B "$here/report.py" "$work" "$work/$file.json" --variants $variants --cases $cases --cpu "$work/ref"
}
run_report small 'auto pair split' 'fulvene watertz naphthalene ox dz'
run_report large 'auto split' 'rpsb6'
run_report decision 'choice' 'fulvene watertz naphthalene ox dz rpsb6'
run_report pressure 'limited modest floor tight' 'watertz naphthalene'
python3 -B "$here/choice/summary.py" "$work"
