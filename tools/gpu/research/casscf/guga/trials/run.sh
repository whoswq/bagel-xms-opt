#!/usr/bin/env bash
# Usage: bash run.sh CUDA_BUILD TABLES TABLE14 NEW_DIR GPU_LOCK FOUR_CPUS EIGHT_CPUS
# The optional --large also launches the matched SA3-CAS(14,14) benchmark.
set -euo pipefail
if [[ $# != 7 && $# != 8 ]] || [[ $# == 8 && $8 != --large ]]; then
  echo "Usage: bash run.sh CUDA_BUILD TABLES TABLE14 NEW_DIR GPU_LOCK FOUR_CPUS EIGHT_CPUS [--large]" >&2
  exit 2
fi
trials=$(cd "$(dirname "$0")" && pwd)
here=$(cd "$trials/.." && pwd)
bench="$here/../stable"
build=$1 tables=$2 table=$3 work=$4 lock=$5 four=$6 eight=$7
unset BAGEL_TRIAL_CI_MIB BAGEL_TRIAL_MIB BAGEL_GUGA_CI_MIB
export CUDA_VISIBLE_DEVICES=0
mkdir "$work"
bash "$here/../../build.sh" "$build" "$work/control" probe
build_ci() {
  bash "$here/build.sh" "$build" "$work/control" "$work/$1" trial-"$2"
}
build_ci split split
build_ci recycle split+recycle
build_ci csf split+csf
build_ci kernels split+kernels
build_ci median split+median
build_ci df split+df
ln -s df "$work/plain"
ln -s df "$work/joint"
ln -s df "$work/balance"
build_ci combo split+kernels+recycle+csf
build_ci group5 split+group5+recycle+csf
for n in dz rpsb6 naphthalene; do
  threads=$four
  if [[ $n == dz ]]; then threads=$eight; fi
  taskset -c "$threads" python3 -B "$bench/run.py" "$work/control/probe" "$tables" "$work/ref" --backend cpu --cases "$n"
done

trial() {
  local variant=$1 mode=$2 name=$3 threads=$four
  if [[ $name == dz || $name == ox ]]; then threads=$eight; fi
  taskset -c "$threads" python3 -B "$trials/launch.py" "$mode" "$work/$variant/probe" "$tables" "$work/runs-$variant-$mode" --backend gpu --repeat 1 --cases "$name" --lock "$lock"
}

for i in 1 2 3 4 5; do
  order=(strict adaptive)
  if (( i%2==0 )); then order=(adaptive strict); fi
  for m in "${order[@]}"; do
    trial split "$m" dz
    if (( i<=3 )); then trial split "$m" rpsb6; fi
  done
done
for v in recycle csf kernels group5; do
  trial "$v" strict dz
  trial "$v" strict rpsb6
done
for i in 1 2 3 4 5; do trial median strict dz; done
for i in 1 2 3 4 5; do
  trial combo adaptive dz
  if ((i<=3)); then trial combo adaptive rpsb6; fi
  if ((i<=2)); then trial recycle strict rpsb6; fi
  if ((i<=4)); then trial recycle strict dz; fi
done
trial split strict naphthalene
for n in naphthalene rpsb6; do
  if [[ "$n" == naphthalene ]]; then export BAGEL_TRIAL_MIB=9728; reserve=1232; else export BAGEL_TRIAL_MIB=19200; reserve=10580; fi
  for tag in plain joint; do
    export BAGEL_TRIAL_CI_MIB=0
    if [[ "$tag" == joint ]]; then export BAGEL_TRIAL_CI_MIB=$reserve; fi
    trial "$tag" strict "$n"
  done
  if [[ $n == rpsb6 ]]; then
    claim=$(python3 -B "$trials/df/balance.py" "$work"/runs-{plain,joint}-strict/"$n"-gpu-1/run.log)
    export BAGEL_TRIAL_CI_MIB=$claim
    trial balance strict "$n"
  fi
done
unset BAGEL_TRIAL_MIB BAGEL_TRIAL_CI_MIB
bash "$trials/kernels/fixed.sh" "$build" "$tables" "$work/kernel-fixed" "$lock"
bash "$trials/kernels/fixed.sh" "$build" "$tables" "$work/kernel-groups" "$lock" group
python3 -B "$trials/collect.py" "$work" "$work/samples.json" \
  split-strict:dz,rpsb6,naphthalene \
  split-adaptive:dz,rpsb6 \
  recycle-strict:dz,rpsb6 \
  csf-strict:dz,rpsb6 \
  kernels-strict:dz,rpsb6 \
  median-strict:dz \
  plain-strict:naphthalene,rpsb6 \
  joint-strict:naphthalene,rpsb6 \
  balance-strict:rpsb6 \
  combo-adaptive:dz,rpsb6 \
  group5-strict:dz,rpsb6
python3 -B "$trials/summary.py" "$work" --save "$work/checks.json"
if [[ ${8:-} == --large ]]; then
  bash "$here/avas14/run.sh" "$build" "$table" "$work/avas14" "$lock" "$eight"
fi
