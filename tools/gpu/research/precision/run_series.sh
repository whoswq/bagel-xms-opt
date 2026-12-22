#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Serial replay of the precision experiments on one allocated device.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash run_series.sh CPU_BUILD CUDA_BUILD NEW_WORKDIR" >&2
  exit 2
fi
: "${CUDA_VISIBLE_DEVICES:?Expose one available GPU before running}"
if [[ $CUDA_VISIBLE_DEVICES == *,* ]]; then echo "Select one GPU" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
cpu=$(cd "$1" && pwd)/src/BAGEL
cuda=$(cd "$2" && pwd)
gpu=$cuda/src/BAGEL
test -x "$cpu" && test -x "$gpu" || { echo "Build CPU and CUDA BAGEL first" >&2; exit 2; }
setup=$(realpath "${BAGEL_RHF_SETUP:?Set BAGEL_RHF_SETUP to archived reproduce/inputs/setup.json}")
mkdir "$3"
cd "$3"
out=$PWD
mkdir columns logs
python3 -B "$here/series.py" --setup "$setup" inputs inputs
bash "$here/../build.sh" "$cuda" full full_product
bash "$here/../build.sh" "$cuda" spec spectral_cpu
python3 -B "$here/refined_cpu.py" --build "$cuda" refined
python3 -B "$here/refine_control.py" "$cuda" refine
export I_MPI_FABRICS=shm I_MPI_PIN=0 OPENBLAS_NUM_THREADS=1 OMP_STACKSIZE=1G
export OMP_MAX_ACTIVE_LEVELS=2 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
unset BAGEL_PROBE_REFINE BAGEL_PROBE_REFINEMENTS

launch() {
  local log=$1 threads=$2 cores=${CORES4:-8-11}
  if [[ $threads == 8 ]]; then cores=${CORES8:-0-7}; fi
  shift 2
  echo "$log"
  OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads taskset -c "$cores" "$@" >"logs/$log.log" 2>&1
}

for k in oxdz ox napdz nap tpe; do
  sample=()
  if [[ $k != ox* ]]; then sample=(--sample); fi
  launch "$k-product" 4 full/full_product "inputs/$k-cpu.json" "columns/$k.csv" "${sample[@]}"
  for mode in native gpu g14 g20; do
    launch "$k-$mode" 4 "$gpu" "inputs/$k-$mode.json"
  done
  for repeat in 2 3; do
    for mode in gpu native; do
      launch "$k-$mode-$repeat" 4 "$gpu" "inputs/$k-$mode.json"
    done
  done
  for count in 0 1 auto; do
    launch "$k-ref$count" 4 env BAGEL_PROBE_REFINEMENTS="$count" refine/refine_control "inputs/$k-gpu.json"
  done
  threads=(4)
  if [[ $k == nap ]]; then threads=(4 8); fi
  if [[ $k == tpe ]]; then threads=(8); fi
  for t in "${threads[@]}"; do
    launch "$k-cpu$t" "$t" "$cpu" "inputs/$k-cpu.json"
    launch "$k-spec$t" "$t" spec/spectral_cpu "inputs/$k-spec.json"
    launch "$k-corr$t" "$t" refined/refined_cpu "inputs/$k-spec.json"
    if [[ $k == nap ]]; then
      for repeat in 2 3; do launch "$k-cpu$t-$repeat" "$t" "$cpu" inputs/nap-cpu.json; done
    fi
  done
done
for t in 4 1; do
  launch "ox$t-product" "$t" full/full_product inputs/ox-cpu.json "columns/ox$t.csv" --sample
done
python3 -B "$here/series.py" --setup "$setup" collect "$out" series.json
mkdir products
for table in columns/*.csv; do gzip -nc "$table" >"products/${table##*/}.gz"; done
echo "Results in $out"
