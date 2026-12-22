#!/usr/bin/env bash
# Compile an isolated solver and run the complete orbital loop on one GPU.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'Usage: bash full.sh CUDA_BUILD NEW_DIRECTORY GPU_LOCK CPU_LIST JOB_BYTES' >&2
  exit 2
fi
dpp=$(cd "$(dirname "$0")" && pwd)
gpu=$(realpath -e "$1")
lock=$(realpath -m "$3")
cores=$4
budget=$5
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || { echo 'Select one GPU index' >&2; exit 2; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export I_MPI_FABRICS=shm I_MPI_PIN=0 OMP_STACKSIZE=1G OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export GUGA_TRIAL_FP32=${GUGA_TRIAL_FP32:-1} GUGA_TRANSFER_PCT=${GUGA_TRANSFER_PCT:-45}
export GUGA_ADAPT=1 GUGA_RDM_AUTO=1
if [[ -n ${GUGA_POOL_DIR:-} ]]; then
  GUGA_POOL_DIR=$(realpath -m "$GUGA_POOL_DIR")
fi
mkdir "$2"
cd "$2"
ulimit -c 0
bounded() { python3 -B "$dpp/limit.py" "$budget" taskset -c "$cores" "$@"; }
bounded bash "$dpp/build.sh" "$PWD/worker" "$gpu" > setup.log
bounded bash "$dpp/build_oz.sh" "$gpu" ./overlap overlap.cu >> setup.log
bounded c++ -O3 -std=c++17 "$dpp/model.cc" -o model >> setup.log
bounded bash "$dpp/build_step.sh" "$gpu" step continuous.py >> setup.log
ln -s "$dpp/cycle.py" cycle.py
python3 -B "$dpp/full_input.py"
exec 9>>"$lock"
flock -n 9 || { echo 'GPU reserved' >&2; exit 1; }
gpu_pids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z $gpu_pids ]] || { echo 'GPU already in use' >&2; exit 1; }
driver=(step/step full.json)
if [[ ${GUGA_PERSIST:-0} == 1 ]]; then
  driver=(python3 -B "$dpp/resident.py" "${driver[@]}")
fi
bounded "${driver[@]}" > job.log 2>&1
grep '^GUGA_CONVERGED ' job.log
grep '^exit_code=0 ' job.log
