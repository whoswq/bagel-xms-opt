#!/usr/bin/env bash
# Single-device reproduction from a prepared orbital packet. Host limit
# includes RAM outside the solver. GPU jobs on the same device share a lock.
set -euo pipefail
if [[ $# != 6 ]]; then
  echo "Usage: bash run.sh CUDA_BUILD INPUT_DIR_OR_DASH NEW_DIRECTORY GPU_LOCK CPU_LIST JOB_BYTES" >&2
  exit 2
fi
dpp=$(cd "$(dirname "$0")" && pwd)
gpu=$(realpath -e "$1")
packet=$2
if [[ $packet != - ]]; then packet=$(realpath -e "$packet"); fi
lock=$(realpath -m "$4")
cores=$5
budget=$6
tile=${GUGA_TILE_ROWS:-262144}
if [[ ${GUGA_ADAPT:-0} == 1 ]]; then
  tile=${GUGA_TILE_ROWS:-131072}
  if [[ ${GUGA_MODE:-fp64} == oz ]]; then
    export GUGA_RDM_AUTO=${GUGA_RDM_AUTO:-1}
  fi
fi
mkdir "$3"
cd "$3"
ulimit -c 0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export I_MPI_FABRICS=shm I_MPI_PIN=0 OMP_STACKSIZE=1G OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo "Select one GPU" >&2; exit 2; }
bounded() { python3 -B "$dpp/limit.py" "$budget" taskset -c "$cores" "$@"; }
bounded bash -c 'python3 -B "$1/capacity.py" > capacity.json' _ "$dpp" > setup.log
bounded bash "$dpp/build.sh" "$PWD/probe" "$gpu" >> setup.log
bounded bash "$dpp/build_step.sh" "$gpu" step >> setup.log
bounded bash "$dpp/build_oz.sh" "$gpu" ./oz >> setup.log
bounded c++ -O3 -std=c++17 "$dpp/model.cc" -o model >> setup.log
exec 9>>"$lock"
flock 9
gpu_pids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z $gpu_pids ]] || { echo 'GPU already in use' >&2; exit 1; }
if [[ $packet == - ]]; then
  bounded python3 -B "$dpp/inputs.py" >> setup.log
  bounded step/step seed.json > gpu.log 2>&1
  grep -q 'GPU active integral export complete' gpu.log
else
  for f in cpu.json gpu.json active.bin ref.archive; do ln -s "$(realpath -e "$packet/$f")" "$f"; done
fi
bounded ./model 16 active.bin > model.log
bounded python3 -B "$dpp/guess.py" >> model.log
if [[ ${GUGA_MODE:-fp64} == oz ]]; then
  bounded ./oz active.bin "$tile" > oz.log 2>&1
  grep -q '^mods=13 .* failed=0 ' oz.log
  extra=(oz)
else
  extra=()
fi
bounded ./probe 16 active.bin "$tile" "${GUGA_SPACE:-14}" 100 guess.bin "${extra[@]}" > ci.log 2>&1
if [[ ${GUGA_PLAN_ONLY:-0} == 1 ]]; then cat ci.log; exit 0; fi
bounded python3 -B "$dpp/orbital.py" . > rdm.log
bounded step/step gpu-step.json > gpu-step.log 2>&1
grep -q 'DPP_STEP\|Second-order optimization converged' gpu-step.log
bounded python3 -B "$dpp/handoff.py" . > handoff.log
if [[ ${GUGA_WARM:-0} == 1 ]]; then
  # For a restart optionally request only the measured on-device capacity.
  # The probe checks both budgets again after allocating its workspaces.
  warm_space=${GUGA_WARM_SPACE:-${GUGA_SPACE:-14}}
  if [[ $warm_space == resident ]]; then
    warm_space=$(awk '
      /^n=/ {for(i=1;i<=NF;i++) if ($i ~ /^states=/) roots=substr($i,8)+0}
      /^host_free_budget=/ {for(i=1;i<=NF;i++) if ($i ~ /^resident=/) columns=substr($i,10)+0}
      END {if (!roots || columns<3*roots || columns%roots) exit 1; print columns/roots-1}
    ' ci.log)
  fi
  mkdir warm
  cd warm
  ln -s ../solution.bin roots.bin
  ln -s ../next.bin active.bin
  ln -s ../next.archive ref.archive
  ln -s ../cpu.json cpu.json
  bounded ../probe 16 active.bin "$tile" "$warm_space" 100 roots.bin "${extra[@]}" > ci.log 2>&1
  bounded python3 -B "$dpp/orbital.py" . > rdm.log
  bounded ../step/step gpu-step.json > gpu-step.log 2>&1
  grep -q 'DPP_STEP\|Second-order optimization converged' gpu-step.log
  bounded python3 -B "$dpp/handoff.py" . > handoff.log
fi
