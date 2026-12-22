#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "Usage: bash bench.sh CUDA_BUILD TABLES NEW_DIR GPU_LOCK" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
src=$(cd "$1/src" && pwd)
mkdir "$3"
for key in NVCC NVCCFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
gpu_libs=()
for lib in "${LIBS[@]}"; do
  if [[ $lib == *gemmul8* ]]; then gpu_libs+=("$lib"); fi
done
sed -n '/^namespace ci_probe {/,/^} \/\/ namespace ci_probe/p' "$repo/src/multi/casscf/cuda/ci/ci.cu" >"$3/probe.cuh"
{
  echo 'namespace ci_rdm {'
  sed -n '/^__global__ void assemble(/,/^}/p' "$repo/src/multi/casscf/cuda/ci/ci.cu"
  echo '}'
} >>"$3/probe.cuh"
"${NVCC[@]}" -O3 "${NVCCFLAGS[@]}" -I"$repo" -I"$3" "$here/bench.cu" \
  "${gpu_libs[@]}" -lcublasLt -lcublas -o "$3/bench"
for spec in 8 10-10 12-12; do
  flock "$4" stdbuf -oL "$3/bench" "$2/cas$spec.bgcsf" >"$3/$spec.txt"
  grep -E 'setup|median|completed' "$3/$spec.txt"
done
