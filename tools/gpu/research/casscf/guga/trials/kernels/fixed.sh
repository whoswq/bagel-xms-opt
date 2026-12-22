#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 && ( $# != 5 || ${5:-} != group ) ]]; then
  echo "Usage: bash fixed.sh CUDA_BUILD TABLES NEW_DIR GPU_LOCK [group]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
guga=$(cd "$here/../.." && pwd)
repo=$(cd "$guga/../../../../.." && pwd)
src=$(cd "$1/src" && pwd)
mkdir "$3"
for key in NVCC NVCCFLAGS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
{
  if [[ ${5:-} == group ]]; then echo '#define GUGA_GROUP'; fi
  echo '#include "trials/kernels/fixed.cuh"'
} >"$3/fixed.cu"
"${NVCC[@]}" -O3 "${NVCCFLAGS[@]}" -I"$repo" -I"$guga" "$3/fixed.cu" \
  -lcublasLt -lcublas -o "$3/fixed"
for spec in 8 10-10 12-12; do
  flock "$4" stdbuf -oL "$3/fixed" "$2/cas$spec.bgcsf" >"$3/$spec.txt"
  python3 -B "$here/summary.py" "$3/$spec.txt"
done
