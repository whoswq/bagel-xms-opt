#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
for key in NVCC NVCCFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$1/src/Makefile")"
done
gpu_libs=()
for lib in "${LIBS[@]}"; do
  if [[ $lib == *gemmul8* ]]; then gpu_libs+=("$lib"); fi
done
source_file=${3:-oz.cu}
"${NVCC[@]}" -O3 "${NVCCFLAGS[@]}" -I"$repo" "$here/$source_file" \
  "${gpu_libs[@]}" -lcublasLt -lcublas -o "$2"
