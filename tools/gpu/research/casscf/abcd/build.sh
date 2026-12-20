#!/usr/bin/env bash
# Build a separate study driver against a complete BAGEL CUDA build.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Usage: bash build.sh CUDA_BUILD NEW_OUTPUT_DIR' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
build=$(cd "$1" && pwd)
src=$build/src
mkdir "$2"
cd "$2"
for key in NVCC NVCCFLAGS CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
for unit in dispatch solver; do
  python3 -B "$here/generate.py" "$unit" > "$unit.cc"
  "${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
    "-I$build" "-I$here" "-I$repo" -c "$unit.cc" -o "$unit.o"
done
"${NVCC[@]}" -O3 -Xcompiler=-fPIC "${NVCCFLAGS[@]}" "-I$repo" "-I$src" \
  -c "$here/gpu_white.cu" -o gpu_white.o
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o cas "$src/main.o" "$src/.libs/static.o" \
  dispatch.o solver.o gpu_white.o "$src/cuda_integrals.o" "$src/cuda_scf.o" \
  "$src/cuda_ci.o" "$src/cuda_backend.o" -Wl,--start-group "${archives[@]}" \
  -Wl,--end-group -lcrypto -lcusolver "${LIBS[@]}"
sha256sum cas
