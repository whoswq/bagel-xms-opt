#!/usr/bin/env bash
# Link the instrumented ABCD dispatch with native tensor export enabled.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: bash build_native.sh CUDA_BUILD NEW_OUTPUT_DIR" >&2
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
cuda=$(dirname "$(dirname "$(realpath "$(command -v "${NVCC[0]}")")")")
python3 -B "$here/export_native.py" >export.cc
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
  "-I$build" "-I$here/../abcd" "-I$repo" "-I$cuda/include" -c export.cc -o dispatch.o
"${NVCC[@]}" -O3 -Xcompiler=-fPIC "${NVCCFLAGS[@]}" "-I$repo" "-I$src" \
  -c "$here/../abcd/gpu_white.cu" -o white.o
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o export "$src/main.o" "$src/.libs/static.o" \
  dispatch.o white.o "$src/cuda_integrals.o" "$src/cuda_scf.o" \
  "$src/cuda_ci.o" "$src/cuda_backend.o" -Wl,--start-group "${archives[@]}" \
  -Wl,--end-group -lcrypto -lcusolver "${LIBS[@]}"
sha256sum export
