#!/usr/bin/env bash
# Compile the external-RDM test or the continuous solver in a private build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
build=$(cd "$1" && pwd)
src=$build/src
mkdir "$2"
cd "$2"
for key in CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
python3 -B "$here/${3:-orbital_driver.py}" > step.cc
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
  "-I$build" "-I$repo" -c step.cc -o step.o
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
archives+=("$src/libbagel_cuda.a")
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o step "$src/main.o" "$src/.libs/run_bagel.o" step.o \
  "$src/.libs/static.o" "$src/cuda_df.o" "$src/cuda_integrals.o" "$src/cuda_scf.o" "$src/cuda_ci.o" \
  -Wl,--start-group "$src/cuda_backend.o" "${archives[@]}" -Wl,--end-group "${LIBS[@]}"
