#!/usr/bin/env bash
# Export only the common CPU DF tensor. This driver never starts a CAS or SCF.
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
for key in CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
python3 -B "$here/export.py" >export.cc
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
    "-I$build" "-I$here/../abcd" "-I$repo" -c export.cc -o dispatch.o
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o export "$src/main.o" "$src/.libs/static.o" \
  dispatch.o "$src/cuda_df.o" "$src/cuda_integrals.o" "$src/cuda_scf.o" \
  "$src/cuda_ci.o" "$src/cuda_backend.o" -Wl,--start-group "${archives[@]}" \
  -Wl,--end-group -lcrypto -lcusolver "${LIBS[@]}"
