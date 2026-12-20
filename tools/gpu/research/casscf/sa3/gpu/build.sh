#!/usr/bin/env bash
# Build a diagnostic driver using a complete CUDA build.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo 'Usage: bash build.sh CUDA_BUILD NEW_OUTPUT_DIR [full|seed|cpu|sa2|seed2]' >&2
  exit 2
fi
mode=${3:-full}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
build=$(cd "$1" && pwd)
src=$build/src
mkdir "$2"
cd "$2"
for key in NVCC CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
case "$mode" in
  full|seed|cpu) python3 -B "$here/solver.py" >solver.cc ;;
  sa2|seed2) python3 -B -c 'import runpy,sys; print(runpy.run_path(sys.argv[1])["solver"]())' "$here/../../abcd/generate.py" >solver.cc ;;
  *) echo "Unknown build mode $mode" >&2; exit 2 ;;
esac
compile=("${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H "-I$build" "-I$repo")
"${compile[@]}" -c solver.cc -o solver.o
if [[ "$mode" == seed || "$mode" == seed2 || "$mode" == cpu ]]; then
  cuda=$(dirname "$(dirname "$(realpath "$(command -v "${NVCC[0]}")")")")
  options=()
  if [[ "$mode" == cpu ]]; then options+=(--cpu); fi
  python3 -B "$here/../seeds/dispatch.py" "${options[@]}" >dispatch.cc
  "${compile[@]}" "-I$cuda/include" -c dispatch.cc -o dispatch.o
  LIBS+=(-lcrypto)
else
  "${compile[@]}" -c "$repo/src/run_bagel.cc" -o dispatch.o
fi
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o measure "$src/main.o" "$src/.libs/static.o" \
  dispatch.o solver.o "$src/cuda_df.o" "$src/cuda_integrals.o" "$src/cuda_scf.o" \
  "$src/cuda_ci.o" "$src/cuda_backend.o" -Wl,--start-group "${archives[@]}" \
  -Wl,--end-group -lcusolver "${LIBS[@]}"
sha256sum solver.cc solver.o dispatch.o measure >build.sha256
