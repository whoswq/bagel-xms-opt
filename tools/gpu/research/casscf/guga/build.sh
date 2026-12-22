#!/usr/bin/env bash
# Reuse the probe's exact driver, solver, and library inputs.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "Usage: bash build.sh CUDA_BUILD CONTROL_PROBE_DIR NEW_DIR auto|implicit|graph|packed|pair|fast|split|guard|verify|wide|choice|limited|trial-VARIANT" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
src=$(cd "$1/src" && pwd)
control=$(cd "$2" && pwd)
mkdir "$3"
cd "$3"
for key in NVCC NVCCFLAGS CXX CXXFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
python3 -B "$here/overlay.py" paths >emit.cuh
if [[ $4 == trial-* ]]; then
  python3 -B "$here/trials/generate.py" "${4#trial-}" >ci.cu
elif [[ $4 == choice || $4 == limited ]]; then
  python3 -B "$here/choice/overlay.py" "$4" >ci.cu
elif [[ $4 == wide ]]; then
  python3 -B "$here/wide/overlay.py" >ci.cu
else
  python3 -B "$here/overlay.py" "$4" >ci.cu
fi
"${NVCC[@]}" -O3 -Xcompiler=-fPIC "${NVCCFLAGS[@]}" "-I$repo" "-I$here" -I. \
  -DBAGEL_CI_DIAGNOSTICS "-I$here/../checks" "-I$repo/src/multi/casscf/cuda/ci" \
  -c ci.cu -o graph.o
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
backend="$src/cuda_backend.o"
if [[ $4 == trial-*+df || $4 == trial-*+median ]]; then
  python3 -B "$here/trials/df/overlay.py" "${4##*+}" >df.cu
  "${NVCC[@]}" -O3 -Xcompiler=-fPIC "${NVCCFLAGS[@]}" "-I$repo" "-I$here" -I. -c df.cu -o df.o
  backend=df.o
fi
if [[ -f "$src/libbagel_cuda.a" ]]; then archives+=("$src/libbagel_cuda.a"); fi
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o probe "$src/main.o" "$control/dispatch.o" \
  "$control/solver.o" "$src/.libs/static.o" "$src/cuda_df.o" "$src/cuda_integrals.o" \
  "$src/cuda_scf.o" graph.o -Wl,--start-group "$backend" "${archives[@]}" \
  -Wl,--end-group "${LIBS[@]}"
