#!/usr/bin/env bash
# Use the standard probe objects and the existing FP64 CAS DF kernels. The
# combined input otherwise shares one Ozaki switch for RHF and CASSCF.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
build=$(cd "$1" && pwd)
diag=$(cd "$2" && pwd)
src=$build/src
mkdir "$3"
cd "$3"
python3 -B "$here/../../short_probe.py" solver >original.cc
cmp original.cc "$diag/solver.cc"
python3 -B - <<'PY'
from pathlib import Path
s = Path('original.cc').read_text()
line = '    options = gpu::CasGpuOptions::parse(*gpu_opt);'
assert s.count(line) == 1
Path('solver.cc').write_text(s.replace(line, line + '\n    options.ozaki2 = false;  // strict CAS DF only'))
PY
for key in CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
  "-I$build" "-I$repo" -c solver.cc -o solver.o
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o strict "$src/main.o" "$diag/dispatch.o" solver.o \
  "$src/.libs/static.o" "$src/cuda_df.o" "$src/cuda_integrals.o" "$src/cuda_scf.o" "$diag/ci_diagnostics.o" \
  -Wl,--start-group "${archives[@]}" "$src/cuda_backend.o" -Wl,--end-group "${LIBS[@]}"
