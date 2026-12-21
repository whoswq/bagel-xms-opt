#!/usr/bin/env bash
# Build a separate diagnostic executable with a single write after convergence.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
build=$(cd "$1" && pwd)
diag=$(cd "$2" && pwd)
strict=$(cd "$3" && pwd)
src=$build/src
mkdir "$4"
cd "$4"
python3 -B - "$strict/solver.cc" <<'PY'
from pathlib import Path
import sys
src = Path(sys.argv[1]).read_text()
marker = '        converged = true;'
assert src.count(marker)==1
Path("solver.cc").write_text(src.replace(marker,marker+"""
        {
          ofstream final_mo;
          final_mo.exceptions(ios::badbit | ios::failbit);
          final_mo.open("converged.bin", ios::binary);
          final_mo.write(reinterpret_cast<const char*>(coeff_->data()), coeff_->size()*sizeof(double));
          final_mo.close();
        }"""))
PY
for key in CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
  "-I$build" "-I$repo" -c solver.cc -o solver.o
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o snapshot "$src/main.o" "$diag/dispatch.o" solver.o \
  "$src/.libs/static.o" "$src/cuda_df.o" "$src/cuda_integrals.o" "$src/cuda_scf.o" "$diag/ci_diagnostics.o" \
  -Wl,--start-group "${archives[@]}" "$src/cuda_backend.o" -Wl,--end-group "${LIBS[@]}"
