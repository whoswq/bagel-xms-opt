#!/usr/bin/env bash
# Reuse the actual Davidson implementation and the probe definitions it
# depends on. The generated translation unit stays in the scratch directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
ci=$repo/src/multi/casscf/cuda/ci
python3 -B - "$ci/ci.cu" "$1.cu" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_text()
head, tail = source.split('#include "davidson.cuh"')
assert head.count('#ifdef BAGEL_CAS_SOLVER') == 1 and 'namespace ci_rdm' in tail
Path(sys.argv[2]).write_text(head + '#include "davidson.cuh"\n#endif\n} }\n#include <tools/gpu/research/casscf/guga/dpp16/probe.cuh>\n')
PY
if [[ $# == 2 ]]; then
  for key in NVCC NVCCFLAGS LIBS; do
    read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$2/src/Makefile")"
  done
  libs=()
  for lib in "${LIBS[@]}"; do
    if [[ $lib == *gemmul8* ]]; then libs+=("$lib"); fi
  done
  "${NVCC[@]}" -O3 "${NVCCFLAGS[@]}" -I"$repo" -I"$ci" -I"$here" "$1.cu" \
    "${libs[@]}" -lcublasLt -lcublas -lcusolver -o "$1"
else
  nvcc -O3 -ccbin="${CXX_HOST:-g++}" -std=c++20 -arch="${ARCH:-native}" -DBAGEL_CUSOLVER \
    -I"$repo" -I"$ci" -I"$here" "$1.cu" -lcublas -lcusolver -o "$1"
fi
