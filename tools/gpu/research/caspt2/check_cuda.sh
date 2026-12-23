#!/usr/bin/env bash
# Run under the caller's device lock. Link the same CUDA objects as BAGEL.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: bash check_cuda.sh CUDA_BUILD NEW_OUTPUT_DIR" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
src=$(cd "$1/src" && pwd)
mkdir "$2"
cd "$2"

# As in ../build.sh these are space-separated flags from the Linux build.
for key in CXX CPPFLAGS LDFLAGS LIBS NVCCFLAGS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
build_check() {
  local name=$1
  shift
  "${CXX[@]}" -std=c++17 -O2 "${CPPFLAGS[@]}" -I"$repo" "$@" \
    "${LDFLAGS[@]}" "${LIBS[@]}" -o "$name"
}
run_check() {
  local name=$1
  shift
  echo "Running $name"
  "./$name" "$@" 2>&1 | tee "$name.log"
}
build_check gram "$here/../nevpt2/checks/check_gram.cc" "$src/cuda_nevpt2_gram.o"
build_check fock "$here/check_fock.cc" "$src/cuda_caspt2_fock.o"
build_check ozaki "$here/check_ozaki.cc" "$src/cuda_caspt2_k2ext.o"
build_check deci "$here/check_deci.cc" "$src/cuda_caspt2_deci.o"
build_check subspace "$here/check_subspace.cc" "$src/cuda_caspt2.o"
build_check residual "$here/check_residual.cc" "$src/cuda_caspt2.o" "$src/cuda_caspt2_residual.o"

run_check gram
run_check fock
if [[ " ${NVCCFLAGS[*]} " == *" -DBAGEL_GEMMUL8 "* ]]; then
  run_check ozaki --require-ozaki
else
  echo "GEMMul8 disabled, checking FP64 fallback only"
  run_check ozaki
fi
run_check deci
run_check subspace
run_check residual
if [[ " ${NVCCFLAGS[*]} " == *" -DBAGEL_CUSOLVER "* ]]; then
  build_check denom "$here/check_denom.cc" "$src/cuda_caspt2_denominator.o"
  run_check denom
else
  echo "cuSOLVER disabled, skipping the denominator check"
fi
