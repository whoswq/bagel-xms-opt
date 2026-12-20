#!/bin/bash
set -euo pipefail
root=${1:?cluster root}
cuda=${CUDA_PATH:-"$root/deps/cu129"}
gm=${GEMMUL8_ROOT:-"$root/deps/GEMMul8"}
"$cuda/bin/nvcc" -O3 -std=c++20 -arch="${CUDA_ARCH:-native}" -ccbin="${NVCC_CCBIN:-g++-12}" \
    -I"$root/next" -I"$gm/include" -L"$cuda/lib64" "$(dirname "$0")/probe.cu" \
    "$gm/lib/libgemmul8.a" -lcublas -lcublasLt -o probe
