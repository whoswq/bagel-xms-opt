#!/bin/bash
set -euo pipefail
root=${1:?cluster root}
target=${2:-probe}
cuda=${CUDA_PATH:-"$root/deps/cu129"}
gm=${GEMMUL8_ROOT:-"$root/deps/GEMMul8"}
if [[ $target == hvp ]]; then
    # Use the repository's actual pair and trial kernels with direct_cc=false.
    source_file="$root/next/src/multi/casscf/cuda/resident.cuh"
    sed -n '/^__global__ void cas_pair_rhs/,/^#ifdef BAGEL_GEMMUL8/{ /^#ifdef BAGEL_GEMMUL8/!p; }' \
        "$source_file" > resident_ops.cuh
    [[ $(grep -c '^__global__ void cas_' resident_ops.cuh) == 4 ]]
fi
"$cuda/bin/nvcc" -O3 -std=c++20 -arch="${CUDA_ARCH:-native}" -ccbin="${NVCC_CCBIN:-g++-12}" \
    -I"$PWD" -I"$root/next" -I"$gm/include" -L"$cuda/lib64" "$(dirname "$0")/$target.cu" \
    "$gm/lib/libgemmul8.a" -lcublas -lcublasLt -o "$target"
