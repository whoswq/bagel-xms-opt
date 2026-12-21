#!/bin/bash
# Run from the directory containing probe, coeff.bin, mode.bin and gradient.bin.
set -euo pipefail
root=$(realpath "${1:?cluster root}")
stage=${2:?casscf, white, hvp or response}
gpu=0
export CUDA_VISIBLE_DEVICES=$gpu
export LD_LIBRARY_PATH="${CUDA_PATH:-"$root/deps/cu129"}/lib64:${LD_LIBRARY_PATH:-}"
exec 9>"$root/.gpu${gpu}.lock"
flock 9
active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
if [[ -n $active ]]; then
    echo "GPU already busy" >&2
    exit 2
fi
nvidia-smi -i "$gpu" --query-gpu=name,driver_version,memory.total,memory.used --format=csv
date -u +%FT%TZ
if [[ $stage == hvp || $stage == response ]]; then
    ./hvp "$root" "$stage"
else
    ./probe "$root" "$stage"
fi
date -u +%FT%TZ
