#!/bin/bash
# Run under taskset on the cluster, from any directory.
set -euo pipefail
root=$(realpath "${1:?cluster root}")
here=$(dirname "$(realpath "$0")")
python=${PYTHON:-"$root/gpu4study/py/bin/python"}
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
out=$(mktemp -d "$root/ozaki-replay.XXXXXX")
echo "Output $out"
cd "$out"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
"$python" -B "$here/prepare.py" "$root/sa3-1220/large/refined/expanded.npz" .

bash "$here/build.sh" "$root" probe
bash "$here/build.sh" "$root" hvp

"${CXX:-g++-12}" -O3 -mfma -ffp-contract=off -std=c++17 "$here/check_reference.cc" -o check_reference
./check_reference "$root" > reference.txt
"$python" -B "$here/orbital.py" "$root" setup

for stage in white hvp response casscf; do
    echo "Queued $stage"
    bash "$here/run.sh" "$root" "$stage" > "$stage.txt" 2>&1
    if [[ $stage == hvp || $stage == response ]]; then
        "$python" -B "$here/orbital.py" "$root" "$stage" > "$stage.json"
    fi
done
"$python" -B "$here/report.py" . > results.json
echo "Completed scan in $out/results.json"
