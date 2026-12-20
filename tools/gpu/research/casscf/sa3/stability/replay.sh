#!/usr/bin/env bash
# Replay only the CPU diagnostics. Run on an already populated study directory.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo 'Usage: bash replay.sh cluster_root new_output_directory' >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
common=$root/stability-1220
abc=$root/abcd-1220
sa3=$root/sa3-1220
table=$root/cas-iter/cas8.bgcsf
python=$root/gpu4study/py/bin/python

mkdir -p "$2"
cd "$2"
(
    cd "$common"
    sha256sum --check <<'CHECKSUMS'
0b5763c22ffd54ba34dfef98fa6344cde97761799f2c28a36d94b3d42604b086  L.bin
8ad05e481fe02212995746e0e5fe65487294ec48ad9e51993cf79998e41898ce  S.bin
abac16b69533e43dacb5385d7efa9bd8a2bf1c3d1056d88b9466964d1c54ecb9  H.bin
f04b29523525034fb3d8ac166a2243aca59b2453c23fb84d7bf71e782fcdb522  enuc.bin
CHECKSUMS
)
full=$sa3/gpu/full
for trial in "$abc"/cpu/{C,D} "$full" "$sa3"/seeds/{C,D}; do
    for part in alpha beta; do
        cmp "$abc/cpu/C/snapshots/$part.txt" "$trial/snapshots/$part.txt"
    done
done

export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES=""
run_python() { taskset -c 0-7 "$python" -u -B "$src/$1.py" "${@:2}"; }

run_python test_sa3 "$table"
run_python stationary "$common" "$table" "$full" full --check >full.log
for k in C D; do
    run_python stationary "$common" "$table" "$sa3/seeds/$k" "seed$k" --check >"seed$k.log"
done
run_python crossing "$common" "$table" "$full" >crossing.json
run_python crossing "$common" "$table" "$full" --raw >raw.json
OPENBLAS_NUM_THREADS=2 run_python track "$common" "$full" "$sa3"/seeds/{C,D} >track.json
run_python pairs "$abc" "$common" "$table" fixed/{full,seedC,seedD}.npz >pairs.json
run_python report . >results.json
