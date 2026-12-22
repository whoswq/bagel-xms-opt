#!/usr/bin/env bash
# Each sample starts a fresh process. Keep incomplete logs on failure.
set -euo pipefail
root=$(pwd)
exe=$(realpath "$1")
inputs=$(realpath "$2")
out=$3
threads=$4
repeat=$5
shift 5
mkdir "$out"
out=$(realpath "$out")
export I_MPI_PIN=0 I_MPI_FABRICS=shm MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" BAGEL_NUM_THREADS="$threads"
export OMP_STACKSIZE=256M OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
ulimit -c 0
echo "threads=$threads repeat=$repeat" > "$out/environment"
echo "MKL_CBWR=${MKL_CBWR:-unset} MKL_ENABLE_INSTRUCTIONS=$MKL_ENABLE_INSTRUCTIONS" >> "$out/environment"
grep -m1 'model name' /proc/cpuinfo >> "$out/environment"
for ((r=1;r<=repeat;r++)); do
  for key in "$@"; do
    dest=$out/$key.$r
    mkdir "$dest"
    cp "$inputs/$key.json" "$dest/input.json"
    cd "$dest"
    targets=$(python3 -c 'import json; print(len(json.load(open("input.json"))["bagel"][-1]["grads"]))')
    test "$targets" -gt 0
    start=$(date +%s%N)
    rc=0
    timeout "${RESPONSE_TIMEOUT:-300}" "$exe" input.json >run.log 2>&1 || rc=$?
    end=$(date +%s%N)
    printf '%s %s %s\n' "$rc" "$start" "$end" > sample
    echo "$key.$r rc=$rc wall_ms=$(((end-start)/1000000))"
    grep -E '^(CAS_RESPONSE|CAS_RESPONSE_STAGE) ' run.log || true
    if [ "$rc" != 0 ] || grep -q 'ERROR:' run.log || [ "$(grep -c '^CAS_DERIVATIVE ' run.log)" != "$targets" ]; then
      tail -10 run.log
      echo "$key.$r failed" >> "$out/failures"
    fi
    cd "$root"
  done
done
test ! -f "$out/failures"
