#!/usr/bin/env bash
# Use the CPU diagnostic driver from sa3/gpu/build.sh, not the standard BAGEL binary.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    echo "Usage: bash run.sh ROOT CPU_DRIVER NEW_RUN_DIR [CONVERGED_FIRST_RUN]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
exe=$(realpath "$2")
args=()
if (( $# == 4 )); then
    args=(--previous "$(realpath "$4")" --refine-tol "${TPE_REFINE_TOL:-5e-12}")
fi
threads=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 I_MPI_FABRICS=shm CUDA_VISIBLE_DEVICES=""
mkdir "$3"
cd "$3"
mkdir snapshots
trap 'echo $? >exit.txt' EXIT
date -Is
python3 -B "$here/reference.py" "$root" "${args[@]}" --input >input.json

/usr/bin/time -f "%e %M" -o run.time "$exe" input.json >run.log 2>&1
grep -q 'Second-order optimization converged.' run.log
grep -q '^ABCD_FINAL ' run.log
grep -q '^ABCD_WHITE ' run.log
if grep -q 'EXCEPTION' run.log; then exit 2; fi

date -Is
