#!/usr/bin/env bash
# Run one fresh replay on the visible GPU, respecting the caller's CPU mask.
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 || ( $# -eq 5 && $5 != --recovery ) ||
      -z ${CUDA_VISIBLE_DEVICES:-} || $CUDA_VISIBLE_DEVICES == *,* ]]; then
  echo 'Usage: CUDA_VISIBLE_DEVICES=... bash run.sh ABCD CAS_EXECUTABLE NEW_RUN_DIR GPU_LOCK [--recovery]' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
control=$(realpath "$1/gpu/D")
app=$(realpath "$2")
lock=$(realpath -m "$4")
threads=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 I_MPI_FABRICS=shm
mkdir "$3"
cd "$3"
mkdir snapshots
python3 -B "$here/prepare.py" input.json --input "$control/input.json" "${@:5}"
sha256sum "$app" input.json > before.sha256
exec 9>"$lock"
flock 9
date -Is
/usr/bin/time -f "%e %M" -o time.txt "$app" input.json >run.log 2>&1
date -Is
grep -q '^ABCD_FINAL ' run.log
cmp initial.bin "$control/initial.bin"
cmp snapshots/overlap.bin "$control/snapshots/overlap.bin"
sha256sum run.log initial.bin snapshots/{final.mo,final.ci,alpha.txt,beta.txt,overlap.bin} > after.sha256
touch success
