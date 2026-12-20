#!/usr/bin/env bash
# Run a fresh, instrumented molecule -> RHF -> SA2-CASSCF calculation.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 || -z ${CUDA_VISIBLE_DEVICES:-} || $CUDA_VISIBLE_DEVICES == *,* ]]; then
  echo "Usage: CUDA_VISIBLE_DEVICES=... bash run.sh CAS_EXECUTABLE NEW_RUN_DIR GPU_LOCK [--cumulative]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
app=$(realpath "$1")
lock=$(realpath -m "$3")
threads=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 I_MPI_FABRICS=shm
mkdir "$2"
cd "$2"
mkdir snapshots
python3 -B "$here/compare.py" input "${@:4}" >input.json
sha256sum "$app" input.json >before.sha256
exec 8>"$lock"
flock 8
trap 'echo "$?" >exit.txt' EXIT
/usr/bin/time -f "%e %M" -o run.time "$app" input.json >run.log 2>&1
grep -q 'CUDA_CAS_SPECTRAL representation=whitened metric=identity moduli=20' run.log
grep -q 'CUDA_HANDOFF .*reuse_whitened=1 raw_host_bytes=0' run.log
grep -q 'CUDA_CAS_LEASE .*host_copy=0 prewhitened=1' run.log
grep -q 'ABCD_FINAL ' run.log
grep -q 'Second-order optimization converged.' run.log
if grep -q 'EXCEPTION RAISED' run.log; then exit 2; fi
sha256sum run.log initial.bin snapshots/{final.mo,final.ci,alpha.txt,beta.txt} >after.sha256
