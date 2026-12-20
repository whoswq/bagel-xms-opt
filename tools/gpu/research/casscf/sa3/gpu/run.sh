#!/usr/bin/env bash
# Run a complete spectral GPU calculation inside a fresh output directory.
set -euo pipefail
if [[ $# != 4 || -z ${CUDA_VISIBLE_DEVICES:-} || $CUDA_VISIBLE_DEVICES == *,* ]]; then
  echo 'Usage: CUDA_VISIBLE_DEVICES=... bash run.sh EXECUTABLE INPUT_JSON NEW_RUN_DIR GPU_LOCK' >&2
  exit 2
fi
exe=$(realpath "$1")
input=$(realpath "$2")
lock=$(realpath -m "$4")
threads=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 I_MPI_FABRICS=shm
mkdir "$3"
cd "$3"
mkdir snapshots
cp "$input" input.json
python3 -B - <<'PY'
import json
import shutil
from pathlib import Path

cas = json.loads(Path("input.json").read_text())["bagel"][-1]
if "abcd_mo" in cas:
    shutil.copyfile(cas["abcd_mo"], "seed.bin")
PY
sha256sum "$exe" input.json >before.sha256
exec 9>"$lock"
flock 9
trap 'echo $? >exit.txt' EXIT
/usr/bin/time -f "%e %M" -o run.time "$exe" input.json >run.log 2>&1
grep -q 'Second-order optimization converged.' run.log
grep -q '^ABCD_FINAL ' run.log
if grep -q 'EXCEPTION RAISED' run.log; then exit 2; fi
files=(run.log initial.bin snapshots/{final.mo,final.ci,alpha.txt,beta.txt})
if [[ $(python3 -c 'import json;print(json.load(open("input.json"))["bagel"][-1]["nstate"])') == 3 ]]; then
  files+=(final.bin snapshots/overlap.bin)
fi
sha256sum "${files[@]}" >after.sha256
