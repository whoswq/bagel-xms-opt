#!/usr/bin/env bash
# CPU control using an archived CPU RHF frame but freshly built AO and DF integrals.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo 'Usage: bash cpu.sh DRIVER ABCD_CPU_D_INPUT OUTPUT CPU_LOCK' >&2
    exit 2
fi
exe=$(realpath "$1")
input=$(realpath "$2")
lock=$(realpath -m "$4")
threads=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G
export CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 I_MPI_FABRICS=shm
mkdir "$3"
cd "$3"
mkdir snapshots
python3 -B - "$input" <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
cas = data['bagel'][-1]
if not cas['abcd_spectral'] or cas['nstate']!=2 or cas['nact']!=8 or cas['casscf_opt'].get('gpu'):
    raise ValueError('Expected the ABCD CPU spectral eight-orbital SA2 input')
cas['nstate']=3
Path('input.json').write_text(json.dumps(data,indent=2))
PY
sha256sum "$exe" input.json >before.sha256
exec 9>"$lock"
flock 9
trap 'echo $? >exit.txt' EXIT
date -Is
/usr/bin/time -f "%e %M" -o run.time "$exe" input.json >run.log 2>&1
grep -q 'Second-order optimization converged.' run.log
grep -q '^ABCD_FINAL ' run.log
grep -q '^ABCD_WHITE ' run.log
if grep -q 'EXCEPTION RAISED' run.log; then exit 2; fi
sha256sum run.log initial.bin final.bin snapshots/{final.mo,final.ci,alpha.txt,beta.txt,overlap.bin} >after.sha256
date -Is
