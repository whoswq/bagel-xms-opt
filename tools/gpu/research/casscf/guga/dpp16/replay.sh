#!/usr/bin/env bash
# Compare numerical modes using a single archived CI orbital packet. Reuse
# the executables from full.sh. Never use one mode's solution as another's guess.
set -euo pipefail
if [[ $# != 6 ]]; then
  echo 'Usage: bash replay.sh FULL_DIR MACRO_DIR NEW_DIRECTORY GPU_LOCK CPU_LIST JOB_BYTES' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
job=$(realpath -e "$1")
packet=$(realpath -e "$2")
lock=$(realpath -m "$4")
cores=$5
budget=$6
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || { echo 'Select one GPU index' >&2; exit 2; }
if [[ -n ${GUGA_POOL_DIR:-} ]]; then
  GUGA_POOL_DIR=$(realpath -m "$GUGA_POOL_DIR")
fi
export GUGA_ADAPT=1 GUGA_RDM_AUTO=1 GUGA_TRANSFER_PCT=${GUGA_TRANSFER_PCT:-25}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
tol=$(awk -F= '/^target_rms=/{print $2}' "$packet/ci.log")
export GUGA_CI_TOL=${GUGA_CI_TOL:-${tol:-1e-10}}
for item in "$job/worker" "$job/overlap" "$packet/active.bin" "$packet/cpu.json"; do
  test -r "$item"
done
if [[ ${GUGA_COLD:-0} == 1 ]]; then
  # A resident run may not have saved the parent vectors for this step.
  modes=(cold)
  test -x "$job/model" && test -r "$packet/solution.bin" || {
    echo 'Cold verification needs the model generator and a saved solution' >&2
    exit 1
  }
else
  modes=(base fast ritz)
  guess=guess.bin
  if [[ -e $packet/roots.bin ]]; then guess=roots.bin; fi
  test -r "$packet/$guess" || { echo 'Replay needs the original guess or saved parent vectors' >&2; exit 1; }
fi
mkdir "$3"
cd "$3"
ulimit -c 0
bounded() { python3 -B "$here/limit.py" "$budget" taskset -c "$cores" "$@"; }
exec 9>>"$lock"
flock -n 9 || { echo 'GPU reserved' >&2; exit 1; }
gpu_pids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z $gpu_pids ]] || { echo 'GPU already in use' >&2; exit 1; }
for mode in "${modes[@]}"; do
  mkdir "$mode"
  (
    cd "$mode"
    export GUGA_TRIAL_FP32=1 GUGA_TRIAL_PASSES=1
    case "$mode" in
      base) export GUGA_TRIAL_FP32=0 ;;
      ritz|cold) export GUGA_TRIAL_PASSES=2 ;;
    esac
    ln -s "$packet/active.bin" "$packet/cpu.json" .
    reference=../base/solution.bin
    if [[ $mode == cold ]]; then
      guess=guess.bin
      reference=$packet/solution.bin
      bounded "$job/model" 16 active.bin > model.log
      bounded python3 -B "$here/guess.py" > guess.log
    else
      ln -s "$packet/$guess" .
    fi
    bounded "$job/worker" 16 active.bin "${GUGA_TILE_ROWS:-131072}" "${GUGA_SPACE:-14}" 100 "$guess" oz > ci.log 2>&1
    bounded python3 -B "$here/orbital.py" . > rdm.log
    if [[ $mode != base ]]; then
      bounded "$job/overlap" 34763300 "$reference" solution.bin > overlap.log
    fi
  )
done
python3 -B - "$here" "$packet" "${modes[@]}" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from audit_schedule import field, checked
from analyze_full import inspect
from summary import compare

reference=None
if sys.argv[3]=='cold':
    log=Path(sys.argv[2])/'ci.log'
    reference=inspect(log,field(log.read_text(),'target_rms'))
for name in sys.argv[3:]:
    p=Path(name)
    log=p/'ci.log'
    value=inspect(log,field(log.read_text(),'target_rms'))
    if checked(p/'rdm.log')!=30:
        raise ValueError('Missing density checks')
    if reference is None:
        reference=value
    else:
        diff=compare(reference,value)
        overlap=(p/'overlap.log').read_text()
        retained=field(overlap,'mean_retained')
        rows=[row.split('weight=')[0].split() for row in overlap.splitlines() if 'weight=' in row]
        if (diff['failed'] or not abs(retained-1)<1.e-8 or len(rows)!=5 or
            any(len(r)!=5 or not abs(abs(float(r[i]))-1)<1.e-8 for i,r in enumerate(rows))):
            raise ValueError(f'Check state ordering and energies: {diff}, {retained=}')
        print(diff)
    print(name,value['wall_s'],value['rms'])
PY
