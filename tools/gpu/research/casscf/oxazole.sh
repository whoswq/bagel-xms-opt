#!/usr/bin/env bash
# Usage: taskset -c 0-7 bash oxazole.sh /path/to/efn /path/to/cas12-10.bgcsf NEW_DIR
# Append --energy /path/to/production/BAGEL for only CASSCF energy and scheduling checks.
# Select one device with CUDA_VISIBLE_DEVICES and its physical id with MONITOR_GPU.
set -euo pipefail
exe=$(realpath "$1")
if [[ ${4:-} == --energy ]]; then
    production=$(realpath "$5")
    test -x "$production" || exit 2
fi
table=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
test -x "$exe" && test -s "$table" || exit 2
mkdir "$3"
cd "$3"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_STACKSIZE=1G OMP_MAX_ACTIVE_LEVELS=2
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
python3 -B "$here/full_inputs.py" fixtures
mkdir prepare
cp fixtures/oxazole/prepare/input.json prepare/
ln -s "$table" prepare/cas12-10.bgcsf
ln -s "$table" cas12-10.bgcsf
(cd prepare && "$exe" input.json >run.log 2>&1 && test -s start.archive)

measure_oxazole() (
    cd "$1"
    ln -s ../cas12-10.bgcsf .
    nvidia-smi -i "${MONITOR_GPU:-0}" --query-gpu=timestamp,utilization.gpu,power.draw,memory.used \
        --format=csv,noheader,nounits -lms 100 >monitor.csv &
    local monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    /usr/bin/time -f '%e %U %S %M %x' -o time.txt "$exe" input.json >run.log 2>&1
    grep 'METHOD:' run.log
)
if [[ ${4:-} == --energy ]]; then
    python3 -B "$here/oxazole_energy.py" --prepare .
    for kind in cpu gpu adaptive prod prod_adaptive prod_small implicit legacy; do
        (
            names=("$kind")
            case "$kind" in
                gpu|adaptive|prod|prod_adaptive) names=("$kind"{1..5}) ;;
            esac
            if [[ $kind == prod* ]]; then exe=$production; fi
            if [[ $kind != cpu ]]; then export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0; fi
            if [[ $kind == implicit || $kind == legacy ]]; then export BAGEL_CAS_H=implicit; fi
            if [[ $kind == legacy ]]; then
                export BAGEL_CAS_DAVIDSON=0 BAGEL_CAS_GRAM=0 BAGEL_CAS_SCHUR_FAST=0
                export BAGEL_CAS_SCHUR_RHS=0 BAGEL_CUDA_SIGMA_CSR=legacy
            fi
            for name in "${names[@]}"; do
                mkdir "$name"
                cp "$kind.json" "$name/input.json"
                measure_oxazole "$name"
            done
        )
    done
    python3 -B "$here/oxazole_energy.py" . --csv oxazole_energy.csv >oxazole_energy.json
    exit
fi
for side in gpu cpu; do
    mkdir "efn_$side"
    python3 -B "$here/oxazole.py" "$side" > "efn_$side/input.json"
    measure_oxazole "efn_$side"
done
for side in cpu1 final1 final2 final3 cpu2; do
    kind=gpu
    if [[ $side == cpu* ]]; then kind=cpu; fi
    mkdir "$side"
    cp "fixtures/oxazole/$kind/input.json" "$side"
    measure_oxazole "$side"
done
python3 -B "$here/oxazole.py" report . --csv oxazole.csv >oxazole.json
