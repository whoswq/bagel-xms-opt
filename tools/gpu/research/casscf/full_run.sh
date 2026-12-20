#!/usr/bin/env bash
# Run from the full_inputs.py output directory with a short_probe executable.
# The caller selects eight physical cores with taskset and sets CUDA_VISIBLE_DEVICES.
set -eu
exe=$(realpath "$1")
shift
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_STACKSIZE=1G OMP_MAX_ACTIVE_LEVELS=2
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
if (( $# == 0 )); then
    set -- */prepare
fi
fail=0
for arg in "$@"; do
    name=${arg%/prepare}
    echo "$(date -Iseconds) $name"
    if ! (cd "$name/prepare" && "$exe" input.json >run.log 2>&1 &&
          grep -q 'SCF iteration converged' run.log && test -s start.archive); then
        echo "$name failed during RHF" >&2
        fail=1
        continue
    fi
    order=(cpu gpu)
    case "$name" in
        oxazole|nitromethane|stilbene-dz) order=(gpu cpu) ;;
    esac
    for side in "${order[@]}"; do
        path=$name/$side
        echo "$(date -Iseconds) $path"
        if (cd "$path" && /usr/bin/time -f '%e %U %S %M %x' -o time.txt "$exe" input.json >run.log 2>&1 &&
            grep -q 'Second-order optimization converged' run.log && grep -q 'METHOD: CASSCF' run.log); then
            grep -E 'METHOD: CASSCF|\[CASOPT_PROF\]' "$path/run.log" | cut -c1-67
        else
            tail -6 "$path/run.log" | cut -c1-140
            fail=1
        fi
    done
    cmp "$name/cpu/initial.bin" "$name/gpu/initial.bin" || fail=1
done
exit "$fail"
