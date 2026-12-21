#!/usr/bin/env bash
# Link diagnostic drivers against the same libtool archives as a completed CUDA build.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash build.sh CUDA_BUILD NEW_OUTPUT_DIR [packed_cpu|check_deferred|check_whitening|full_product|spectral_cpu|rhf_capture|probe|efn|hvp|trace|native_white|packed_active|crt_switch]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
build=$(cd "$1" && pwd)
src=$build/src
kind=${3:-packed_cpu}
case $kind in
  packed_cpu|check_deferred|check_whitening|full_product|spectral_cpu|rhf_capture|probe|efn|hvp|trace|native_white|packed_active|crt_switch) ;;
  *) echo "Unknown driver $kind" >&2; exit 2;;
esac
mkdir "$2"
cd "$2"
# These are plain, space-separated flags in the project's Linux build.
for key in NVCC NVCCFLAGS CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
compile() {
  "${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
    "-I$build" "${overlay[@]}" "-I$repo" -c "$1" -o "$2"
}
overlay=()
backend=$src/cuda_backend.o
ci=$src/cuda_ci.o
if [[ $kind == packed_cpu || $kind == check_deferred || $kind == check_whitening || $kind == full_product ]]; then
  driver="$here/$kind.cc"
  if [[ $kind == full_product ]]; then driver="$here/precision/full_product.cc"; fi
  compile "$driver" "$kind.o"
  main=("$kind.o")
  if [[ $kind == check_whitening || $kind == full_product ]]; then
    "${NVCC[@]}" -O3 -Xcompiler=-fPIC "${NVCCFLAGS[@]}" "-I$repo" \
      -c "$here/check_whitening.cu" -o whitening_gpu.o
    main+=(whitening_gpu.o)
  fi
elif [[ $kind == spectral_cpu || $kind == rhf_capture ]]; then
  # Resolve RHF symbols before searching libbagel_scf.a. Leave the
  # production executable and its compensated DF reference untouched.
  driver="$here/metric_reference.py"
  if [[ $kind == rhf_capture ]]; then driver="$here/casscf/rhf_orbitals.py"; fi
  python3 -B "$driver" >spectral.cc
  compile spectral.cc spectral.o
  main=("$src/main.o" "$src/.libs/run_bagel.o" spectral.o)
else
  solver=solver
  if [[ $kind == trace ]]; then solver=trace; fi
  python3 -B "$here/casscf/short_probe.py" dispatch >dispatch.cc
  compile dispatch.cc dispatch.o
  if [[ $kind == hvp ]]; then
    python3 -B "$here/casscf/checks/check_hessian.py" overlay
    overlay=(-I"$PWD/overlay")
    compile overlay/solver.cc solver.o
  else
    python3 -B "$here/casscf/short_probe.py" "$solver" >solver.cc
    compile solver.cc solver.o
  fi
  main=("$src/main.o" dispatch.o solver.o)
  # Only the historical comparisons accept the CI kernel overrides.
  # Never overwrite an object in the production build.
  if [[ $kind == probe || $kind == efn ]]; then
    ci="$PWD/ci_diagnostics.o"
    "${NVCC[@]}" -O3 -Xcompiler=-fPIC "${NVCCFLAGS[@]}" "-I$repo" \
      -DBAGEL_CI_DIAGNOSTICS "-I$here/casscf/checks" \
      -c "$repo/src/multi/casscf/cuda/ci/ci.cu" -o "$ci"
  fi
  if [[ $kind == efn ]]; then
    python3 -B "$here/casscf/oxazole.py" probe >force.cc
    compile force.cc force.o
    main+=(force.o)
  fi
  if [[ $kind == native_white || $kind == packed_active || $kind == crt_switch ]]; then
    python3 -B "$here/casscf/short_probe.py" "$kind" >"$kind.cu"
    "${NVCC[@]}" -O3 -Xcompiler=-fPIC "${NVCCFLAGS[@]}" "-I$repo" "-I$src" \
      -c "$kind.cu" -o "$kind.o"
    backend="$kind.o"
  fi
fi
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
# Let the linker extract any PT2 objects needed by this build. Explicit
# diagnostic CI and CASSCF objects still take precedence over the archive.
if [[ -f "$src/libbagel_cuda.a" ]]; then archives+=("$src/libbagel_cuda.a"); fi
if [[ $kind == check_whitening || $kind == full_product ]]; then
  # Geometry supplies the CPU operands. The probe supplies its own CUDA kernels.
  "${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o "$kind" "${main[@]}" "$src/.libs/static.o" \
    -Wl,--start-group "${archives[@]}" -Wl,--end-group "${LIBS[@]}"
  exit
fi
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o "$kind" "${main[@]}" "$src/.libs/static.o" \
  "$src/cuda_df.o" "$src/cuda_integrals.o" "$src/cuda_scf.o" "$ci" -Wl,--start-group "$backend" "${archives[@]}" -Wl,--end-group "${LIBS[@]}"
