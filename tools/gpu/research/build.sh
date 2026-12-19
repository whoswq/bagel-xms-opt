#!/usr/bin/env bash
# Link diagnostic drivers against the same libtool archives as a completed CUDA build.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash build.sh CUDA_BUILD NEW_OUTPUT_DIR [packed_cpu|check_deferred]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
build=$(cd "$1" && pwd)
src=$build/src
kind=${3:-packed_cpu}
case $kind in
  packed_cpu|check_deferred) ;;
  *) echo "Unknown driver $kind" >&2; exit 2;;
esac
mkdir "$2"
cd "$2"
# These are plain, space-separated flags in the project's Linux build.
for key in CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
compile() {
  "${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
    "-I$build" "-I$repo" -c "$1" -o "$2"
}
compile "$here/$kind.cc" "$kind.o"
mapfile -t archives < <(find "$src" -name 'libbagel_*.a' ! -name libbagel_cuda.a | sort)
"${CXX[@]}" "${CXXFLAGS[@]}" "${LDFLAGS[@]}" -o "$kind" "$kind.o" "$src/.libs/static.o" \
  "$src/cuda_df.o" "$src/cuda_integrals.o" "$src/cuda_scf.o" -Wl,--start-group "${archives[@]}" -Wl,--end-group "${LIBS[@]}"
