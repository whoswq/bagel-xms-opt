#!/usr/bin/env bash
# Build against the exact CPU SMITH shared library used for the reference.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Usage: bash build.sh CPU_BUILD NEW_PROBE_PATH' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
build=$(cd "$1" && pwd)
src=$build/src
if ! grep -q '^#define COMPILE_SMITH' "$build/bagel_config.h" ||
   [[ ! -f "$src/.libs/libbagel.so" || -e "$2" ]]; then
  echo 'Expected a shared CPU --enable-smith build and a new output file.' >&2
  exit 2
fi
for key in CXX CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src/Makefile")"
done
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DHAVE_CONFIG_H "-I$build" "-I$repo" \
  "$here/xms_probe.cc" -o "$2" "${LDFLAGS[@]}" "-L$src/.libs" "-Wl,-rpath,$src/.libs" \
  -lbagel "${LIBS[@]}"
