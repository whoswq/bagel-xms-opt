#!/usr/bin/env bash
# Use the ABI of the CPU build in xms/current.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
makefile="$build/src/Makefile"
root=$(sed -n 's/^top_srcdir = //p' "$makefile")
test -f "$build/libbagel.so" && test -f "$root/src/global.h"
test ! -e "$out/replay.so"
for key in CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$makefile")"
done
mpicxx "${CXXFLAGS[@]}" "${CPPFLAGS[@]}" -DHAVE_CONFIG_H -fPIC -shared "-I$build" "-I$root" \
  "$here/replay.cc" -o "$out/replay.so" "-L$build" "-Wl,-rpath,$build" -lbagel "${LDFLAGS[@]}" "${LIBS[@]}"
