#!/usr/bin/env bash
# Build against an existing CUDA BAGEL shared library with matching MPI and compiler.
set -e
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
root=$(cd "$build/src" && cd "$(sed -n 's/^top_srcdir = //p' Makefile)" && pwd)
test -f "$build/src/.libs/libbagel.so" && test -f "$root/src/global.h"
for key in CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$build/src/Makefile")"
done
mpicxx "${CXXFLAGS[@]}" "${CPPFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H -fPIC -shared \
  "-I$build" "-I$root" "-I${CUDA_HOME:?}/include" "$here/native.cc" "$here/mixed.cc" "$here/xms.cc" -o "$out/native.so" \
  "-L$build/src/.libs" "-Wl,-rpath,$build/src/.libs" -lbagel "${LDFLAGS[@]}" "${LIBS[@]}"
"${CXX:-c++}" -std=c++17 -O3 -shared -fPIC -I"$root" "$here/graph.cc" -o "$out/graph.so"
