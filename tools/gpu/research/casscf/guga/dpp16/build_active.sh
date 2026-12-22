#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
build=$(cd "$1" && pwd)
for key in CXX CPPFLAGS CXXFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$build/src/Makefile")"
done
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DHAVE_CONFIG_H -I"$build" -I"$repo" \
  "$here/active.cc" -L"$build/src/.libs" -Wl,-rpath,"$build/src/.libs" \
  -lbagel "${LDFLAGS[@]}" "${LIBS[@]}" -o "$2"
