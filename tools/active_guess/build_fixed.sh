#!/usr/bin/env bash
# Link the fixed-input harness against an already built BAGEL shared library.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
build=$(cd "$1" && pwd)
for key in CXX CPPFLAGS CXXFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$build/src/Makefile")"
done
"${CXX[@]}" "${CPPFLAGS[@]}" "${CXXFLAGS[@]}" -DHAVE_CONFIG_H -I"$build" -I"$repo" \
  "$repo/tools/active_guess/fixed.cc" -L"$build/src/.libs" -Wl,-rpath,"$build/src/.libs" \
  -lbagel "${LDFLAGS[@]}" "${LIBS[@]}" -o "$2"
