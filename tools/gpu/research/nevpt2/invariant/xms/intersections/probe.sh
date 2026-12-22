#!/usr/bin/env bash
# Compile an SA2/SA3 variant of the existing reference probe outside the BAGEL tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
src="$build/src/Makefile"
root=$(sed -n 's/^top_srcdir = //p' "$src")
test -f "$build/libbagel.so" && test -f "$root/src/global.h"
test ! -e "$out/probe.cc" && test ! -e "$out/probe"
sed -e 's/ref->nstate() != 2/(ref->nstate() != 2 \&\& ref->nstate() != 3)/' \
    -e 's/two-state/SA2 or SA3/' -e 's/n > 64/n > 72/' -e 's/64 orbitals/72 orbitals/' \
    -e '/\/\/ msrot()/,+1d' -e '/const auto u = algo->msrot();/d' \
    -e '/const double h01 =/c\    const int nstate = ref->nstate();' \
    -e 's/<< h01 <</<< nstate <</' "$here/../xms_probe.cc" >"$out/probe.cc"
grep -q 'nstate() != 3' "$out/probe.cc"
for key in CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$src")"
done
mpicxx "${CXXFLAGS[@]}" "${CPPFLAGS[@]}" -DHAVE_CONFIG_H -fPIC "-I$build" "-I$root" \
  "$out/probe.cc" -o "$out/probe" "-L$build" "-Wl,-rpath,$build" -lbagel "${LDFLAGS[@]}" "${LIBS[@]}"
