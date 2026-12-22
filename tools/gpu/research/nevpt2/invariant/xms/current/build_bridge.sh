#!/usr/bin/env bash
# Use only the CPU objects and settings produced by compile.sh.
set -eo pipefail
cpu=$(realpath "$1")
out=$(realpath -m "$2")
here=$(cd "$(dirname "$0")" && pwd)
cd "$cpu"
test -f libbagel.so
test "$(sed -n 's/^CXX = //p' src/Makefile)" = mpicxx
root=$(sed -n 's/^top_srcdir = //p' src/Makefile)
test "$here" = "$root/tools/gpu/research/nevpt2/invariant/xms/current"
flags="$(sed -n 's/^CXXFLAGS = //p' src/Makefile) -fPIC -DHAVE_CONFIG_H -I$cpu -I$root $(sed -n 's/^CPPFLAGS = //p' src/Makefile | sed 's/-I/-isystem /g')"
libs="$(sed -n 's/^LDFLAGS = //p;s/^LIBS = //p' src/Makefile | tr '\n' ' ')"
mkdir "$out"
mpicxx $flags -shared "$here/bridge.cc" -L"$cpu" "-Wl,-rpath,$cpu" -lbagel $libs -o "$out/libbridge.so"

# Optional standalone, dynamically linked CPU transform timer for package_gpu.py.
# The thin object archive is a link-time .a, not a BAGEL state archive.
if [[ "${3:-}" == "mo" ]]; then
  ar rcsT "$out/lib.a" "$cpu"/objs/*.o
  mpicxx $flags -c "$here/mo_probe.cc" -o "$out/mo_probe.o"
  mpicxx -Wl,--gc-sections -Wl,-z,defs -s '-Wl,-rpath,$ORIGIN/lib' -o "$out/mo_probe" \
    "$out/mo_probe.o" "$out/lib.a" $libs
fi
