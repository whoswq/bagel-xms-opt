#!/usr/bin/env bash
# Compile every enabled CPU translation unit in an empty, configured build tree.
set -eo pipefail
jobs=$1
probe=$2
test -f src/Makefile
test -f "$probe"
grep -q '^#define COMPILE_SMITH' bagel_config.h
if grep -q '^#define .*CUDA' bagel_config.h; then exit 2; fi
export source_root=$(sed -n 's/^top_srcdir = //p' src/Makefile)
export flags="$(sed -n 's/^CXXFLAGS = //p' src/Makefile) -fPIC -DHAVE_CONFIG_H -I$PWD -I$source_root $(sed -n 's/^CPPFLAGS = //p' src/Makefile | sed 's/-I/-isystem /g')"
libs="$(sed -n 's/^LDFLAGS = //p;s/^LIBS = //p' src/Makefile | tr '\n' ' ')"
cxx=$(sed -n 's/^CXX = //p' src/Makefile)
test "$cxx" = mpicxx
mpicxx -show
mpicxx --version
mkdir objs
python3 - <<'PY'
from pathlib import Path
import os,re
root=Path(os.environ['source_root'])
sources=[]
for f in Path('src').rglob('Makefile'):
    recipes=f.read_text().replace('\\\n',' ')
    for dep in re.findall(r'^libbagel\w*_la_SOURCES = (.+)',recipes,re.M):
        for token in dep.split():
            if token.endswith('.cc'):
                rel=f.parent/token
                assert (root/rel).is_file(),str(rel)
                sources.append(rel)
            elif '$' in token:
                assert token=='$(am__append_1)' and not re.search(r'^am__append_1 = ',recipes,re.M)
assert len(set(sources))==len(sources)>600
print(len(sources),'C++ sources')
Path('sources').write_text(''.join(f'{x}\n' for x in sorted(sources,key=lambda p: (root/p).stat().st_size,reverse=True)))
PY
printf '#include <src/wfn/reference.h>\n#include <src/util/archive.h>\n' >pre.h
mpicxx $flags -c -x c++-header pre.h -o pre.h.gch
xargs -P "$jobs" -n 1 bash -ec '
src=$0
obj=objs/$(echo "$src" | tr / _).o
pch="-include pre.h"
case "$src" in src/util/math/zquatev/*.cc) pch="" ;; esac
echo "$(date +%T) $src"
extra=()
if [[ "$src" == src/util/input/input.cc ]]; then
  extra=("-DBASIS_DIR=\"$source_root/src/basis\"")
fi
mpicxx $flags $pch "${extra[@]}" -c "$source_root/$src" -o "$obj" >"$obj.log" 2>&1 || { tail -10 "$obj.log"; exit 1; }
' < sources
test "$(find objs -name '*.o' | wc -l)" = "$(wc -l < sources)"
mpicxx -shared -o libbagel.so objs/*.o $libs
mpicxx $flags "$source_root/src/main.cc" -o BAGEL -L. '-Wl,-rpath,$ORIGIN' -lbagel $libs
mpicxx $flags "$probe" -o xms_probe -L. '-Wl,-rpath,$ORIGIN' -lbagel $libs
mpicxx $flags "$(dirname "$probe")/current/overlap.cc" -o overlap -L. '-Wl,-rpath,$ORIGIN' -lbagel $libs
