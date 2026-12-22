#!/usr/bin/env bash
# Compare to the determinant projection for every supported singlet sector.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
export OPENBLAS_NUM_THREADS=1
python3 -B - "$here" "$repo" <<'PY'
import sys
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

here, repo = sys.argv[1:]
sys.path.insert(0, repo)
from tools.csf_table.generate_bgcsf import write_tables

with TemporaryDirectory() as work:
    check = Path(work) / 'check'
    table = Path(work) / 'table'
    run(['c++', '-O3', '-std=c++17', f'{here}/check_paths.cc', '-o', check], check=True)
    print('nelec norb ncsf nnz dictionary max_relative_error', flush=True)
    for n in range(2, 13):
        for k in range(min(n, 6) + 1):
            write_tables(table, n, k, k)
            run([check, table], check=True)
PY
