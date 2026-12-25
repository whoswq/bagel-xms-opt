"""One input per molecule. CPU and GPU use identical physical blocks."""
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from tools.gpu.benchmark import ENERGY_ATOL_EH, STEP_ENERGY_RTOL, STEP_ENERGY_ATOL_EH
from tools.gpu.bench.cases import SUITE, DEFAULT, INPUTS
from tools.gpu.bench.prepare import job as prepare_job
from tools.gpu.bench.accuracy import OPERATOR

FINAL_EH = ENERGY_ATOL_EH
STEP_REL = STEP_ENERGY_RTOL
STEP_ABS_EH = STEP_ENERGY_ATOL_EH
FIXED_TOL = OPERATOR


class Profile(NamedTuple):
    label: str
    threads: int
    repeats: int
    reference_threads: int | None = None  # Otherwise all CPU runs participate in acceptance.
    guga: bool = False  # Standalone historical singlet probe.
    wide_ci: bool = False  # GPU probe with the per-root CI workspace.
    gpu_only: bool = False  # Compare GPU repeats against their first valid sample.


# Legacy probe names, thread settings and special drivers come from the suite.
HISTORICAL_CASES = DEFAULT
CASES, OPT_IN_CASES = {}, {}
for name, case in SUITE['cases'].items():
    if 'legacy' not in case:
        continue
    group = OPT_IN_CASES if case['legacy'].get('guga') else CASES
    group[name] = Profile(case['label'], **case['legacy'],
                          gpu_only=not case['cpu'])
DPP16 = HERE.parent / 'guga' / 'dpp16'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_record(path):
    """Local run metadata, not a portable assertion of equal contents."""
    st = path.stat()
    return dict(name=path.name, bytes=st.st_size, modified_ns=st.st_mtime_ns)


def same_file(left, right):
    if left.samefile(right):
        return True
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open('rb') as a, right.open('rb') as b:
        while chunk := a.read(1024 * 1024):
            if b.read(len(chunk)) != chunk:
                return False
        return not b.read(1)


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write('\n')


def write_report(path, data):
    """Keep device identifiers in the local run metadata, after comparing them."""
    def public(value):
        if isinstance(value, dict):
            return {k: public(v) for k, v in value.items() if k != 'uuid'}
        if isinstance(value, list):
            return [public(v) for v in value]
        if isinstance(value, str):
            value = value.replace(str(Path.home()) + '/', '~/')
            return re.sub(r', GPU-[0-9a-fA-F-]{36}(?=,)', '', value)
        return value
    write(path, public(data))


def template(name, gpu=True, extrapolate=False):
    require(name in CASES, 'Unknown case')
    spec = prepare_job(name, 'casscf', ['energy'], 'gpu' if gpu else 'cpu')
    if extrapolate:
        spec['bagel'][-1]['casscf_opt']['orbital_extrapolation'] = True
    return spec


def job(name, gpu, tables, extrapolate=False):
    require(name in CASES, 'Unknown case')
    spec = prepare_job(name, 'casscf', ['energy'], 'gpu' if gpu else 'cpu', tables=tables)
    if extrapolate:
        spec['bagel'][-1]['casscf_opt']['orbital_extrapolation'] = True
    return spec
