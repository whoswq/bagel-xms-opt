"""One input per molecule. CPU and GPU use identical physical blocks."""
import json
from pathlib import Path
import re
import struct
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from benchmark import ENERGY_ATOL_EH, STEP_ENERGY_RTOL, STEP_ENERGY_ATOL_EH

FINAL_EH = ENERGY_ATOL_EH
STEP_REL = STEP_ENERGY_RTOL
STEP_ABS_EH = STEP_ENERGY_ATOL_EH
FIXED_TOL = 1.e-12


class Profile(NamedTuple):
    label: str
    threads: int
    repeats: int
    reference_threads: int | None = None  # Otherwise all CPU runs participate in acceptance.


CASES = {
    'watertz': Profile('水', 4, 5),
    'fulvene': Profile('富烯', 4, 5),
    'ox': Profile('噁唑', 8, 5),
    'oxirane': Profile('环氧乙烷', 4, 5),
    'dz': Profile('反式二苯乙烯', 8, 5),
    'tpe': Profile('四苯乙烯', 4, 3),
    'naphthalene': Profile('萘', 4, 2, reference_threads=4),
    'rpsb6': Profile('11-顺式 RPSB6', 4, 3),
}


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
    spec = json.loads((HERE / 'inputs' / f'{name}.json').read_text())
    mol, hf, guess, cas = spec['bagel']
    require([x['title'] for x in spec['bagel']] == ['molecule', 'hf', 'active_guess', 'casscf'],
            'Unexpected job sequence')
    require(hf['charge'] == cas['charge'] and cas['nspin'] == 0 and 'active' not in cas,
            'Inconsistent charge or active space')
    require(hf['thresh'] == 1.e-11 and hf['maxiter'] == 100 and 'thresh_scf' not in hf
            and 'maxiter_scf' not in hf and guess['threshold'] == .2
            and cas['thresh'] == cas['thresh_fci'] == cas['thresh_micro'] == 1.e-10
            and cas['maxiter'] == 200 and cas['maxiter_fci'] == cas['maxiter_micro'] == 100
            and cas['thresh_microstep'] == 1.e-4, 'Different stopping conditions')
    if not gpu:
        del mol['gpu']
        hf['compensated_df'] = True
    if extrapolate:
        cas['casscf_opt']['orbital_extrapolation'] = True
    return spec


def job(name, gpu, tables, extrapolate=False):
    spec = template(name, gpu, extrapolate)
    _, _, guess, cas = spec['bagel']
    table = (tables / cas['csf_table']).resolve(strict=True)
    with table.open('rb') as stream:
        header = struct.unpack('<8s3Q', stream.read(32))
    n = guess['nelec'] // 2
    require(header == (b'BGCSF01\n', guess['nact'], n, n), 'Wrong CSF table')
    cas['csf_table'] = str(table)
    return spec
