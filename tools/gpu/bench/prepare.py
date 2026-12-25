"""Derive both complete job decks from the same physical model."""
import json
import struct
from pathlib import Path

from .cases import CASES, HF_METHODS, METHODS, SUITE, base, select
from .methods import caspt2, casscf, mrci, nevpt2

PRECISIONS = ('fast', 'accurate', 'fp64')
PRECISION_SCHEMA = 2
ADAPTERS = {'casscf': casscf, 'xms-caspt2': caspt2, 'sc-nevpt2': nevpt2, 'mrci': mrci}


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def check_table(path, guess, nspin=0):
    with path.open('rb') as stream:
        header = stream.read(32)
    beta = (guess['nelec'] - nspin) // 2
    if (2 * beta + nspin != guess['nelec'] or
            header != struct.pack('<8s3Q', b'BGCSF01\n', guess['nact'], beta + nspin, beta)):
        raise ValueError(f'CSF table does not match active space: {path}')


def job(name, method, tasks, backend, *, tables=None, precision='fast', reuse_df=True):
    select([name], method, tasks, backend)
    if backend not in ('cpu', 'gpu') or precision not in PRECISIONS:
        raise ValueError('Invalid backend or precision')
    spec = base(name)
    blocks = spec['bagel']
    mol, hf, guess, cas = blocks
    gpu = backend == 'gpu'
    if CASES[name].get('auto_table'):
        if precision != 'fast' or not reuse_df:
            raise ValueError('Tiled GUGA energy requires fast and DF reuse')
    if not gpu:
        del mol['gpu']
        if hf['title'] == 'hf':
            hf['compensated_df'] = True
    else:
        mol['gpu'].update(precision=precision, reuse_cas_df=reuse_df)
    if method in HF_METHODS:
        return dict(bagel=blocks[:2])
    if tables:
        table = (Path(tables) / cas['csf_table']).resolve()
        if table.exists() or not CASES[name].get('auto_table'):
            check_table(table, guess, cas['nspin'])
            cas['csf_table'] = str(table)
    derivatives = [t for t in ('gradient', 'nac') if t in tasks]
    if derivatives:
        cfg = SUITE['derivatives']
        cas['zthresh'] = cfg['zthresh']
        if gpu:
            # The public molecule settings are inherited by the nested method.
            cas['casscf_opt']['gpu'] = dict(response=True)
        blocks[-1] = dict(title='forces', export=True, response_diagnostics=True,
                          grads=[dict(cfg[t]) for t in derivatives], method=[cas])
    if method != 'casscf':
        ADAPTERS[method].attach(blocks, cas, METHODS[method], backend, reuse_df)
    return spec


def prepare(args, folder):
    jobs = select(args.cases, args.method, args.tasks, args.backend)
    specs = {(name, backend): job(name, args.method, args.tasks, backend, tables=args.tables,
                                  precision=args.precision, reuse_df=not args.no_reuse_df)
             for name, backend in jobs}
    folder.mkdir(parents=True, exist_ok=False)
    for (name, backend), spec in specs.items():
        write(folder / f'{name}-{backend}.json', spec)
    return specs
