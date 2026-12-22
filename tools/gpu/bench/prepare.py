"""Derive both complete job decks from the same physical model."""
import json
import struct
from pathlib import Path

from .cases import CASES, METHODS, SUITE, base, select
from .methods import caspt2, casscf, mrci, nevpt2

ADAPTERS = {'casscf': casscf, 'xms-caspt2': caspt2, 'sc-nevpt2': nevpt2, 'mrci': mrci}


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def check_table(path, guess):
    with path.open('rb') as stream:
        header = stream.read(32)
    n = guess['nelec'] // 2
    if header != struct.pack('<8s3Q', b'BGCSF01\n', guess['nact'], n, n):
        raise ValueError(f'CSF table does not match active space: {path}')


def job(name, method, tasks, backend, *, tables=None, precision='fast', reuse_df=True):
    select([name], method, tasks, backend)
    if backend not in ('cpu', 'gpu') or precision not in ('fast', 'fp64'):
        raise ValueError('Expected one backend and fast or fp64 precision')
    spec = base(name)
    blocks = spec['bagel']
    mol, hf, guess, cas = blocks
    gpu = backend == 'gpu'
    if CASES[name]['driver'] == 'guga':
        if precision != 'fast' or not reuse_df:
            raise ValueError('GUGA driver supports its recorded precision and DF options only')
        return spec
    if not gpu:
        del mol['gpu']
        hf['compensated_df'] = True
    else:
        opt = mol['gpu']
        opt['reuse_cas_df'] = reuse_df
        if precision == 'fp64':
            for key in tuple(opt):
                if key.startswith('ozaki2'):
                    del opt[key]
            opt.update(precision='fp64', reference_metric=False)
    if method == 'rhf':
        return dict(bagel=blocks[:2])
    if tables:
        table = (Path(tables) / cas['csf_table']).resolve()
        check_table(table, guess)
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
