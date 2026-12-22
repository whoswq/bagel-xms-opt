#!/usr/bin/env python3
"""Prepare SA-CASSCF archives, run independent SC-NEVPT2 roots, or audit stored results."""
import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from tools.gpu.bench.cases import DEFAULT
from tools.gpu.bench.prepare import job as standard_job
BACKENDS = ('reference', 'blocked', 'projected', 'cuda')
STAGES = ('seconds', 'rdm', 'fock', 'df', 'active', 'external', 'primed')
DIMS = ('nclosed', 'nact', 'nvirt', 'naux')
ENERGIES = ('ref', 'corr', 'total')
from tools.gpu.bench.accuracy import ENERGY as TOL, measure


def require(ok, message):
    if not ok:
        raise ValueError(message)


def describe(error):
    if isinstance(error, OSError) and error.filename:
        return f'{Path(error.filename).name}: {error.strerror}'
    return str(error)


def save(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def preparation(name, gpu_reference=False):
    require(name in DEFAULT, 'Expected a paired reference')
    job = standard_job(name, 'casscf', ['energy'], 'gpu' if gpu_reference else 'cpu')
    cas = job['bagel'][-1]
    job['bagel'].append(dict(title='save_ref', file='ref'))
    return job, cas


def perturbation(cas, backend, state, args):
    options = dict(backend=backend, profile=True,
                   verify=args.verify and backend in ('projected', 'cuda'), tile=args.tile)
    if backend == 'cuda' and args.gpu_gram:
        options['gpu_gram'] = True
    return dict(bagel=[dict(title='load_ref', file='ref'),
                       dict(title='nevpt2', istate=state, ci_basis='csf',
                            csf_table=cas['csf_table'], nevpt2_opt=options)])


def link_table(folder, tables, name):
    src = (tables / name).resolve(strict=True)
    dest = folder / name
    if dest.exists() or dest.is_symlink():
        require(dest.samefile(src), f'CSF table mismatch for {name}')
    else:
        dest.symlink_to(src)


def launch(exe, folder, stem, job):
    inp = folder / (stem + '.json')
    log = folder / (stem + '.log')
    meta = folder / (stem + '.meta.json')
    # Never truncate or replace an existing run, even if it failed.
    require(not log.exists() and not meta.exists(), f'{stem} exists, use --audit or a fresh work directory')
    if inp.exists():
        require(json.loads(inp.read_text()) == job, f'input mismatch for {stem}')
    else:
        save(inp, job)
    print(folder.name, stem, file=sys.stderr, flush=True)
    stat = exe.stat()
    with log.open('xb') as output:
        start = perf_counter()
        code = subprocess.run([str(exe), inp.name], cwd=folder,
                              stdout=output, stderr=subprocess.STDOUT).returncode
        wall = perf_counter() - start
    env = {k: v for k, v in os.environ.items()
           if k.startswith(('MKL_', 'OMP_', 'OPENBLAS_', 'CUDA_VISIBLE_DEVICES'))}
    save(meta, dict(exe=exe.name, bytes=stat.st_size, modified_ns=stat.st_mtime_ns,
                    input=inp.name, code=code, wall=wall, settings=env,
                    log_bytes=log.stat().st_size))
    require(code == 0, f'{stem} exited with {code}')


def read_log(folder, stem):
    log = folder / (stem + '.log')
    meta = folder / (stem + '.meta.json')
    wall = None
    if meta.exists():
        info = json.loads(meta.read_text())
        require(info['code'] == 0 and info['log_bytes'] == log.stat().st_size,
                f'failed process or truncated log for {stem}')
        wall = float(info['wall'])
        require(0 < wall < math.inf, f'invalid wall time for {stem}')
    text = log.read_text(errors='replace')
    require('EXCEPTION' not in text and 'Convergence not reached' not in text,
            f'exception or non-convergence in {stem}')
    return text, wall


def archive(folder, job, exe):
    ref = folder / 'ref.archive'
    log = folder / 'prepare.log'
    reused = ref.exists() or log.exists()
    if not reused and exe:
        launch(exe, folder, 'prepare', job)
    require(ref.is_file() and ref.stat().st_size > 0, 'missing or empty ref.archive')
    inp = folder / 'prepare.json'
    require(inp.is_file() and json.loads(inp.read_text()) == job, 'reference preparation input missing or changed')
    text, wall = read_log(folder, 'prepare')
    require('SCF iteration converged.' in text and 'Second-order optimization converged.' in text,
            'missing RHF or CASSCF convergence')
    return dict(reused=reused, wall=wall, archive_bytes=ref.stat().st_size)


def parse_result(text, backend, state, verify=False):
    lines = re.findall(r'^\s*NEVPT2_RESULT[ \t]+(.+)$', text, re.M)
    require(len(lines) == 1, f'expected one NEVPT2_RESULT, got {len(lines)}')
    tokens = lines[0].split()
    fields = dict(t.split('=', 1) for t in tokens)
    require(len(tokens) == len(fields), 'duplicate result field')
    require(fields['backend'] == backend, f"actual backend {fields['backend']} instead of {backend}")
    require(int(fields['state']) == state, 'wrong state')
    dims = {key: int(fields[key]) for key in DIMS}
    require(dims['nclosed'] >= 0 and min(dims[k] for k in DIMS[1:]) > 0, 'invalid dimensions')
    times = {key: float(fields[key]) for key in STAGES}
    require(all(0 <= t < math.inf for t in times.values()), 'invalid stage timing')
    energy = {key: float(fields[key]) for key in ENERGIES}
    sectors = [float(v) for v in fields['sectors'].split(',')]
    require(len(sectors) == 8 and all(math.isfinite(x) for x in [*sectors, *energy.values()]),
            'invalid energies or incomplete sectors')
    require(abs(math.fsum(sectors) - energy['corr']) <= TOL and
            abs((energy['ref'] + energy['corr']) - energy['total']) <= TOL,
            'inconsistent sector, correlation or total energy')
    row = dict(**dims, **times, **energy, sectors=sectors)
    checks = re.findall(r'NEVPT2_CHECK name=(\S+) frobenius=(\S+) tolerance=(\S+) abs_fallback=(\S+)', text)
    if 'NEVPT2_CHECK' in text or (verify and backend in ('projected', 'cuda')):
        require(sorted(k for k, *_ in checks) == ['A3', 'A3t', 'hrdm2', 'rdm3'],
                'incomplete projected tensor checks')
        row['checks'] = {}
        for name, error, limit, fallback in checks:
            require(0 <= float(error) <= float(limit) < math.inf, f'failed {name} check')
            require(fallback in ('0', '1'), 'invalid absolute fallback count')
            row['checks'][name] = dict(frobenius=float(error), tolerance=float(limit), abs_fallback=int(fallback))
    cuda = re.search(r'NEVPT2_CUDA tile=(\d+) bytes=(\d+) resident=(\d+)', text)
    if backend == 'cuda':
        require(cuda and 'NEVPT2_FALLBACK' not in text, 'missing CUDA report or fallback')
    if cuda:
        tile, size, resident = map(int, cuda.groups())
        require(0 < tile <= dims['nvirt'] and size > 0 and resident in (0, 1), 'invalid CUDA report')
        row['cuda'] = dict(tile=tile, bytes=size, resident=bool(resident))
    gram = re.search(r'NEVPT2_GRAM basis=(csf|det) rows=(\d+) tile=(\d+) packed=(\d+) cols=(\d+)', text)
    if backend in ('projected', 'cuda'):
        require(gram, 'missing projected Gram report')
        rows, tile, packed, cols = map(int, gram.groups()[1:])
        p = dims['nact'] ** 2
        require(0 < tile <= rows and packed == p*(p+1)//2 and cols in (p, 2*p), 'invalid projection shape')
        row['gram'] = dict(basis=gram[1], rows=rows, tile=tile, packed=packed, cols=cols)
    return row


def compare(rows, backends, states, count, failures, baseline='reference'):
    stats = {k: dict(checked=0, failed=0, abs_fallback=0, max_abs_Eh=0.)
             for k in (*ENERGIES, 'sectors', 'gaps')}

    def check(key, label, value, expected):
        diff = abs(value - expected)
        summary = stats[key]
        summary['checked'] += 1
        if math.isfinite(diff):
            summary['max_abs_Eh'] = max(summary['max_abs_Eh'], diff)
            summary['accuracy'] = measure(summary['max_abs_Eh'], TOL)['accuracy']
        if not diff <= TOL:
            summary['failed'] += 1
        if not math.isfinite(diff) or measure(diff, TOL)['accuracy'] == 'investigate':
            failures.append(f'{label} {key}: |difference|={diff:.12g} Eh')

    reference = rows.get((baseline, 0), {})
    for backend in backends:
        for rep in range(count):
            if backend == baseline and rep == 0:
                continue
            sample = rows.get((backend, rep), {})
            common = [s for s in states if s in reference and s in sample]
            for state in common:
                label = f'{backend}.{state}.{rep}'
                row, ref = sample[state], reference[state]
                if any(row[k] != ref[k] for k in DIMS):
                    failures.append(f'{label} dimensions differ from {baseline}')
                for key in ENERGIES:
                    check(key, label, row[key], ref[key])
                for n, value in enumerate(row['sectors']):
                    check('sectors', f'{label} sector {n}', value, ref['sectors'][n])
            for i, j in combinations(common, 2):
                check('gaps', f'{backend} repeat {rep} E{j}-E{i}',
                      sample[j]['total'] - sample[i]['total'],
                      reference[j]['total'] - reference[i]['total'])
    return stats


def summarize(rows, backends, states, count):
    times = {}
    for backend in backends:
        samples = [rows.get((backend, r), {}) for r in range(count)]
        complete = [sample for sample in samples if len(sample) == len(states)]
        data = dict(samples=len(complete), per_state={}, all_states={})
        if complete:
            for key in (*STAGES, 'wall'):
                if any(row.get(key) is None for sample in complete for row in sample.values()):
                    continue
                for state in states:
                    data['per_state'].setdefault(state, {})[key] = median(s[state][key] for s in complete)
                data['all_states'][key] = median(math.fsum(row[key] for row in s.values()) for s in complete)
        times[backend] = data
    return times


def process(name, args, result):
    folder = args.work / name
    spec, cas = preparation(name, args.gpu_reference)
    states = args.states if args.states is not None else list(range(cas['nstate']))
    require(all(0 <= i < cas['nstate'] for i in states), f'invalid root index for {name}')
    result['states'] = states
    result['all_roots'] = len(states) == cas['nstate']
    if args.audit:
        require(json.loads((folder / 'prepare.json').read_text()) == spec, 'unexpected reference preparation')
        text, _ = read_log(folder, 'prepare')
        require('SCF iteration converged.' in text and 'Second-order optimization converged.' in text,
                'missing RHF or CASSCF convergence')
    if not args.audit:
        folder.mkdir(parents=True, exist_ok=True)
        link_table(folder, args.tables, cas['csf_table'])
        result['archive'] = archive(folder, spec, args.prepare)
        if args.prepare:
            return
    rows = {}
    runs = result['runs'] = {}
    requested = [(b, r) for b in args.backends for r in range(args.repeat)]
    if args.audit and args.baseline not in args.backends:
        requested.insert(0, (args.baseline, 0))
    for backend, rep in requested:
        sample = rows[backend, rep] = {}
        for state in states:
            stem = f'{backend}.{state}.{rep}'
            try:
                if args.run:
                    launch(args.run, folder, stem, perturbation(cas, backend, state, args))
                if args.audit:
                    actual = json.loads((folder / (stem+'.json')).read_text())
                    expected = perturbation(cas, backend, state, args)
                    for job in (actual, expected):
                        opts = job['bagel'][1].pop('nevpt2_opt')
                        require(opts['backend'] == backend, 'different requested backend')
                        if backend == 'cuda':
                            require(opts.get('gpu_gram', False) == args.gpu_gram, 'different GPU Gram mode')
                    require(actual == expected, 'different physical inputs')
                text, wall = read_log(folder, stem)
                row = parse_result(text, backend, state, args.verify and backend in args.backends)
                if backend == 'cuda' and args.gpu_gram:
                    match = re.search(r'NEVPT2_CUDA_GRAM bytes=(\d+) seconds=(\S+)', text)
                    require(match and 'NEVPT2_GRAM_FALLBACK' not in text, 'missing GPU Gram calculation')
                    row['cuda_gram'] = dict(bytes=int(match[1]), seconds=float(match[2]))
                    require(0 <= row['cuda_gram']['seconds'] < math.inf and row['cuda_gram']['bytes'] > 0,
                            'invalid GPU Gram report')
                row['wall'] = wall
                runs[stem] = sample[state] = row
            except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as err:
                result['errors'].append(f'{stem}: {describe(err)}')
    result['median_s'] = summarize(rows, args.backends, states, args.repeat)
    if args.audit or args.baseline in args.backends:
        result['baseline'] = args.baseline
        result['accuracy'] = compare(rows, args.backends, states, args.repeat, result['errors'], args.baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--tables', type=Path)
    parser.add_argument('--cases', nargs='+', required=True, choices=DEFAULT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', type=Path, help='BAGEL binary to prepare the reference archive')
    action.add_argument('--run', type=Path, help='BAGEL binary for the selected NEVPT2 backends')
    action.add_argument('--audit', action='store_true', help='compare saved logs against baseline repeat zero')
    parser.add_argument('--baseline', choices=('reference', 'projected'), default='reference',
                        help='use projected only for provisional CPU/GPU comparisons')
    parser.add_argument('--backends', choices=BACKENDS, nargs='+', default=list(BACKENDS))
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--states', type=int, nargs='+')
    parser.add_argument('--tile', type=int, default=0)
    parser.add_argument('--gpu-gram', action='store_true', help='also require both Gram products on CUDA')
    parser.add_argument('--gpu-reference', action='store_true', help='keep GPU RHF/CASSCF options in preparation')
    parser.add_argument('--verify', action='store_true', help='check full tensors for projected and CUDA backends')
    parser.add_argument('--output', type=Path, help='also save the JSON report to a new file')
    args = parser.parse_args()
    if args.baseline == 'projected' and (not args.audit or 'cuda' not in args.backends):
        parser.error('--baseline projected requires --audit with CUDA results')
    if args.repeat < 1 or args.tile < 0 or not (args.audit or args.tables):
        parser.error('use a positive repeat count, nonnegative tile and --tables for prepare/run')
    if any(len(vals) != len(set(vals)) for vals in (args.cases, args.states or [], args.backends)):
        parser.error('duplicate case, state or backend')
    if args.output and args.output.exists():
        parser.error('--output must be a new file')
    if args.prepare or args.run:
        exe = (args.prepare or args.run).resolve()
        if not exe.is_file() or not os.access(exe, os.X_OK):
            parser.error('missing BAGEL executable')
        if args.prepare:
            args.prepare = exe
        else:
            args.run = exe
    results = {}
    for name in args.cases:
        case = results[name] = dict(errors=[])
        try:
            process(name, args, case)
        except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as err:
            case['errors'].append(describe(err))
    report = dict(action='audit' if args.audit else 'run' if args.run else 'prepare',
                  tolerance_Eh=TOL, cases=results, failed=sum(len(c['errors']) for c in results.values()))
    if args.output:
        save(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report['failed'] != 0)


if __name__ == '__main__':
    from tools.gpu.bench.compat import forward
    forward('sc-nevpt2')
    sys.exit(main())
