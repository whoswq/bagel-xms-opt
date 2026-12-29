"""Prepare and audit paired EOM-EE-CCSD singlet jobs from the CASSCF suite.

Run the CPU and CUDA executables in each CASE/{cpu,gpu} directory, writing
output.log and the process return code in exitcode.  The
comparison matches CPU and GPU excitation energies by root number.
"""
import argparse
import json
from math import isfinite
from pathlib import Path

from tools.ccbench.__main__ import SUITE as CC_SUITE, fields
from . import accuracy
from .cases import CASES, DEFAULT, base
from .prepare import write


MATCHED = ('matched', 'matched_hybrid', 'matched_host_vectors')


def deck(name, backend, *, single=False, gpu_precision='fp64'):
    if gpu_precision not in ('fp64', 'accurate', 'fast'):
        raise ValueError('Unknown GPU precision')
    if name not in DEFAULT or backend not in ('cpu', 'gpu'):
        raise ValueError('Expected a standard closed-shell case and cpu or gpu')
    mol, hf, _, cas = base(name)['bagel']
    if hf['title'] != 'hf' or cas['nspin'] or cas['nstate'] < 2:
        raise ValueError('Expected a closed-shell multistate singlet input')
    mol.pop('gpu', None)  # Start both runs with the same CPU RHF.
    method = dict(CC_SUITE['cc'], title='eom-ccsd', gpu=backend == 'gpu',
                  precision=gpu_precision if backend == 'gpu' else 'fp64',
                  ncore=CASES[name]['frozen'], nroots=1 if single else cas['nstate'] - 1,
                  eom_thresh=1.e-8, eom_maxiter=80, eom_space=32)
    return dict(bagel=[mol, hf, method])


def dimensions(name, *, single=False):
    """Report dense LP64 limits and the largest index-safe occupied ovvv strip.

    Strip counts are lower bounds from indexing alone, not memory estimates
    for a full calculation.  A blocked implementation can split further.
    """
    case = CASES[name]
    occ = case['electrons'] // 2
    o, v, q = occ - case['frozen'], case['ao'] - occ, case['aux']
    x = o*v
    blocks = dict(amplitudes=x+x*x, oooo=o**4, ovoo=x*o*o, ovvv=x*v*v,
                  mo_df=(o+v)**2*q)
    limit = 2**31-1
    vector = x+x*(x+1)//2
    strip = min(o, limit // v**3)
    roots = 1 if single else base(name)['bagel'][-1]['nstate'] - 1
    return dict(o=o, v=v, q=q, nroots=roots, vector=vector, vector_bytes=8*vector, blocks=blocks,
                oversized=[key for key, value in blocks.items() if value > limit],
                ovvv_strip_occ=strip, ovvv_min_strips=(o+strip-1)//strip if strip else None)


def records(log, marker):
    return [fields(line, marker) for line in log.splitlines() if line.strip().startswith(marker + ' ')]


def number(row, key):
    value = float(row[key])
    if not isfinite(value):
        raise ValueError(f'Nonfinite {key}')
    return value


def hybrid_work(log, stage):
    """Only products in the requested solver stage demonstrate its offload."""
    routes = [r for r in records(log, 'CC_WIDE_ROUTE') if r['stage'] == stage]
    if len(routes) != 1:
        raise ValueError(f'Expected one CC_WIDE_ROUTE for {stage}')
    route = routes[0]
    tiles, cpu = int(route['gpu_tiles']), int(route['cpu_products'])
    flops = number(route, 'gpu_flops')
    if tiles <= 0 or flops <= 0 or cpu < 0:
        raise ValueError(f'Invalid hybrid product counts for {stage}')
    return dict(gpu_tiles=tiles, cpu_products=cpu, gpu_flops=flops)


def parse(log, name, backend, *, single=False, gpu_precision='fp64'):
    if 'EXCEPTION RAISED:' in log:
        raise ValueError(log.split('EXCEPTION RAISED:', 1)[1].strip().partition('\n')[0])
    _, hf, method = deck(name, backend, single=single, gpu_precision=gpu_precision)['bagel']
    scf = fields(log, 'RHF_RESULT')
    threshold = number(fields(log, 'RHF_THRESH'), 'scf')
    dim = fields(log, 'CC_DIM')
    cc = fields(log, 'CC_RESULT')
    eom = fields(log, 'EOM_RESULT')
    compact = False
    if (cc.get('storage') == 'tiled' or 'hybrid' in (cc['backend'], eom['backend'])
            or 'CC_WIDE_' in log or 'EOM_WIDE_' in log):
        for marker in ('CC_WIDE_PLAN', 'EOM_WIDE_PLAN'):
            plan = fields(log, marker)
            compact |= 'compact' in plan
            if int(plan['mapped_bytes']) or any(int(v) for k, v in plan.items() if k.endswith('_disk')):
                raise ValueError(f'Expected in-memory {marker} with mapped_bytes=0')
        diis = fields(log, 'CC_WIDE_DIIS')
        depth = method.get('diis_size', 7)
        if (int(diis['disk_vectors']) or int(diis['disk_bytes'])
                or int(diis['history']) != depth or int(diis['ram_vectors']) != 2 * depth):
            raise ValueError('Expected complete in-memory CC_WIDE_DIIS history')
    if (cc['method'] != method['title'] or cc['triples'] != 'skipped' or number(cc, 'et') != 0
            or threshold != hf['thresh'] or int(dim['frozen']) != method['ncore']):
        raise ValueError('Unexpected method, RHF threshold or frozen core')
    expected = dimensions(name, single=single)
    if (any(int(dim[k]) != expected[k] for k in ('o', 'v', 'q'))
            or any(cc[k] != dim[k] for k in ('o', 'v'))):
        raise ValueError('Unexpected orbital or auxiliary space')
    ground, reference, corr = (number(cc, k) for k in ('total', 'hf', 'corr'))
    if (abs(reference - number(scf, 'energy')) > accuracy.ENERGY
            or abs(reference + corr - ground) > accuracy.ENERGY):
        raise ValueError('Inconsistent RHF or CCSD energy')
    history = records(log, 'CC_ITER')
    if not history or int(history[-1]['step']) != int(cc['iterations']):
        raise ValueError('Missing final CCSD residual')
    roots = [dict(root=int(r['root']), omega=number(r, 'omega'), total=number(r, 'total'),
                  residual=number(r, 'residual')) for r in records(log, 'EOM_ROOT')]
    count = method['nroots']
    if int(eom['nroots']) != count or [r['root'] for r in roots] != list(range(1, count + 1)):
        raise ValueError('Missing, duplicate or unordered EOM roots')
    if any(a['omega'] > b['omega'] for a, b in zip(roots, roots[1:])):
        raise ValueError('Excitation energies out of order')
    if any(abs(ground + r['omega'] - r['total']) > accuracy.ENERGY for r in roots):
        raise ValueError('Inconsistent excited total energy')
    timing = dict(ccsd_s=number(cc, 'ccsd_s'), transform_s=number(cc, 'transform_s'),
                  eom_s=number(eom, 'eom_s'))
    if min(timing.values()) < 0 or int(eom['matvecs']) < count:
        raise ValueError('Invalid time or Jacobian application count')
    residual = number(scf, 'residual')
    delta, norm = number(history[-1], 'delta'), number(history[-1], 'norm')
    converged = (cc['converged'] == eom['converged'] == '1'
                 and 0 < int(scf['iterations']) <= hf['maxiter'] and 0 <= residual <= threshold
                 and 0 < int(cc['iterations']) <= method['maxiter']
                 and abs(delta) <= method['thresh'] and 0 <= norm <= method['thresh_norm']
                 and 0 < int(eom['iterations']) <= method['eom_maxiter']
                 and all(0 <= r['residual'] <= method['eom_thresh'] for r in roots))
    actual = {stage: dict(backend=result['backend'], precision=result['precision'])
              for stage, result in [('ccsd', cc), ('eom', eom)]}
    on_gpu = eom['backend'] == 'gpu'
    vectors = eom.get('vectors', 'device' if on_gpu else 'host')
    if vectors not in ('host', 'device') or (not on_gpu and vectors == 'device'):
        raise ValueError('Inconsistent Davidson vector location')
    if on_gpu and vectors == 'host':
        plan = fields(log, 'EOM_PLAN')
        if int(plan['host_vector_bytes']) <= 0:
            raise ValueError('Missing host Davidson buffers')
        actual['eom'].update(host_vector_bytes=int(plan['host_vector_bytes']))
    if on_gpu:
        cuda = fields(log, 'EOM_CUDA')
        if any(int(cuda[key]) <= 0 for key in ('bytes', 'h2d', 'd2h')):
            raise ValueError('Missing EOM device allocation or transfers')
    for stage, info in actual.items():
        if info['backend'] == 'hybrid':
            info.update(hybrid_work(log, stage))
    coverage = 'mismatch'
    profile = method['precision']
    # Older FP64 reference logs predate both the storage and verification tags.
    verification = eom.get('verification')
    legacy = (verification is None and 'vectors' not in eom and 'fold_bytes=' not in log and not compact
              and profile == cc['precision'] == eom['precision'] == 'fp64')
    if not legacy and verification != 'fp64':
        raise ValueError('Expected FP64 verification')
    actual['eom'].update(verification=verification, vectors=vectors)
    tiled = eom['backend'] == 'hybrid'
    if (on_gpu or tiled) and profile != 'fp64':
        routes = records(log, 'CC_WIDE_PRECISION' if tiled else 'CC_PRECISION')
        # Tiled ground-state reports predate the stage tag.
        search = [row for row in routes if row.get('stage') == 'eom']
        if len(search) != 1 or int(search[0]['moduli']) != (14 if profile == 'fast' else 18):
            raise ValueError('Missing EOM precision evidence')
        calls = int(search[0]['int8_calls'])
        if calls < 0 or eom['precision'] != (profile if calls else 'fp64'):
            raise ValueError('Inconsistent EOM precision or verification')
        actual['eom'].update(int8_calls=calls, requested=profile)
        counts = [int(r['int8_calls']) for r in routes
                  if r.get('stage', 'iteration' if tiled else '') in ('setup', 'iteration')]
        if any(count < 0 for count in counts):
            raise ValueError('Invalid CCSD precision counts')
        actual['ccsd'].update(int8_calls=sum(counts))
    if cc['precision'] == profile and eom['precision'] in (profile, 'fp64'):
        if all(stage['backend'] == backend for stage in actual.values()):
            coverage = 'matched_host_vectors' if on_gpu and vectors == 'host' else 'matched'
        elif backend == 'gpu' and all(stage['backend'] == 'hybrid' for stage in actual.values()):
            coverage = 'matched_hybrid'
    return dict(actual=actual, coverage=coverage, convergence=converged,
                hf=reference, corr=corr, ground=ground, roots=roots, timing=timing,
                hf_residual=residual, hf_iterations=int(scf['iterations']), cc_delta=delta,
                cc_norm=norm, cc_iterations=int(cc['iterations']), iterations=int(eom['iterations']),
                matvecs=int(eom['matvecs']))


def read_run(folder, name, backend, *, single=False, gpu_precision='fp64'):
    row = dict(execution='unknown', code=None, coverage='unknown', convergence=None)
    try:
        status = folder / 'exitcode'
        if status.exists():
            row['code'] = int(status.read_text())
            row['execution'] = 'failed' if row['code'] else 'completed'
        if json.loads((folder / 'input.json').read_text()) != deck(name, backend, single=single, gpu_precision=gpu_precision):
            raise ValueError('Input differs from the standard deck')
        log = (folder / 'output.log').read_text(errors='replace')
        if 'did not converge' in log:
            row['convergence'] = False
        row.update(parse(log, name, backend, single=single, gpu_precision=gpu_precision))
        times = folder / 'time.txt'
        if times.exists() and row['execution'] == 'completed':
            usage = dict(item.split('=', 1) for item in times.read_text().split())
            wall, rss = number(usage, 'wall_s'), int(usage['rss_kib'])
            if wall <= 0 or rss <= 0:
                raise ValueError('Invalid process time or RSS')
            row['timing'].update(wall_s=wall, rss_kib=rss)
    except (OSError, KeyError, ValueError) as error:
        row['error'] = str(error)
    return row


def usable(run):
    return run['execution'] == 'completed' and run['convergence'] and 'error' not in run


def check_first(run, reference):
    """A converged single root can be higher than the first multiroot state."""
    if not usable(reference) or reference['coverage'] not in MATCHED:
        return dict(status='invalid_reference', error=reference.get('error', 'Check exit, convergence and backend'))
    if not usable(run):
        return dict(status='invalid_single')
    target, first = run['roots'][0], reference['roots'][0]
    delta = dict(ground=accuracy.energy(run['ground'], reference['ground']),
                 total=accuracy.energy(target['total'], first['total']),
                 omega=accuracy.energy(target['omega'], first['omega']))
    nearest = min(reference['roots'], key=lambda r: abs(target['omega'] - r['omega']))
    status = 'matched'
    if any(d['accuracy'] != 'within_target' for d in delta.values()):
        status = 'over_target'
        if delta['omega']['error'] > accuracy.ENERGY:
            status = ('higher_root' if abs(nearest['omega'] - target['omega']) <= accuracy.ENERGY
                      else 'first_root_mismatch')
    return dict(status=status, reference_first=first, nearest_root=nearest['root'], accuracy=delta)


def compare(folder, name, *, single=False, multiroot=None, gpu_precision='fp64', different_hosts=False):
    runs = {backend: read_run(folder / backend, name, backend, single=single, gpu_precision=gpu_precision)
            for backend in ('cpu', 'gpu')}
    cpu, gpu = runs['cpu'], runs['gpu']
    suitable = all(usable(r) for r in runs.values())
    errors = {}
    if suitable:
        totals = [[run['ground']] + [root['total'] for root in run['roots']] for run in (cpu, gpu)]
        errors.update(accuracy.states(*totals))
        for key in ('hf', 'corr'):
            errors[key] = accuracy.energy(cpu[key], gpu[key])
        for a, b in zip(cpu['roots'], gpu['roots']):
            errors[f"omega{a['root']}"] = accuracy.energy(a['omega'], b['omega'])
    matched = suitable and all(r['coverage'] in MATCHED for r in runs.values())
    passed = bool(matched and all(e['accuracy'] == 'within_target' for e in errors.values()))
    result = dict(runs=runs, accuracy=errors, accepted=False, passed=passed)
    if multiroot is not None:
        if not single:
            raise ValueError('A multiroot reference requires a single-root run')
        checks = {mode: check_first(run, read_run(multiroot / name / mode, name, mode))
                  for mode, run in runs.items()}
        result['first_root_check'] = checks
        result['passed'] = passed and all(check['status'] == 'matched' for check in checks.values())
    if not different_hosts and result['passed'] and all('wall_s' in r['timing'] for r in runs.values()):
        result['wall_ratio'] = cpu['timing']['wall_s'] / gpu['timing']['wall_s']
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'prepare', 'compare'))
    parser.add_argument('--out', type=Path, help='Root of CASE/{cpu,gpu} directories')
    parser.add_argument('--cases', choices=DEFAULT, nargs='+', default=DEFAULT)
    parser.add_argument('--single', action='store_true', help='Request only the first excited singlet')
    parser.add_argument('--gpu-precision', choices=('fp64', 'accurate', 'fast'), default='fp64',
                        help='CUDA job profile for prepare and compare. CPU stays FP64.')
    parser.add_argument('--multiroot', type=Path, metavar='DIR',
                        help='For compare --single, also verify first roots in DIR/CASE/{cpu,gpu}')
    parser.add_argument('--different-hosts', action='store_true',
                        help='Compare numerical results across machines without a wall-time ratio')
    parser.add_argument('--report', type=Path, help='New report path (default OUT/report.json)')
    args = parser.parse_args(argv)
    if len(set(args.cases)) != len(args.cases):
        parser.error('Duplicate case')
    if args.multiroot is not None and not (args.single and args.command == 'compare'):
        parser.error('--multiroot requires compare --single')
    if args.different_hosts and args.command != 'compare':
        parser.error('--different-hosts requires compare')
    if args.command == 'plan':
        print(json.dumps({name: dimensions(name, single=args.single) for name in args.cases}, indent=2))
        return 0
    if not args.out:
        parser.error('--out is required for prepare and compare')
    if args.command == 'prepare':
        for name in args.cases:
            for backend in ('cpu', 'gpu'):
                folder = args.out / name / backend
                folder.mkdir(parents=True)
                write(folder / 'input.json', deck(name, backend, single=args.single, gpu_precision=args.gpu_precision))
        return 0
    report = {name: compare(args.out / name, name, single=args.single, multiroot=args.multiroot,
                            gpu_precision=args.gpu_precision, different_hosts=args.different_hosts)
              for name in args.cases}
    write(args.report or args.out / 'report.json', report)
    for name, row in report.items():
        print(name, 'pass' if row['passed'] else 'check',
              'max_cpu_gpu_error_Eh=', max((e['error'] for e in row['accuracy'].values()), default=None))
        for mode, run in row['runs'].items():
            print(' ', mode, run['execution'], 'converged=', run['convergence'],
                  run['coverage'], run.get('error', run.get('timing')))
            if 'first_root_check' in row:
                check = row['first_root_check'][mode]
                print('   first_root=', check['status'], 'nearest_root=', check.get('nearest_root'),
                      'omega_error_Eh=', check.get('accuracy', {}).get('omega', {}).get('error'),
                      check.get('error', ''))
    return int(not all(row['passed'] for row in report.values()))


if __name__ == '__main__':
    raise SystemExit(main())
