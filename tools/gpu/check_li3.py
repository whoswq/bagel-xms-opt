"""Compare single-point CPU and CUDA HF for the neutral Li3 doublet."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path

from .bench.accuracy import energy
from .bench.cases import INPUTS, LOCAL
from .bench.environment import describe, settings
from .bench.precision import precision_errors
from .bench.prepare import PRECISIONS, write
from .bench.run import launch
from .bench.timings import observe, records, require


def check_gpu(text, args, result):
    row = result['scf']
    plan = records(text, 'CUDA_OPEN_HF')
    require(len(plan) == 1, 'Expected one open-shell GPU plan')
    backend = result['backend'] = plan[0]
    require(backend['method'] == args.method and backend['jk'] == 'cuda' and
            backend['precision'] == args.precision and backend['scf'] == ('host' if args.verify else 'device'),
            'Unexpected open-shell GPU plan')
    observed = observe(text, ('energy',))
    scope = observed['coverage']
    require(not scope.get('GPU_FALLBACK'), 'Unexpected GPU fallback')
    # Both spin variants use the same setup and precision transitions as RHF.
    errors = list(precision_errors(scope, args.precision, 'rhf'))
    require(not errors, ', '.join(errors))
    evaluations = row['iterations']
    if args.verify:
        require(not any(scope.get(k) for k in ('CUDA_RESIDENT_SCF', 'CUDA_SCF_PRECISION', 'CUDA_SCF_PHASE')),
                'Operator checks require host-controlled SCF')
        checks = result['operator_checks'] = observed['operator_checks']
        expected = {'S', 'T', 'V', 'metric', '3c', 'J', 'K', 'F', 'F_alpha', 'F_beta'}
        require(len(checks) == len(expected) and {op['item'] for op in checks} == expected,
                'Incomplete or duplicate operator checks')
    else:
        require(len(scope.get('CUDA_RESIDENT_SCF', [])) == 1, 'Expected one resident SCF session')
        result['resident'] = scope['CUDA_RESIDENT_SCF'][0]
        traffic = observed['resources'].get('CUDA_SCF_TRANSFERS', [])
        require(len(traffic) == 1, 'Missing resident transfer statistics')
        result['transfers'] = traffic[0]
        # On this small test all planes and history fit. Only SCFStep and
        # solver status scalars may return during the iteration loop.
        require(traffic[0]['iteration_h2d'] == 0 and
                0 < traffic[0]['iteration_d2h'] < 8 * result['resident']['n']**2 and
                traffic[0]['diis_mapped_read_bytes'] == traffic[0]['diis_mapped_write_bytes'] == 0,
                'Unexpected resident SCF matrix transfers')
        reference = records(text, 'CUDA_OPEN_REFERENCE')
        if row['converged']:
            require(len(reference) == 1 and all(reference[0][key] == 'device' for key in ('natural', 'rdm', 'spin'))
                    and row['nalpha'] <= reference[0]['rank'] <= row['nalpha'] + row['nbeta'],
                    'Invalid open-shell reference')
            result['reference'] = reference[0]
        else:
            require(not reference, 'Unconverged SCF exported a reference')
        final = result['precision'] = scope['CUDA_SCF_PRECISION'][0]
        evaluations = final['fast_evaluations'] + final['final_evaluations']
        # Fast mode can recompute the same density when switching to 18 moduli.
        require(0 <= evaluations - row['iterations'] <= int(args.precision == 'fast'),
                'Inconsistent SCF evaluation count')

    # The atomic guess is outside jk_calls. Each density then needs J and
    # K_alpha, followed by K_beta alone.
    calls = observed['resources'].get('CUDA_JK', [])
    require(len(calls) == row['jk_calls'] + 1 and row['jk_calls'] == 2 * evaluations,
            'Incomplete CUDA J/K history')
    require(calls[0]['coulomb'] == 1 and
            all((op['rank'], op['coulomb']) == ((5, 1) if i % 2 == 0 else (4, 0))
                for i, op in enumerate(calls[1:])), 'Incorrect spin contractions')


def check(folder, binary, args, gpu):
    spec = json.loads((INPUTS / 'li3/rohf.json').read_text())
    mol, hf = spec['bagel']
    hf['title'] = args.method
    if gpu:
        mol['gpu']['precision'] = args.precision
        if args.verify:
            mol['gpu']['verify'] = True
    else:
        del mol['gpu']
    folder.mkdir()
    write(folder / 'input.json', spec)
    env = settings(args.threads, args.device if gpu else '')
    with (args.lock.open('a') if gpu else nullcontext()) as lock:
        if gpu:
            fcntl.flock(lock, fcntl.LOCK_EX)
        stats = launch([str(binary), 'input.json'], folder, env)
    write(folder / 'exit.json', stats)
    text = (folder / 'run.log').read_text(errors='replace')
    result = dict(execution=stats['code'] == 0 and 'EXCEPTION RAISED' not in text,
                  timing='process_only', wall_s=stats['wall_s'], convergence=False, coverage=False)
    try:
        rows = records(text, args.method.upper() + '_RESULT')
        require(len(rows) == 1, f'Expected one SCF result, found {len(rows)}')
        row = result['scf'] = rows[0]
        for field in ('energy', 's2', 'residual', 'iterations', 'jk_calls'):
            require(isinstance(row[field], (int, float)), f'Invalid {field}')
        result['convergence'] = (row['converged'] == 1 and 0 <= row['residual'] < hf['thresh']
                                 and 0 < row['iterations'] <= hf['maxiter'])
        require((row['nalpha'], row['nbeta']) == (5, 4), 'Expected the neutral Li3 doublet')
        require(row['backend'] == ('cuda' if gpu else 'cpu'), 'Unexpected SCF backend')
        if gpu:
            check_gpu(text, args, result)
        else:
            require(not records(text, 'CUDA_JK') and row['jk_calls'] == 0,
                    'Unexpected CUDA calls in CPU reference')
        result['coverage'] = True
    except (ValueError, KeyError, TypeError) as exc:
        result['error'] = str(exc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('rohf', 'uhf'), default='rohf')
    parser.add_argument('--precision', choices=PRECISIONS, help='Resident GPU profile (default fast)')
    parser.add_argument('--verify', action='store_true', help='Compare operators with host-controlled FP64 SCF')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory')
    parser.add_argument('--device', default='0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--lock', type=Path)
    args = parser.parse_args()
    if args.verify and args.precision not in (None, 'fp64'):
        parser.error('--verify only supports --precision fp64')
    args.precision = args.precision or ('fp64' if args.verify else 'fast')
    require(args.device.isdecimal() and 0 < args.threads <= len(os.sched_getaffinity(0)),
            'Use one GPU index and threads within CPU affinity')
    for name in ('BAGEL_CPU_BINARY', 'BAGEL_GPU_BINARY'):
        if not os.getenv(name):
            parser.error(f'Set {name} to the corresponding BAGEL executable')
    if not args.lock:
        args.lock = Path(os.environ.get('BAGEL_WORK', LOCAL)) / f'.gpu{args.device}.lock'
        args.lock.parent.mkdir(parents=True, exist_ok=True)
    binaries = {key: Path(os.environ[f'BAGEL_{key.upper()}_BINARY']).resolve(strict=True)
                for key in ('cpu', 'gpu')}
    args.output.mkdir(parents=True)
    write(args.output / 'system.json', describe(args.device, binaries.values()))
    runs = {key: check(args.output / key, exe, args, key == 'gpu') for key, exe in binaries.items()}
    report = dict(method=args.method, precision=args.precision, threads=args.threads, device=args.device,
                  verify=args.verify, runs=runs,
                  accuracy=None, accepted=False)
    valid = all(row['execution'] and row['convergence'] and row['coverage'] for row in runs.values())
    if valid:
        cpu, gpu = runs['cpu']['scf'], runs['gpu']['scf']
        report['accuracy'] = energy(cpu['energy'], gpu['energy'])
        report['s2_abs_diff'] = abs(cpu['s2'] - gpu['s2'])
    write(args.output / 'report.json', report)
    print(json.dumps(report, indent=2))
    return int(not valid or any('error' in r for r in runs.values()) or
               report['accuracy']['accuracy'] == 'investigate' or
               any(op['accuracy'] == 'investigate' for op in runs['gpu'].get('operator_checks', [])))


if __name__ == '__main__':
    raise SystemExit(main())
