"""Prepare, run and compare geometry-started DF-ADC(2) singlets against CPU FP64."""
import argparse
from contextlib import contextmanager
from math import isclose
import os
from pathlib import Path
import signal
from threading import Event, Thread

from . import accuracy
from .cases import CASES, DEFAULT, LOCAL, base
from .environment import describe, executable, settings
from .precision import precision_errors
from .prepare import write
from .report import read
from .run import device_lock, launch
from .timings import observe, records, require


RSS_LIMIT = 60_000_000_000
RSS_GUARD = 58_000_000_000
CONVERGENCE_ERRORS = ('did not converge', 'Convergence not reached', 'Max iteration reached')
PRECISIONS = ('fp64', 'fast')


def deck(name, backend, *, single=False, precision='fp64'):
    require(name in DEFAULT and backend in ('cpu', 'gpu'), 'Expected a standard case and cpu or gpu')
    require(precision in PRECISIONS, 'Invalid ADC precision')
    mol, hf, _, cas = base(name)['bagel']
    require(hf['title'] == 'hf' and not cas['nspin'] and cas['nstate'] > 1, 'Expected closed-shell singlets')
    gpu = backend == 'gpu'
    if gpu:
        mol['gpu'].update(device=0, precision=precision)  # logical device after CUDA_VISIBLE_DEVICES
    else:
        mol.pop('gpu', None)
    adc = dict(title='adc(2)', gpu=gpu, precision=precision if gpu else 'fp64', ncore=CASES[name]['frozen'],
               nroots=1 if single else cas['nstate']-1, thresh=1.e-8, maxiter=80, space=32, memory_mb=48000)
    return dict(bagel=[mol, hf, adc])


def parse(log, name, backend, *, single=False, precision='fp64'):
    """Verify the physical space, individual roots and actual RHF and ADC backends."""
    require(not any(s in log for s in ('EXCEPTION RAISED:', *CONVERGENCE_ERRORS)),
            'BAGEL exception or solver failure')
    _, hf, method = deck(name, backend, single=single, precision=precision)['bagel']
    case = CASES[name]
    nocc = case['electrons'] // 2
    dim, = records(log, 'ADC_DIM')
    require((dim['o'], dim['v'], dim['q'], dim['frozen']) ==
            (nocc-method['ncore'], case['ao']-nocc, case['aux'], method['ncore']), 'Unexpected ADC space')
    scf, = records(log, 'RHF_RESULT')
    threshold, = records(log, 'RHF_THRESH')
    require(threshold['scf'] == hf['thresh'], 'Unexpected RHF threshold')
    adc, = records(log, 'ADC_RESULT')
    require(abs(scf['energy'] + adc['correlation'] - adc['mp2']) <= accuracy.ENERGY,
            'Inconsistent MP2 energy')
    roots = records(log, 'ADC_ROOT')
    count = method['nroots']
    require(adc['nroots'] == count and [r['root'] for r in roots] == list(range(1, count+1)),
            'Missing, duplicate or unordered roots')
    require(all(a['omega'] <= b['omega'] for a, b in zip(roots, roots[1:])), 'Unsorted energies')
    for r in roots:
        require(abs(adc['mp2'] + r['omega'] - r['total']) <= accuracy.ENERGY,
                'Inconsistent excited total energy')
        require(isclose(r['eV'], 27.211386*r['omega'], rel_tol=5.e-8, abs_tol=1.e-9), 'Invalid eV conversion')
        require(0 <= r['singles'] <= 1 + 1.e-12, 'Invalid singles weight')
    require(min(adc['transform_s'], adc['adc_s']) >= 0 and adc['matvecs'] >= count,
            'Invalid ADC timing or action count')
    converged = (0 <= scf['residual'] <= threshold['scf'] and 0 < scf['iterations'] <= hf['maxiter']
                 and adc['converged'] == 1 and 0 < adc['iterations'] <= method['maxiter']
                 and all(0 <= r['residual'] <= method['thresh'] for r in roots))

    evidence = observe(log, ['energy'])
    scope = evidence['coverage']
    cuda = records(log, 'ADC_CUDA')
    requested = method['precision']
    scf_work = scope.get('CUDA_SCF_PRECISION', [])
    actual = dict(rhf='gpu' if scope['rhf'] == 'cuda' else 'cpu', adc=adc['backend'])
    errors = []
    reference = records(log, 'CUDA_ADC_REFERENCE')
    handoff = records(log, 'CUDA_ADC_HANDOFF')
    plan = records(log, 'ADC_PLAN')
    if actual['rhf'] == 'gpu':
        if reference and reference != [dict(precision='fp64')]:
            errors.append('Unexpected ADC reference arithmetic')
        errors.extend(precision_errors(scope, requested, 'rhf', native_reference=bool(reference)))
        # At the fast-to-final transition RHF evaluates the same density twice.
        evaluations = [r.get('fast_evaluations', 0) + r.get('final_evaluations', 0) for r in scf_work]
        if (evaluations != [scf['iterations'] + int(requested == 'fast' and not reference)]
                or not evidence['resources'].get('CUDA_JK')):
            errors.append('Missing resident GPU RHF work')
        if ([r.get('device') for r in records(log, 'CUDA DF-RHF')] != [0]
                or [r.get('device') for r in scope.get('GPU_REQUEST', [])] != [0]
                or any(r.get('device', 0) != 0 for r in cuda)):
            errors.append('Expected a single visible device at logical index 0')
    if actual['adc'] == 'gpu' and (len(cuda) != 1 or cuda[0].get('bytes', 0) <= 0):
        errors.append('Missing ADC device allocation')
    if backend == 'cpu' and (cuda or handoff or reference or scope.get('GPU_REQUEST')
                             or evidence['resources'].get('CUDA_JK')):
        errors.append('Unexpected CUDA activity')
    work = cuda[0] if len(cuda) == 1 else {}
    accelerated = records(log, 'ADC_ACCEL')
    errors.extend(_search_errors(adc, dim, requested, work, plan, accelerated))
    if plan:
        if (len(plan) != 1 or plan[0].get('backend') != actual['adc'] or not 0 < plan[0].get('tile', 0) <= dim['o']
                or plan[0].get('bytes', 0) <= 0):
            errors.append('Invalid ADC workspace plan')
        elif actual['adc'] == 'gpu' and (plan[0].get('reuse_df') != work.get('reuse_df')
                                        or plan[0]['bytes'] + plan[0].get('scratch', 0) != work.get('bytes')):
            errors.append('Inconsistent ADC workspace or handoff')
    if work.get('reuse_df') and ([r.get('device') for r in handoff] != [1]
                                 or handoff[0].get('host_ao') not in (0, 1)):
        errors.append('Missing resident DF transfer')
    if (adc['precision'] not in ('fp64', requested) or adc.get('verification', 'fp64') != 'fp64'
            or any(value != backend for value in actual.values())):
        errors.append('Unexpected precision or backend')
    return dict(convergence=converged, coverage='mismatch' if errors else 'matched', actual=actual,
                backend_errors=errors, fallback=scope['fallback'], dimensions=dim, rhf=scf, adc=adc,
                precision_requested=requested, scf_precision=scf_work, reference=reference,
                plan=plan, handoff=handoff, cuda=cuda, accelerated=accelerated, roots=roots, stages_s=evidence['stages_s'])


def _search_errors(adc, dim, requested, work, plan, accelerated):
    """Validate the arithmetic and workspace separately from the physical results."""
    count = adc['nroots']
    stages = [a.get('stage') for a in accelerated]
    if accelerated and (adc['backend'] != 'gpu' or requested != 'fast'
                        or stages not in (['mp2'], ['mp2', 'refine'])):
        yield 'Unexpected ADC mixed product stage'
    for a in accelerated:
        if (a.get('moduli') != 20 or any(not isinstance(a.get(key), int) or a[key] < 0 for key in
                ('probes', 'rejected', 'int8_calls', 'native_calls', 'reuse', 'scratch'))
                or a['rejected'] > a['probes'] or a['reuse'] > a['int8_calls']
                or (a['int8_calls'] and (a['rejected'] == a['probes'] or not a['scratch']))
                or not isinstance(a.get('max_error'), (float, int)) or a['max_error'] < 0
                or (a['max_error'] > 1.e-12 and not a['rejected'])):
            yield 'Inconsistent ADC GEMMul8 evidence'
    if 'compressed' in work:
        if (not 0 <= work.get('encoded_reuse', -1) <= work['compressed'] <= adc['matvecs']
                or (work['compressed'] and not work.get('fp32_products'))
                or work.get('vv_hits', 0) < 0 or work.get('vv_cache', 0) not in (0, 4*dim['v']**2*dim['q'])
                or (work.get('vv_hits') and not work.get('vv_cache'))
                or (requested == 'fp64' and work.get('vv_cache'))):
            yield 'Inconsistent ADC compressed panels or cache'
        if 'ozaki_peak' in work and (work['ozaki_peak'] != max((a.get('scratch', 0) for a in accelerated), default=0)
                or not plan or work['ozaki_peak'] + work.get('vv_cache', 0) > plan[0].get('scratch', 0)):
            yield 'Inconsistent ADC acceleration workspace'
    keys = ('block_pairs', 'df_pairs', 't_pairs', 'dense_pairs')
    if any(k in work for k in keys):
        pairs, df_pairs, t_pairs, dense_pairs = [work.get(k) for k in keys]
        # Archived searches could stack the dense fold independently of
        # the B_vv products when the latter were already cached.
        if (any(type(n) is not int or n < 0 for n in (pairs, df_pairs, t_pairs, dense_pairs))
                or t_pairs != pairs or max(dense_pairs, df_pairs) > pairs
                or (dense_pairs > df_pairs and not work.get('vv_cache'))
                or 2*pairs > adc['matvecs'] - work.get('exact_actions', 0)
                or 2*pairs > work.get('compressed', 0)
                or (pairs and (requested != 'fast' or count < 2 or not work.get('fp32_products')
                               or not plan or plan[0].get('spill_bytes', 0)))
                or (dense_pairs and (not plan or plan[0].get('tile') != dim['o']))):
            yield 'Inconsistent ADC block action evidence'
    # Older FP64 logs have no mixed-search counters or separate verification tag.
    if requested == 'fast' or 'fp32_products' in work or 'exact_actions' in work:
        products, exact = work.get('fp32_products'), work.get('exact_actions')
        if (adc.get('verification') != 'fp64' or not isinstance(products, int) or products < 0
                or not isinstance(exact, int) or not count <= exact <= adc['matvecs']
                or adc['precision'] != ('fast' if products else 'fp64')):
            yield 'Inconsistent ADC search or FP64 verification'


def read_run(folder, name, backend, *, single=False, precision='fp64'):
    row = dict(execution='incomplete', coverage='unknown', convergence=None, accepted=False)
    try:
        status = read(folder/'exit.json')
        row.update(execution='completed' if status['code'] == 0 else 'failed', timing=status)
        require(status['code'] is not None, status.get('error', 'Launch failed'))
        require(status['unchanged'] and (folder/'run.log').stat().st_size == status['log_bytes'],
                'Executable changed or truncated log')
        log = (folder/'run.log').read_text(errors='replace')
        if any(s in log for s in CONVERGENCE_ERRORS):
            row['convergence'] = False
        require(status['code'] == 0, status.get('error', f"Exit code {status['code']}"))
        require(status['wall_s'] > 0 and 0 < status['peak_rss_kib'] * 1024 < RSS_LIMIT,
                'Invalid timing or host memory limit exceeded')
        require(read(folder/'input.json') == deck(name, backend, single=single, precision=precision),
                'Input differs from standard deck')
        row.update(parse(log, name, backend, single=single, precision=precision))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        row['error'] = str(exc)
    return row


def compare(runs):
    usable = all(r['execution'] == 'completed' and r['convergence'] and 'error' not in r for r in runs.values())
    result = dict(runs=runs, accepted=False, accuracy={}, accuracy_status='unpaired')
    if usable and len(runs) == 2:
        cpu, gpu = runs['cpu'], runs['gpu']
        energies = [[r['adc']['mp2']] + [root['total'] for root in r['roots']] for r in (cpu, gpu)]
        delta = result['accuracy']
        delta.update(accuracy.states(*energies))
        delta['rhf'] = accuracy.energy(cpu['rhf']['energy'], gpu['rhf']['energy'])
        delta['correlation'] = accuracy.energy(cpu['adc']['correlation'], gpu['adc']['correlation'])
        for a, b in zip(cpu['roots'], gpu['roots']):
            delta[f"omega{a['root']}"] = accuracy.energy(a['omega'], b['omega'])
        result['accuracy_status'] = max((d['accuracy'] for d in delta.values()), key=accuracy.LEVELS.index)
    result['passed'] = bool(usable and all(r['coverage'] == 'matched' for r in runs.values())
                            and all(d['accuracy'] == 'within_target' for d in result['accuracy'].values()))
    if (result['passed'] and len(runs) == 2 and cpu['timing'].get('placement')
            and cpu['timing']['placement'] == gpu['timing'].get('placement')):
        result['wall_ratio'] = cpu['timing']['wall_s'] / gpu['timing']['wall_s']
    return result


def guard(pid, done):
    """Leave headroom below the external 60 GB cap. CUDA reserves a much larger virtual address space."""
    stat = Path(f'/proc/{pid}/statm')
    page = os.sysconf('SC_PAGE_SIZE')
    while not done.wait(.05):
        try:
            if int(stat.read_text().split()[1]) * page >= RSS_GUARD:
                os.kill(pid, signal.SIGKILL)
                return
        except (FileNotFoundError, ProcessLookupError):
            return


@contextmanager
def monitor_rss(pid):
    done = Event()
    worker = Thread(target=guard, args=(pid, done), daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()


def execute(args, folder, mode, binary, system):
    gpu = mode == 'gpu'
    env = settings(args.threads, args.device if gpu else '')
    cmd = [str(binary), 'input.json']
    write(folder/'metadata.json', dict(command=cmd, system=system, settings={k: v for k, v in env.items()
          if k.startswith(('CUDA_VISIBLE_DEVICES', 'OMP_', 'MKL_', 'KMP_', 'OPENBLAS_', 'I_MPI_'))}))
    print(folder, flush=True)
    try:
        with device_lock(args.lock if gpu else None):
            initial = system['builds'][str(binary)]['files']
            require(initial == executable(binary), 'Executable changed before launch')
            result = launch(cmd, folder, env, monitor=monitor_rss)
            if result['code'] == -signal.SIGKILL and result['peak_rss_kib']*1024 >= RSS_GUARD:
                result['error'] = 'Process exceeded the RSS guard'
            result.update(unchanged=initial == executable(binary),
                          placement=dict(host=os.uname().nodename, threads=args.threads, affinity=system['affinity']))
    except (OSError, ValueError) as exc:
        result = dict(code=None, error=str(exc))
    write(folder/'exit.json', result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'compare'))
    parser.add_argument('--out', type=Path, required=True, help='Root for CASE/{cpu,gpu} directories')
    parser.add_argument('--cases', choices=DEFAULT, nargs='+', default=DEFAULT)
    parser.add_argument('--single', action='store_true', help='Request only the first excited singlet')
    parser.add_argument('--backend', choices=('cpu', 'gpu', 'both'), default='both')
    parser.add_argument('--precision', choices=PRECISIONS, default='fp64',
                        help='GPU ADC search profile. Standard RHF, CPU and ADC verification use FP64.')
    parser.add_argument('--cpu-binary', type=Path, default=os.getenv('BAGEL_CPU_BINARY'))
    parser.add_argument('--gpu-binary', type=Path, default=os.getenv('BAGEL_GPU_BINARY'))
    parser.add_argument('--device', default='0', help='One physical GPU ordinal')
    parser.add_argument('--lock', type=Path, help='GPU lock, defaults to BAGEL_WORK/.gpuDEVICE.lock')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--report', type=Path, help='New comparison report, defaults to OUT/report.json')
    args = parser.parse_args(argv)
    if len(set(args.cases)) != len(args.cases):
        parser.error('Duplicate case')
    modes = ('cpu', 'gpu') if args.backend == 'both' else (args.backend,)
    if args.command == 'run':
        if not args.device.isdecimal() or not 0 < args.threads <= len(os.sched_getaffinity(0)):
            parser.error('Choose one GPU ordinal and a positive thread count within CPU affinity')
        binaries = {}
        for mode in modes:
            path = getattr(args, mode+'_binary')
            if not path or not path.is_file() or not os.access(path, os.X_OK):
                parser.error(f'Provide an executable --{mode}-binary or BAGEL_{mode.upper()}_BINARY')
            binaries[mode] = path.resolve()
        if 'gpu' in modes and not args.lock:
            root = Path(os.getenv('BAGEL_WORK', LOCAL))
            root.mkdir(parents=True, exist_ok=True)
            args.lock = root/f'.gpu{args.device}.lock'
        system = describe(args.device if 'gpu' in modes else None, binaries.values())
    report = {}
    for name in args.cases:
        runs = {}
        for mode in modes:
            folder = args.out/name/mode
            if args.command != 'compare':
                folder.mkdir(parents=True, exist_ok=True)
                path = folder/'input.json'
                spec = deck(name, mode, single=args.single, precision=args.precision)
                if args.command == 'run':
                    require(all(f == path for f in folder.iterdir()), f'Nonempty job directory {folder}')
                    if path.exists():
                        require(read(path) == spec, f'Unexpected input in {folder}')
                if args.command == 'prepare' or not path.exists():
                    write(path, spec)
            if args.command == 'prepare':
                continue
            if args.command == 'run':
                execute(args, folder, mode, binaries[mode], system)
            row = runs[mode] = read_run(folder, name, mode, single=args.single, precision=args.precision)
            if args.command == 'run':
                write(folder/'summary.json', row)
            print(name, mode, row['execution'], 'converged=', row['convergence'], row['coverage'],
                  row.get('error') or row['backend_errors'] or row['timing'], flush=True)
        if runs:
            report[name] = compare(runs)
            if report[name]['accuracy']:
                print(name, 'max_cpu_gpu_error_Eh=', max(d['error'] for d in report[name]['accuracy'].values()),
                      'pass' if report[name]['passed'] else 'check', flush=True)
    if args.command == 'compare':
        write(args.report or args.out/'report.json', report)
    return int(not all(r['passed'] for r in report.values()))


if __name__ == '__main__':
    raise SystemExit(main())
