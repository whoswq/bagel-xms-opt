"""Compare full precision converged DF-RHF energies and retain all timing logs."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.gpu.bench.accuracy import ENERGY as ENERGY_ATOL_EH, energy as compare_energy
from tools.gpu.bench.prepare import PRECISIONS
from tools.gpu.bench.report import precision_errors
from tools.gpu.bench.timings import observe

PIPELINE_MODES = ('pipeline', 'resident', 'resident-stream')
GPU_MODES = ('auto', 'dense', 'packed', 'stream', 'direct', 'jk', *PIPELINE_MODES)
# Reject obsolete input decks before launching the CPU reference.
REMOVED_OPTIONS = frozenset("""
    ozaki ozaki_moduli ozaki2 ozaki2_fixed_moduli ozaki2_metric_moduli ozaki2_exchange_moduli
    iteration_moduli response_moduli reference_metric metric_inverse adaptive_precision adaptive_scf
    adaptive_casscf adaptive_davidson adaptive_schur trial_fp32 cumulative_recovery
""".split())
STEP_ENERGY_RTOL = 1.e-10
STEP_ENERGY_ATOL_EH = 1.e-11


def check_energy(ref, energy):
    """Absolute error in Hartree for a converged energy or energy gap."""
    error = abs(energy-ref)
    return dict(error=error, abs_fallback=0, failed=int(not error <= ENERGY_ATOL_EH))


def check_step_energy(ref, energy, rtol=STEP_ENERGY_RTOL):
    """Scale-dependent diagnostic for intermediate steps and historical comparisons."""
    error = abs(energy-ref)
    rel = rtol*max(abs(energy), abs(ref))
    passed = math.isfinite(error) and error <= max(rel, STEP_ENERGY_ATOL_EH)
    return dict(error=error, abs_fallback=int(passed and error > rel), failed=int(not passed))


def matrix_checks(log):
    # BAGEL repeats the failing GPU_CHECK inside its exception message.
    return re.findall(r'^[ \t]*GPU_CHECK (\S+) .*?abs_fallback=(\d+) failed=(\d+)', log, re.MULTILINE)


def parse(log, gpu, verify):
    exception = re.search(r'EXCEPTION RAISED:?[ \t]*(.*)', log)
    if exception:
        raise ValueError(exception.group(1).strip() or 'BAGEL exception')
    results = re.findall(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
    if len(results) != 1 or gpu != ('CUDA DF-RHF device=' in log):
        raise ValueError('missing convergence record or unexpected backend')
    energy, residual, iters = results[0]
    if not all(math.isfinite(float(x)) for x in (energy, residual)):
        raise ValueError('nonfinite result')
    checks = matrix_checks(log)
    labels = [label for label, _, _ in checks]
    if verify and {labels.count(label) for label in ('J', 'K', 'F')} not in ({1}, {int(iters)+1}):
        raise ValueError('incomplete J/K/F verification')
    if verify and 'integrals=cuda' in log and not {'S','T','V','metric','3c'} <= set(labels):
        raise ValueError('incomplete integral verification')
    peak_bytes = max(map(int, re.findall(r'peak_df_bytes=(\d+)', log)), default=None)
    jk = [float(x) for x in re.findall(r'CUDA_JK seconds=(\S+)', log)]
    return dict(energy=float(energy), residual=float(residual), iterations=int(iters),
                peak_df_bytes=peak_bytes, jk_seconds=math.fsum(jk) if jk else None, checks=len(checks),
                abs_fallback=sum(int(x) for _, x, _ in checks),
                failed=sum(int(x) for _, _, x in checks))


def gpu_options(gpu, mode, verify, precision=None):
    removed = REMOVED_OPTIONS.intersection(gpu)
    if removed:
        raise ValueError('removed GPU options: ' + ', '.join(sorted(removed)) + '. Use precision instead')
    if mode not in GPU_MODES:
        raise ValueError('unknown GPU mode')
    if precision is None:
        precision = gpu.get('precision', 'fast')
    if precision not in PRECISIONS:
        raise ValueError('unknown GPU precision')
    pipeline = mode in PIPELINE_MODES
    if pipeline and verify:
        raise ValueError('pipeline supports final-energy comparisons only')
    opt = dict(gpu, enabled=True, profile=True, verify=verify, integrals=mode != 'jk',
               precision=precision, pipeline=pipeline,
               df_storage='auto' if pipeline or mode == 'jk' else mode)
    whitening = gpu.get('whitening', 'auto')
    if whitening != 'auto' and (whitening != 'spectral' or mode not in ('resident', 'resident-stream')
                                or precision == 'fp64'):
        raise ValueError('spectral whitening requires a resident Ozaki II job')
    opt.pop('resident_scf', None)
    if pipeline:
        opt['resident_scf'] = mode != 'pipeline'
    if mode == 'resident-stream':
        opt['df_storage'] = 'stream'
    return opt


def scf_retries(log):
    records = re.findall(r'CUDA_SCF_PRECISION (.*)', log)
    if not records or records == ['trials=0 reason=nonresident']:
        return 0
    if len(records) != 1:
        raise ValueError('ambiguous SCF precision record')
    fields = dict(item.split('=', 1) for item in records[0].split())
    if 'fast_evaluations' in fields:
        # The first high-precision residual repeats the last fast density.
        return int(int(fields['fast_evaluations']) > 0)
    # Historical logs used an explicit retry count.
    if fields.get('final') != 'fp64' or not fields.get('retries', '').isdigit():
        raise ValueError('missing final FP64 orbital verification')
    return int(fields['retries'])


def check_backend(log, options):
    precision = options['precision']
    resident_scf = options.get('resident_scf', False)
    mixed = resident_scf and precision != 'fp64'
    scope = observe(log, ('energy',))['coverage']
    if any(not isinstance(row.get(key), int) for row in scope.get('CUDA_SCF_PRECISION', [])
           for key in ('fast_evaluations', 'final_evaluations')):
        raise ValueError('invalid SCF evaluation counts')
    errors = list(precision_errors(scope, precision, 'rhf'))
    if errors:
        raise ValueError(', '.join(errors))
    if ('CUDA Ozaki II GEMMul8 ' in log) != mixed:
        raise ValueError('unexpected Ozaki II selection')
    if ('CUDA_PIPELINE ' in log) != options['pipeline']:
        raise ValueError('unexpected pipeline selection')
    setup = scope.get('CUDA_RESIDENT_SCF', [])
    if len(setup) != int(resident_scf):
        raise ValueError('unexpected resident SCF selection')
    if resident_scf and 'orbital_moduli' not in setup[0]:
        raise ValueError('missing initial orbital precision')
    if not resident_scf and ('CUDA_SCF_PHASE' in scope or 'CUDA_SCF_PRECISION' in scope):
        raise ValueError('unexpected resident SCF precision record')
    if options['pipeline'] and not mixed:
        if ('CUDA_METRIC source=cuda method=fp64 moduli=0 ' not in log or
                'CUDA_NATIVE_DF whitening=dgemm coulomb=dgemv half=dgemm exchange=dsyrk' not in log or
                any(t in scope for t in ('CUDA_SPECTRAL', 'CUDA_CHOLESKY', 'CUDA_CHOLESKY_FALLBACK'))):
            raise ValueError('unexpected FP64 metric or DF precision')
    if mixed:
        metrics = scope.get('CUDA_METRIC', [])
        if (scope.get('rhf_ozaki_moduli') != ['20/20/20'] or len(metrics) != 1 or
                metrics[0].get('source') != 'cuda' or metrics[0].get('moduli') != 20 or
                metrics[0].get('method') not in ('cholesky', 'spectral') or 'CUDA_NATIVE_DF ' in log):
            raise ValueError('unexpected metric source or precision')
        metric = metrics[0]
        method = metric['method']
        fallbacks = scope.get('CUDA_CHOLESKY_FALLBACK', [])
        if (len(fallbacks) > 1 or (fallbacks and not fallbacks[0].get('reason')) or
                (method == 'cholesky' and (fallbacks or 'CUDA_SPECTRAL' in scope)) or
                (method == 'spectral' and 'CUDA_CHOLESKY' in scope) or
                (options.get('whitening') == 'spectral' and (fallbacks or method != 'spectral'))):
            raise ValueError('inconsistent GPU whitening selection')
        checks = scope.get('CUDA_' + method.upper(), [])
        if (len(checks) != 1 or checks[0].get('correction_moduli') != 20 or
                checks[0].get('whitening_moduli') != 20 or
                not isinstance(checks[0].get('steps'), int) or checks[0]['steps'] < 0 or
                not isinstance(checks[0].get('initial'), (int, float)) or
                not isinstance(checks[0].get('final'), (int, float)) or
                not 0 <= checks[0]['initial'] < math.inf or
                not 0 <= checks[0]['final'] <= 1.e-12):
            raise ValueError('missing or failed whitening check')
        if method == 'cholesky':
            cert = checks[0]
            lower, margin, cutoff = cert.get('lower_bound'), cert.get('margin'), metric.get('cutoff')
            if (metric.get('removed') != 0 or not isinstance(metric.get('n'), int) or
                    cert.get('rank') != metric['n'] or metric['n'] <= 0 or
                    not all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0
                            for x in (lower, margin, cutoff)) or lower <= cutoff + margin):
                raise ValueError('invalid full-rank Cholesky certificate')
    if resident_scf:
        transfers = re.findall(r'CUDA_SCF_TRANSFERS iteration_h2d=(\d+) iteration_d2h=(\d+)', log)
        plan = re.findall(r'CUDA_PIPELINE .*?resident=(\d+) .*?spill_bytes=(\d+)', log)
        if len(transfers) != 1 or len(plan) != 1:
            raise ValueError('missing resident SCF transfer or storage record')
        resident, spilled = map(int, plan[0])
        uploaded, downloaded = map(int, transfers[0])
        if options['df_storage'] == 'stream' and (resident or not spilled):
            raise ValueError('expected host-resident DF')
        iterations = int(re.search(r'RHF_RESULT .*?iterations=(\d+)', log)[1])
        mapped = re.search(r'diis_mapped_write_bytes=(\d+)', log)
        writes = int(mapped[1]) if mapped else 0
        row = scope['CUDA_SCF_PRECISION'][0]
        evaluations = iterations + int(precision == 'fast')
        if (row['fast_evaluations'] + row['final_evaluations'] != evaluations or
                row['orbital_moduli'] != scope['CUDA_SCF_PHASE'][-1]['orbital_moduli']):
            raise ValueError('unexpected SCF precision or number of density evaluations')
        # Each recorded calibration retrieves all three squared norms
        # for 128 CUDA blocks (ozaki::detail::validate). The other SCF
        # transfers are still bounded independently below.
        probes = row.get('product_probes', 0)
        if probes != len(scope.get('CUDA_SCF_ROUTE', [])):
            raise ValueError('unexpected HF calibration count')
        diagnostic = probes * 3 * 128 * 8
        if uploaded != evaluations * spilled or not 0 < downloaded - writes - diagnostic <= 64 * evaluations:
            raise ValueError('unexpected resident SCF transfer volume')
        return dict(resident_aux=resident, spill_bytes=spilled,
                    iteration_h2d=uploaded, iteration_d2h=downloaded)
    if options['pipeline']:
        return
    records = re.findall(r'CUDA df_storage=(\S+) integrals=(\S+)', log)
    if len(records) != 1:
        raise ValueError('missing or ambiguous CUDA storage record')
    storage, integrals = records[0]
    if storage not in ('dense', 'packed', 'stream', 'direct') or options['df_storage'] not in ('auto', storage):
        raise ValueError('unexpected CUDA storage selection')
    if integrals != ('cuda' if options['integrals'] else 'cpu'):
        raise ValueError('unexpected integral backend')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('input', type=Path, help='BAGEL molecule + hf input')
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpu-binary', type=Path, help='alternate CPU DF-RHF executable for the same input')
    parser.add_argument('--cpu-metric', choices=('standard', 'chol_svd'),
                        help='select an independent CPU Coulomb metric for the comparison only')
    parser.add_argument('--compensated-cpu', action='store_true',
                        help='use the split-product CPU DF reference for the energy check')
    parser.add_argument('--cpu-repeat', type=int, help='number of CPU runs (defaults to --repeat)')
    parser.add_argument('--energy-rtol', type=float, choices=(1e-12, 1e-10),
                        help='also report the historical relative diagnostic, independent of acceptance')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--modes', nargs='+', choices=GPU_MODES,
                        help='defaults to resident, or auto with --verify. Nonresident modes use native FP64')
    parser.add_argument('--precision', choices=PRECISIONS,
                        help='override molecule.gpu.precision (default fast)')
    parser.add_argument('--verify', action='store_true', help='check initial-density operators on fixed inputs')
    args = parser.parse_args()
    if not args.modes:
        args.modes = ['auto' if args.verify else 'resident']
    if args.repeat < 1 or (args.cpu_repeat is not None and args.cpu_repeat < 1):
        parser.error('repeat counts must be positive')
    data = json.loads(args.input.read_text())
    mol, hf = data['bagel']
    gpu = mol.pop('gpu', {})
    try:
        options = {mode: gpu_options(gpu, mode, args.verify, args.precision) for mode in args.modes}
    except ValueError as exc:
        parser.error(str(exc))
    compensated = hf.pop('compensated_df', False)
    if not isinstance(compensated, bool):
        parser.error('hf.compensated_df must be a boolean')
    compensated = compensated or args.compensated_cpu
    hf['report_scf'] = True
    args.output.mkdir(parents=True, exist_ok=True)
    records, medians = [], {}
    ref = None
    cpu_reference = 'compensated_df' if compensated else 'conventional'
    for mode in ['cpu', *args.modes]:
        if mode == 'cpu' and compensated:
            hf['compensated_df'] = True
        elif mode != 'cpu':
            hf.pop('compensated_df', None)
            mol['gpu'] = options[mode]
        path = args.output / f'{mode}.json'
        deck = data
        if mode == 'cpu' and args.cpu_metric:
            deck = dict(data, bagel=[dict(mol, df_metric=args.cpu_metric), hf])
            cpu_reference += '/' + args.cpu_metric
        path.write_text(json.dumps(deck, indent=2)+'\n')
        binary = args.cpu_binary if mode == 'cpu' and args.cpu_binary else args.binary
        times = []
        repeats = args.cpu_repeat if mode == 'cpu' and args.cpu_repeat else args.repeat
        for i in range(repeats):
            log = args.output / f'{mode}-{i}.log'
            with log.open('w') as f:
                start = time.perf_counter()
                proc = subprocess.run([binary.resolve(),path.resolve()], stdout=f,
                                      stderr=subprocess.STDOUT, cwd=args.output)
                seconds = time.perf_counter()-start
            try:
                output = log.read_text()
                result = parse(output, mode!='cpu', args.verify and mode!='cpu')
                if ('CPU RHF compensated DF reference' in output) != (mode == 'cpu' and compensated):
                    raise ValueError('unexpected CPU compensation mode')
                if mode == 'cpu' and 'CPU RHF compensated DF reference (spectral, CPU eigensolver)' in output:
                    cpu_reference = 'spectral_compensated_df'
                if mode != 'cpu':
                    result.update(check_backend(output, mol['gpu']) or {})
                    result['precision'] = mol['gpu']['precision'] if mol['gpu'].get('resident_scf') else 'fp64'
                if proc.returncode:
                    raise ValueError(f'exit status {proc.returncode}')
                threshold = hf.get('thresh_scf',hf.get('thresh',1.e-8))
                if result['residual'] >= threshold:
                    raise ValueError('SCF residual exceeds requested threshold')
                if ref is None:
                    ref = result['energy']
                diff = compare_energy(ref, result['energy'])
                result.update(diff)
                if args.energy_rtol is not None:
                    result['relative_diagnostic'] = check_step_energy(ref, result['energy'], args.energy_rtol)
            except ValueError as exc:
                checks = matrix_checks(output)
                result = dict(failed=max(1, sum(int(f) for _, _, f in checks)),
                              abs_fallback=sum(int(a) for _, a, _ in checks),
                              checks=len(checks), reason=str(exc))
            records.append(dict(mode=mode, run=i, seconds=seconds, **result))
            print(json.dumps(records[-1]), flush=True)
            if not result['failed']:
                times.append(seconds)
        if times:
            medians[mode] = statistics.median(times)
    summary = dict(cpu_reference=cpu_reference, requested_precision=options[args.modes[0]]['precision'],
                   energy_atol_Eh=ENERGY_ATOL_EH, diagnostic_rtol=args.energy_rtol,
                   median_seconds=medians, speedup={k:medians['cpu']/t for k,t in medians.items() if 'cpu' in medians},
                   investigate=sum(r.get('accuracy') == 'investigate' for r in records),
                   abs_fallback=sum(r['abs_fallback'] for r in records),
                   failed=sum(r['failed'] for r in records))
    print(json.dumps(summary))
    (args.output/'results.json').write_text(json.dumps(dict(summary, runs=records),indent=2)+'\n')
    return int(bool(summary['failed'] or summary['investigate']))


if __name__ == '__main__':
    from tools.gpu.bench.compat import forward
    forward('rhf')
    raise SystemExit(main())
