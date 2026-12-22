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

PIPELINE_MODES = ('pipeline', 'resident', 'resident-stream', 'resident-fp64')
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


def gpu_options(gpu, mode, verify):
    opt = dict(gpu, enabled=True, profile=True, verify=verify, integrals=mode != 'jk')
    opt.pop('resident_scf', None)
    opt['pipeline'] = mode in PIPELINE_MODES
    opt['ozaki2'] = opt['pipeline'] or mode == 'ozaki2'
    opt['df_storage'] = 'auto' if opt['pipeline'] or mode in ('jk', 'fp64', 'ozaki2') else mode
    if opt['pipeline']:
        if verify:
            raise ValueError('pipeline supports final-energy comparisons only')
        # Keep the legacy CPU-metric control. With an explicit GPU
        # inverse, honor the choice of two-center integral provider.
        if opt.get('metric_inverse', 'cpu') == 'cpu':
            opt['reference_metric'] = True
        else:
            opt.setdefault('reference_metric', True)
        if mode != 'pipeline':
            opt['resident_scf'] = True
        elif opt.get('adaptive_scf', opt.get('adaptive_precision', False)):
            opt['resident_scf'] = False  # Preserve the nonresident control.
        if mode == 'resident-stream':
            opt['df_storage'] = 'stream'
        if mode == 'resident-fp64':
            # Keep the resident algorithm but remove both independent
            # sources of optional arithmetic (orbital trials and Ozaki).
            opt.update(ozaki2=False, reference_metric=False, metric_inverse='fp64',
                       adaptive_precision=False)
            for key in ('ozaki2_metric_moduli', 'ozaki2_exchange_moduli', 'adaptive_scf'):
                opt.pop(key, None)
    elif mode == 'fp64':
        opt['reference_metric'] = False
    return opt


def scf_retries(log):
    records = re.findall(r'CUDA_SCF_PRECISION (.*)', log)
    if not records or records == ['trials=0 reason=nonresident']:
        return 0
    if len(records) != 1:
        raise ValueError('ambiguous SCF precision record')
    fields = dict(item.split('=', 1) for item in records[0].split())
    if fields.get('final') != 'fp64' or not fields.get('retries', '').isdigit():
        raise ValueError('missing final FP64 orbital verification')
    return int(fields['retries'])


def check_backend(log, options):
    if ('CUDA Ozaki II GEMMul8 ' in log) != options['ozaki2']:
        raise ValueError('unexpected Ozaki II selection')
    if ('CUDA_PIPELINE ' in log) != options['pipeline']:
        raise ValueError('unexpected pipeline selection')
    if ('CUDA_RESIDENT_SCF ' in log) != options.get('resident_scf', False):
        raise ValueError('unexpected resident SCF selection')
    if options['pipeline'] and not options['ozaki2']:
        if ('CUDA_METRIC source=cuda method=fp64 moduli=0 ' not in log or
                'CUDA_NATIVE_DF whitening=dgemm coulomb=dgemv half=dgemm exchange=dsyrk' not in log or
                not re.search(r'CUDA_RESIDENT_SCF .*?orbital_moduli=0\b', log) or
                any(flag in log for flag in ('CUDA_SCF_PRECISION ', 'CUDA_SCF_EXCHANGE ', 'CUDA_SPECTRAL '))):
            raise ValueError('unexpected FP64 metric, DF or orbital precision')
    if options.get('metric_inverse') == 'spectral':
        source = 'cpu' if options['reference_metric'] else 'cuda'
        moduli = options.get('ozaki2_metric_moduli', 18)
        if f'CUDA_METRIC source={source} method=spectral moduli={moduli} ' not in log:
            raise ValueError('unexpected spectral metric source or precision')
        checks = re.findall(r'CUDA_SPECTRAL correction_moduli=20 steps=\d+ initial=\S+ final=(\S+)', log)
        if len(checks) != 1 or not 0 <= float(checks[0]) <= 1.e-12:
            raise ValueError('missing or failed spectral whitening check')
    if options.get('resident_scf'):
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
        adaptive = options.get('adaptive_scf', options.get('adaptive_precision', False))
        if adaptive and 'CUDA_SCF_PRECISION ' not in log:
            raise ValueError('missing SCF precision record')
        evaluations = iterations + scf_retries(log)
        if uploaded != evaluations * spilled or not 0 < downloaded - writes <= 64 * evaluations:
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
    parser.add_argument('--compensated-cpu', action='store_true',
                        help='use the split-product CPU DF reference for the energy check')
    parser.add_argument('--cpu-repeat', type=int, help='number of CPU runs (defaults to --repeat)')
    parser.add_argument('--energy-rtol', type=float, choices=(1e-12, 1e-10),
                        help='also report the historical relative diagnostic, independent of acceptance')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--modes', nargs='+', default=['auto'],
                        choices=['auto','dense','packed','stream','direct','jk','fp64','ozaki2',*PIPELINE_MODES])
    parser.add_argument('--verify', action='store_true', help='check initial-density operators on fixed inputs')
    args = parser.parse_args()
    if args.verify and any(mode in PIPELINE_MODES for mode in args.modes):
        parser.error('pipeline supports final-energy comparisons only')
    if args.repeat < 1 or (args.cpu_repeat is not None and args.cpu_repeat < 1):
        parser.error('repeat counts must be positive')
    data = json.loads(args.input.read_text())
    mol, hf = data['bagel']
    gpu = mol.pop('gpu', {})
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
            mol['gpu'] = gpu_options(gpu, mode, args.verify)
        path = args.output / f'{mode}.json'
        path.write_text(json.dumps(data, indent=2)+'\n')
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
    summary = dict(cpu_reference=cpu_reference,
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
