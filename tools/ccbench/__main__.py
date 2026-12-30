"""Run and check closed-shell BAGEL DF-CCSD, DF-CCSD(T) and DF-CC3 single points."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median

from tools.gpu.bench import accuracy
from tools.gpu.bench.cases import INPUTS, LOCAL
from tools.gpu.bench.environment import describe, settings
from tools.gpu.bench.prepare import write
from tools.gpu.bench.run import launch

SUITE = json.loads((INPUTS/'ccsdt/suite.json').read_text())
ENERGIES = ('hf', 'corr', 'et', 'total')
TIMES = ('transform_s', 'ccsd_s', 'triples_s')
CC3_TIMES = ('transform_s', 'cc3_s', 'feedback_s')
GPU_MODES = ('fp64', 'accurate', 'fast')


def physical_cores():
    """Use one logical CPU per available physical core within the caller's affinity."""
    selected = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        info = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        selected.setdefault(info.read_text().strip(), cpu)
    return list(selected.values())


def deck(name, mode, args):
    case = SUITE['cases'][name]
    if 'reference' in case:
        mol, hf = json.loads((INPUTS/case['reference']).read_text())['bagel'][:2]
        mol.pop('gpu', None)  # The reference is CPU RHF for both CC backends.
    else:
        mol, hf = dict(SUITE['molecule'], **case), SUITE['hf']
    cc = dict(SUITE['cc'], gpu=mode in GPU_MODES)
    if getattr(args, 'ccsd_only', False):
        cc['title'] = 'ccsd'
    if getattr(args, 'cc3', False):
        cc['title'] = 'cc3'
    if cc['gpu']:
        cc['precision'] = mode
    if getattr(args, 'tiled', False):
        cc.update(storage='tiled', scratch_dir='.')
    if args.host_mib:
        cc['host_mib'] = args.host_mib
    if args.device_mib and cc['gpu']:
        cc['device_mib'] = args.device_mib
    return dict(bagel=[mol, hf, cc])


def records(log, marker):
    return [dict(kv.split('=', 1) for kv in line.split()[1:] if '=' in kv)
            for line in log.splitlines() if line.strip().startswith(marker + ' ')]


def fields(log, marker):
    matches = records(log, marker)
    if len(matches) != 1:
        raise ValueError(f'Expected one {marker} record, got {len(matches)}')
    return matches[0]


def diagnostics(log):
    # Each precision stage may emit several records after precision refinement.
    # In particular, a requested mixed profile can execute only native FP64.
    def number(text):
        try:
            value = float(text)
            if isfinite(value):
                return int(text) if text.isdecimal() else value
        except ValueError:
            pass
        return text

    def events(marker):
        return [{k: number(v) for k, v in row.items()} for row in records(log, marker)]

    stages = events('CC_PRECISION')
    wide = events('CC_WIDE_PRECISION')
    products = stages or wide
    totals = {key: sum(stage[key] for stage in products) for key in
              ('probes', 'rejected', 'int8_calls', 'native_calls') if products and all(key in s for s in products)}
    return dict(precision_stages=stages, precision_counts=totals, cuda=events('CC_CUDA'),
                cc3_routes=events('CC3_ROUTE'), cc3_trials=events('CC3_TRIAL'),
                cc3_probes=events('CC3_PROBE'), cc3_search=events('CC3_SEARCH'),
                cc3_tensor=events('CC3_TENSOR'), cc3_tensor_retry=events('CC3_TENSOR_RETRY'),
                updates=events('CC_UPDATE'), promotions=events('CC_PROMOTE'), z_routes=events('CC_Z'),
                wide_plan=events('CC_WIDE_PLAN'), wide_routes=events('CC_WIDE_ROUTE'),
                wide_precision=wide, wide_ladder=events('CC_WIDE_LADDER'),
                wide_diis=events('CC_WIDE_DIIS'), wide_cuda=events('CC_WIDE_CUDA'),
                triples_routes=events('CCSD_T_ROUTE'), triples_trials=events('CCSD_T_TRIAL'),
                triples_probes=events('CCSD_T_PROBE'), triples_fallback=events('CCSD_T_FALLBACK'),
                plans=events('CC_PLAN'), rechecks=events('CC_RECHECK'), fallback=events('CC_FALLBACK'))


def cc3_ground_work(log, cc, triples):
    """Audit iterative triples identically for CC3 and the ground stage of EOM-CC3."""
    route = fields(log, 'CC3_ROUTE')
    if (cc['backend'] not in ('cpu', 'gpu') or cc['triples'] != cc['backend']
            or route['backend'] != cc['backend'] or int(route['triples']) != triples
            or int(route['workspace_bytes']) <= 0 or not 0 < float(cc['feedback_s']) <= float(cc['cc3_s'])):
        raise ValueError('Missing iterative CC3 triples work')
    ground = dict(triples=cc['triples'], ordered_triples=int(route['triples']),
                  workspace_bytes=int(route['workspace_bytes']), arithmetic=route['arithmetic'])
    if cc['backend'] == 'gpu':
        search = fields(log, 'CC3_SEARCH')
        steps = int(search['fp32_steps'])
        # Early ground-only logs predate explicit FP64 and reuse counters.
        iterations = int(cc['iterations'])
        legacy = cc['method'] == 'cc3' and 'tensor_steps' not in search and 'reused_steps' not in search
        native = int(search.get('fp64_steps', iterations - steps if legacy else -1))
        reused = int(search.get('reused_steps', 0 if legacy else -1))
        tensor = int(search.get('tensor_steps', 0))
        rechecks = int(search.get('rechecks', 0))
        # A rejected first tensor action is recomputed and counted as FP64.
        retry = records(log, 'CC3_TENSOR_RETRY')
        if (search.get('verification') != 'fp64' or steps < 0 or native < 1
                or steps + native + reused + tensor != iterations
                or not 0 <= tensor <= 1 or len(retry) + tensor > 1
                or route['arithmetic'] != ('int8_split' if tensor or retry else 'fp64')
                or ((steps or tensor or retry) and cc['precision'] != 'fast')
                or ((tensor or retry) and fields(log, 'CC3_TENSOR').get('selected') != '1')
                or not 0 <= rechecks <= min(steps, 1) or not 0 <= reused <= 2
                or (reused and steps < 2) or (steps and native + tensor < 2)):
            raise ValueError('Inconsistent CC3 search precision or step counts')
        ground.update(fp32_steps=steps, fp64_steps=native, reused_steps=reused,
                      tensor_steps=tensor, tensor_retries=len(retry), rechecks=rechecks,
                      verification=search['verification'])
    elif cc['precision'] != 'fp64' or route['arithmetic'] != 'fp64' or records(log, 'CC3_SEARCH'):
        raise ValueError('Unexpected CPU CC3 search precision')
    return ground


def parse(row, log, spec):
    mode = row['requested']
    # BAGEL may report a solver exception while returning shell status 0.
    if 'EXCEPTION RAISED:' in log:
        if 'did not converge' in log:
            row['convergence'] = False
        raise ValueError(log.split('EXCEPTION RAISED:', 1)[1].strip().splitlines()[0])
    hf = fields(log, 'RHF_RESULT')
    dim = fields(log, 'CC_DIM')
    residual = float(hf['residual'])
    threshold = float(fields(log, 'RHF_THRESH')['scf'])
    if not isfinite(residual) or not isfinite(threshold):
        raise ValueError('Nonfinite RHF residual or threshold')
    values = fields(log, 'CC_RESULT')
    if values['method'] != spec['bagel'][2]['title']:
        raise ValueError('Unexpected CC method')
    row['method'] = values['method']
    if (int(dim['frozen']) != spec['bagel'][2]['ncore'] or
            any(dim[k] != values[k] for k in ('o', 'v'))):
        raise ValueError('Inconsistent CC orbital space')
    row['naux'] = int(dim['q'])
    actual, triples = values['backend'], values['triples']
    ccsd_only = values['method'] == 'ccsd'
    cc3 = values['method'] == 'cc3'
    no_triples = ccsd_only or min(int(dim['o']), int(dim['v'])) == 1
    skipped = triples == 'skipped' and no_triples and float(values['et']) == 0.
    tiled = spec['bagel'][2].get('storage') == 'tiled'
    expected = ('hybrid' if tiled else 'gpu') if mode in GPU_MODES else 'cpu'
    if tiled and values.get('storage') != 'tiled':
        raise ValueError('Expected tiled CCSD')
    if expected == 'hybrid':
        used = {r['stage'] for r in diagnostics(log)['wide_routes'] if r['gpu_tiles'] > 0}
        if 'ccsd' not in used or (not skipped and 'triples' not in used):
            row['offload_incomplete'] = True
    if cc3:
        if float(values['et']) != 0. or tiled:
            raise ValueError('Unexpected perturbative correction or tiled CC3')
        if not no_triples:
            o = int(dim['o'])
            cc3_ground_work(log, values, o**3-o)
        elif not skipped or float(values['feedback_s']) != 0.:
            raise ValueError('Expected empty CC3 triples space')
    precision = values.get('precision', 'fp64' if expected == 'cpu' else None)
    matched = (not row.get('offload_incomplete') and actual == expected
               and (skipped or (not ccsd_only and triples == expected))
               and precision == spec['bagel'][2].get('precision', 'fp64'))
    row.update(actual=actual, triples=triples, precision=precision, hf_residual=residual, hf_threshold=threshold,
               hf_iterations=int(hf['iterations']), coverage='matched' if matched else 'mismatch',
               convergence=values['converged'] == '1' and 0 <= residual <= threshold)
    if not isfinite(float(hf['energy'])) or abs(float(hf['energy'])-float(values['hf'])) > 1e-9:
        raise ValueError('Inconsistent RHF and CC input energy')
    row['iterations'] = int(values['iterations'])
    if row['iterations'] < 1 or not row['convergence']:
        raise ValueError('Missing convergence')
    times = CC3_TIMES if cc3 else TIMES
    numbers = {k: float(values[k]) for k in ENERGIES + times}
    if not all(map(isfinite, numbers.values())) or any(numbers[k] < 0. for k in times):
        raise ValueError('Nonfinite energy or invalid time')
    if abs(sum(numbers[k] for k in ('hf', 'corr', 'et')) - numbers['total']) > 1e-10:
        raise ValueError(f"Inconsistent {row.get('method', 'ccsd(t)').upper()} total")
    row.update(o=int(values['o']), v=int(values['v']))
    row['timing'].update({k: numbers[k] for k in times})
    row['energies'] = {k: numbers[k] for k in ENERGIES}


def execute(folder, case, sample, mode, args, spec):
    folder.mkdir(parents=True)
    write(folder/'input.json', spec)
    row = dict(case=case, sample=sample, requested=mode, execution='failed',
               convergence=None, coverage='unknown', timing={}, accuracy={}, accepted=False)
    gpu = mode in GPU_MODES
    env = settings(args.threads, args.device if gpu else '')
    env['KMP_BLOCKTIME'] = '1'
    cmd = [str(args.binaries['gpu' if gpu else mode]), 'input.json']
    if not gpu:
        cmd = ['timeout', '--kill-after=1s', '120s', *cmd]
    row['thread_settings'] = {k: env[k] for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                   'OMP_PROC_BIND', 'OMP_PLACES', 'OMP_MAX_ACTIVE_LEVELS',
                                                   'OPENBLAS_CORETYPE', 'MKL_THREADING_LAYER', 'KMP_BLOCKTIME') if k in env}
    print(folder, flush=True)
    try:
        with (args.lock.open('a') if gpu else nullcontext()) as lock:
            if lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
            result = launch(cmd, folder, env)
        row['timing'].update(result)
        log = (folder/'run.log').read_text(errors='replace')
        row.update(diagnostics(log))
        if result['code'] != 0:
            if result['code'] == 124:
                row['execution'] = 'timeout'
            raise ValueError(f"Process exit {result['code']}")
        parse(row, log, spec)
        row['execution'] = 'completed'
        if row['coverage'] != 'matched':
            print(f"  Requested {mode}, got {row['method']}={row['actual']} triples={row['triples']} "
                  f"precision={row['precision']}", flush=True)
    except (OSError, ValueError, KeyError) as exc:
        row['error'] = str(exc)
        print(f"  {row['error']}", flush=True)
    write(folder/'exit.json', row)
    return row


def compare(row, other, key):
    if 'energies' in row and 'energies' in other:
        if any(row[k] != other[k] for k in ('o', 'v', 'naux')):
            row.update(error=f'Different orbital or DF dimensions from {key}', coverage='mismatch')
            return
        row['accuracy'][key] = {k: accuracy.energy(row['energies'][k], other['energies'][k])
                                for k in ENERGIES}


def valid(row):
    return ('energies' in row and 'error' not in row and row['coverage'] == 'matched' and
            not any(item['accuracy'] == 'investigate'
                    for group in row['accuracy'].values() for item in group.values()))


def summary(rows, args):
    out = {}
    for case in args.cases:
        stats = out[case] = {}
        for mode in args.backend:
            batch = [r for r in rows if r['case'] == case and r['requested'] == mode]
            good = [r for r in batch if valid(r)]
            info = stats[mode] = dict(samples=len(batch), usable=len(good),
                                      iterations=[r['iterations'] for r in good])
            if good:
                method = good[0]['method']
                times = CC3_TIMES if method == 'cc3' else TIMES
                info.update({k: median(r['timing'][k] for r in good) for k in ('wall_s',) + times})
                if method == 'cc3':
                    detail = f"CC3={info['cc3_s']:.4f}s  feedback={info['feedback_s']:.4f}s"
                else:
                    detail = f"CCSD={info['ccsd_s']:.4f}s"
                    if method != 'ccsd':
                        detail += f"  (T)={info['triples_s']:.4f}s"
                print(f"{case:10} {mode:6} {len(good)}/{len(batch)}  wall={info['wall_s']:.4f}s  {detail}")
            for key in ('cpu', 'fp64'):
                comparisons = [r['accuracy'][key] for r in batch if key in r['accuracy']]
                if comparisons:
                    info['max_abs_vs_'+key] = {k: max(d[k]['error'] for d in comparisons) for k in ENERGIES}
        for mode in GPU_MODES:
            if (all(stats.get(m, {}).get('usable') == args.repeat for m in ('cpu', mode))
                    and stats[mode]['wall_s'] > 0):
                stats[mode]['cpu_over_gpu_wall'] = stats['cpu']['wall_s']/stats[mode]['wall_s']
    return out


def batch_deck(args, mode):
    return dict(cc_batch=True, bagel=[block for case in args.cases
                                     for block in deck(case, mode, args)['bagel']])


def batch_run(root, args):
    # Independent HF solutions. Charge startup once, never invent a
    # per-point process wall time by splitting a batch evenly.
    rows, timings = [], []
    for sample in range(1, args.repeat+1):
        for mode in args.backend:
            folder = root/mode/f'batch-{sample}'
            folder.mkdir(parents=True)
            write(folder/'input.json', batch_deck(args, mode))
            gpu = mode in GPU_MODES
            env = settings(args.threads, args.device if gpu else '')
            env['KMP_BLOCKTIME'] = '1'
            cmd = [str(args.binaries['gpu' if gpu else 'cpu']), 'input.json']
            if not gpu:
                cmd = ['timeout', '--kill-after=1s', '120s', *cmd]
            with (args.lock.open('a') if gpu else nullcontext()) as lock:
                if lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                status = launch(cmd, folder, env)
            text = (folder/'run.log').read_text(errors='replace')
            blocks = text.split('CC_POINT index=')[1:]
            timings.append(dict(requested=mode, sample=sample, **status))
            for index, case in enumerate(args.cases):
                row = dict(case=case, sample=sample, requested=mode, execution='failed',
                           convergence=None, coverage='unknown', timing={}, accuracy={}, accepted=False)
                try:
                    if status['code'] or len(blocks) != len(args.cases) or 'EXCEPTION RAISED:' in text:
                        raise ValueError('Incomplete batch')
                    num, log = blocks[index].split('\n', 1)
                    if int(num) != index+1:
                        raise ValueError('Unexpected point number')
                    parse(row, log, deck(case, mode, args))
                    row.update(diagnostics(log), execution='completed')
                except (KeyError, ValueError) as ex:
                    row['error'] = str(ex)
                rows.append(row)
            print(f"{mode} batch {sample} wall={status['wall_s']:.4f}s", flush=True)
    cpu = {(r['sample'], r['case']): r for r in rows if r['requested'] == 'cpu'}
    for r in rows:
        reference = cpu.get((r['sample'], r['case']))
        if r['requested'] != 'cpu' and reference:
            compare(r, reference, 'cpu')
    write(root/'report.json', dict(accepted=False, batches=timings, runs=rows))
    return all(valid(r) for r in rows)


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True)
    if args.prepare:
        for mode in args.backend:
            (root/mode).mkdir()
            if args.batch:
                write(root/mode/'batch.json', batch_deck(args, mode))
                continue
            for case in args.cases:
                write(root/mode/(case+'.json'), deck(case, mode, args))
        print(root)
        return True
    system = describe(args.device if 'gpu' in args.binaries else '', args.binaries.values())
    write(root/'environment.json', system)
    write(root/'plan.json', dict(cases=args.cases, backend=args.backend, threads=args.threads,
                                 ccsd_only=args.ccsd_only, cc3=args.cc3,
                                 repeat=args.repeat,
                                 tiled=args.tiled, batch=args.batch, blocktime_ms=1,
                                 host_mib=args.host_mib,
                                 device_mib=args.device_mib, device=args.device))
    if args.batch:
        return batch_run(root, args)
    rows = []
    for sample in range(1, args.repeat+1):
        for case in args.cases:
            group = {}
            for mode in args.backend:
                folder = root/mode/f'{case}-{sample}'
                spec = deck(case, mode, args)
                row = execute(folder, case, sample, mode, args, spec)
                group[mode] = row
                rows.append(row)
            for mode, row in group.items():
                for key in ('cpu', 'fp64'):
                    if mode != key and key in group:
                        compare(row, group[key], key)
    write(root/'report.json', dict(accepted=False, runs=rows,
                                   medians=summary(rows, args)))
    return all(valid(r) for r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', nargs='+', choices=['cpu', *GPU_MODES], default=['cpu', *GPU_MODES])
    method = p.add_mutually_exclusive_group()
    method.add_argument('--ccsd-only', action='store_true', help='Run native BAGEL CCSD without perturbative triples')
    method.add_argument('--cc3', action='store_true', help='Run ground-state CC3 with iterative triples')
    p.add_argument('--prepare', action='store_true', help='Write BAGEL JSON inputs without execution')
    p.add_argument('--cases', nargs='+', choices=SUITE['cases'], default=SUITE['default'])
    for mode in ('cpu', 'gpu'):
        p.add_argument(f'--{mode}-binary', type=Path, default=os.getenv(f'BAGEL_{mode.upper()}_BINARY'))
    p.add_argument('--threads', type=int, default=8, help='Number of physical CPU cores')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--device', default='0')
    p.add_argument('--lock', type=Path)
    p.add_argument('--host-mib', type=int)
    p.add_argument('--device-mib', type=int)
    p.add_argument('--tiled', action='store_true', help='Force the large-system storage path and use run-local scratch')
    p.add_argument('--batch', action='store_true', help='One process per BAGEL mode for independent points')
    tag = datetime.now(timezone.utc).strftime('cc-%Y%m%dT%H%M%S.%fZ')
    p.add_argument('--output', type=Path, default=LOCAL/'runs'/tag)
    args = p.parse_args()
    if args.cc3 and args.tiled:
        p.error('CC3 requires dense storage')
    if args.threads < 1 or args.repeat < 1 or not args.device.isdecimal():
        p.error('Choose a positive thread count within affinity, a positive repeat count and one GPU index')
    if any(x is not None and x < 1 for x in (args.host_mib, args.device_mib)):
        p.error('Memory budgets must be positive')
    if any(len(x) != len(set(x)) for x in (args.backend, args.cases)):
        p.error('Duplicate cases or backends')
    args.lock = args.lock or Path(os.getenv('BAGEL_WORK', LOCAL))/f'.gpu{args.device}.lock'
    required = {'gpu' if b in GPU_MODES else b for b in args.backend}
    if not args.prepare and 'gpu' in required and args.lock.parent == LOCAL:
        LOCAL.mkdir(parents=True, exist_ok=True)
    args.binaries = {}
    for mode in () if args.prepare else required:
        binary = getattr(args, mode+'_binary')
        if not binary or not binary.is_file() or not os.access(binary, os.X_OK):
            p.error(f'Provide an executable --{mode}-binary or BAGEL_{mode.upper()}_BINARY')
        args.binaries[mode] = binary.resolve()
    if args.output.exists():
        p.error('Select a new output directory')
    if not args.prepare:
        cores = physical_cores()
        if len(cores) < args.threads:
            p.error(f'Only {len(cores)} physical cores available in the current affinity')
        os.sched_setaffinity(0, cores[:args.threads])
    if args.prepare:
        return 0 if run(args) else 1
    # All cases share one physical CPU allocation, including the host
    # portions of CUDA jobs. Serialize entire invocations before GPU locks.
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL/'.ccbench.lock').open('a') as queue:
        fcntl.flock(queue, fcntl.LOCK_EX)
        return 0 if run(args) else 1


if __name__ == '__main__':
    raise SystemExit(main())
