"""Repeat the post-CASSCF stage in one process, rebuilding transformed integrals each time."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
from statistics import median
import sys

from experiment import (CASES, ROOT, build_info, check_spectrum, energies, execute,
                        parse_reference, reference, require, save, smith, version)


def worker(bridge, method, count):
    import in_memory as im
    im.method = method
    reports = []

    @im.Consumer
    def collect(*args):
        status = im.consume(*args)
        reports.append(dict(im.report))
        return status

    library = ct.CDLL(bridge, mode=ct.RTLD_GLOBAL)
    library.run_sa2_replay.argtypes = [ct.c_char_p, im.Consumer, ct.c_int, ct.c_int]
    library.run_sa2_replay.restype = ct.c_int
    callback = im.Consumer() if method == 'xms' else collect
    code = library.run_sa2_replay(b'input.json', callback, int(method == 'df'), int(count))
    require(not code, 'replay failed')
    print('PY_RECORDS', json.dumps(reports, allow_nan=False), flush=True)


def read_samples(log, case, method, count):
    parse_reference(log.split('=== SMITH program')[0], case)
    records = json.loads(next(s[11:] for s in log.splitlines() if s.startswith('PY_RECORDS ')))
    require(len(records) == (0 if method == 'xms' else count), 'incomplete replay')
    pieces = re.split(r'^BRIDGE_TIMES (.+)$', log, flags=re.M)
    require(len(pieces) == 2*count+1, 'missing stage timer')
    samples = []
    for i in range(count):
        segment, summary = pieces[2*i:2*i+2]
        post, _, transform, ci, e0, e1 = map(float, summary.split()[4:])
        if method == 'xms':
            profile = re.findall(r'^CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=(\d+) gpu_steps=(\d+)', segment, re.M)
            require([v[0] for v in profile] == ['0', '1'] and 'XMS-CASPT2 rotation matrix' in segment
                    and 'SS-SR internal contraction' in segment and 'AUTO_CODEGEN_V2 active: CASPT2_sourceq' in log
                    and all(steps == '0' and ok == '1' and int(it) <= 200 and 0 <= float(r) < 1.e-10
                            for _, it, r, ok, steps in profile), 'unverified CPU XMS replay')
            row = dict(energies_Eh=energies(segment).tolist(), xms_residuals=[float(v[2]) for v in profile],
                       xms_iterations=[int(v[1]) for v in profile])
        else:
            row = records[i]
            require(0 < row['solve_s'] <= post-transform, 'missing or nested stage timer')
        row.update(reference_Eh=[e0, e1], gap_Eh=row['energies_Eh'][1]-row['energies_Eh'][0],
                   post_s=post, transform_s=transform, ci_access_s=ci)
        samples.append(row)
    return samples


def trial(folder, case, args):
    folder.mkdir()
    job = json.loads((args.cases/case/'integrated.json').read_text())
    require(job['bagel'] == reference(case)['bagel'][:3]+[smith()['smith']], 'unexpected input')
    save(folder/'input.json', job)
    samples, times = {}, {}
    count = args.repeat+1
    for method in ('xms', 'dyall', 'raw', 'df'):
        log, _ = execute(folder, method, sys.executable, '-B', Path(__file__).resolve(),
                         'child', args.bridge, method, str(count))
        rows = read_samples(log, case, method, count)
        samples[method] = rows
        times[method] = {k: median(r[k] for r in rows[1:]) for k in rows[0] if k.endswith('_s')}
        print(case, method, times[method]['post_s'], rows[0]['gap_Eh'], flush=True)
    spread = dict(cas=check_spectrum([r['reference_Eh'] for rows in samples.values() for r in rows]),
                  xms=check_spectrum([r['energies_Eh'] for r in samples['xms']]),
                  dyall=check_spectrum([r['energies_Eh'] for m in ('dyall','raw','df') for r in samples[m]]))
    return dict(case=case, warm_median_s=times, max_energy_or_gap_spread_Eh=spread, samples=samples)


if __name__ == '__main__':
    if sys.argv[1:2] == ['child']:
        worker(*sys.argv[2:])
        raise SystemExit
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'bridge', 'cases', 'out'):
        parser.add_argument('--'+key, type=lambda v: Path(v).resolve(), required=True)
    parser.add_argument('--repeat', type=int, default=5, help='samples after one initial post-CASSCF call')
    args = parser.parse_args()
    require(1 <= args.repeat < 100 and len(os.sched_getaffinity(0)) == 1, 'pin one core')
    os.environ['BAGEL_SHARE'] = str(ROOT/'src/basis')
    info = build_info(args.build)
    dynamic = version('ldd', '-r', str(args.bridge))
    require(str(args.build/'libbagel.so') in dynamic and
            not re.search('not found|undefined symbol', dynamic), 'wrong BAGEL library')
    args.out.mkdir()
    records = [trial(args.out/case, case, args) for case in CASES]
    save(args.out/'steady.json', dict(build=info, warmup=1, repeat=args.repeat, order='balanced',
                                      eta=1.e-6, max_dim=5000, results=records))
