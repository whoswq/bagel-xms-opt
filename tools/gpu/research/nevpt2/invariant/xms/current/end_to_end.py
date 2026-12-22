"""Fresh-process wall times for BAGEL and an in-memory SA2/accelerated pipeline."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import sys

from experiment import (CASES, ROOT, build_info, check_spectrum, energies, execute, field,
                        parse_reference, reference, require, save, smith, version)

HERE = Path(__file__).resolve().parent
METHODS = ('native', 'xms', 'dyall', 'raw', 'df')


def read_run(log, method, case, wall):
    reference_log = log.split('=== SMITH program')[0]
    row = dict(process_s=wall, **parse_reference(reference_log, case))
    if method != 'native':
        values = list(map(float, field(log, 'BRIDGE_TIMES')))
        init, mol, hf, cas, post, body, transform, ci, a, b = values
        require(abs(body-mol-hf-cas-post) < 1.e-8 and 0. < body+init < wall, 'inconsistent timings')
        result = json.loads(next(line[10:] for line in log.splitlines() if line.startswith('PY_RESULT ')))
        row.update(**result, init_s=init, molecule_s=mol, rhf_s=hf, casscf_s=cas, post_s=post,
                   calculation_s=body, transform_s=transform, ci_access_s=ci, reference_Eh=[a, b])
        if method != 'xms':
            require(0 < result['solve_s'] <= post-transform, 'missing or nested stage timer')
    if method in ('native', 'xms'):
        profile = re.findall(r'^CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=(\d+) gpu_steps=(\d+)', log, re.M)
        require([r[0] for r in profile] == ['0', '1'] and 'XMS-CASPT2 rotation matrix' in log
                and 'SS-SR internal contraction' in log and 'AUTO_CODEGEN_V2 active: CASPT2_sourceq' in log
                and all(steps == '0' and ok == '1' and int(it) <= 200 and 0 <= float(r) < 1.e-10
                        for _, it, r, ok, steps in profile), 'unverified CPU XMS')
        row.update(energies_Eh=energies(log).tolist(), xms_residuals=[float(v[2]) for v in profile])
    row['gap_Eh'] = row['energies_Eh'][1]-row['energies_Eh'][0]
    return row


def trials(build, bridge, folder, cases, case, repeats):
    folder.mkdir()
    source = cases/case/'integrated.json'
    require(json.loads(source.read_text())['bagel'] == reference(case)['bagel'][:3]+[smith()['smith']],
            'unexpected job')
    shutil.copy2(source, folder/'input.json')
    samples = {name: [] for name in METHODS}
    for i in range(repeats):
        # Rotate the launch order. Every run recomputes HF and SA-CASSCF.
        k = i % len(METHODS)
        for method in METHODS[k:]+METHODS[:k]:
            cmd = [build/'BAGEL', 'input.json'] if method == 'native' else [
                sys.executable, '-B', HERE/'in_memory.py', bridge, 'input.json', method]
            log, elapsed = execute(folder, f'{method}.{i}', *cmd)
            row = read_run(log, method, case, elapsed)
            samples[method].append(row)
            print(case, i, method, elapsed, row.get('calculation_s'), row['gap_Eh'], flush=True)
    def rows(*names):
        return [s for m in names for s in samples[m]]
    spread = dict(cas=check_spectrum([r['reference_Eh'] for r in rows('xms','dyall','raw','df')]),
                  xms=check_spectrum([r['energies_Eh'] for r in rows('native','xms')]),
                  dyall=check_spectrum([r['energies_Eh'] for r in rows('dyall','raw','df')]))
    times = {m: {k: median(r[k] for r in group) for k in group[0] if k.endswith('_s')}
             for m, group in samples.items()}
    record = dict(case=case, median_s=times, max_energy_or_gap_spread_Eh=spread, samples=samples)
    save(folder/'summary.json', record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'bridge', 'cases', 'out'):
        parser.add_argument('--'+key, type=lambda v: Path(v).resolve(), required=True)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    require(args.repeat >= 1 and len(os.sched_getaffinity(0)) == 1, 'pin exactly one core')
    os.environ['BAGEL_SHARE'] = str(ROOT/'src/basis')
    info = build_info(args.build)
    dynamic = version('ldd', '-r', str(args.bridge))
    require(str(args.build/'libbagel.so') in dynamic and
            not re.search('not found|undefined symbol', dynamic), 'wrong BAGEL library')
    args.out.mkdir()
    records = [trials(args.build, args.bridge, args.out/case, args.cases, case, args.repeat)
               for case in CASES]
    save(args.out/'end_to_end.json', dict(build=info, repeat=args.repeat,
                                          order='balanced', eta=1.e-6, max_dim=5000, results=records))
