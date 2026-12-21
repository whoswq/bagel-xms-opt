"""Aggregate matched pipeline medians and compare each candidate to archived state zero."""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import HERE, TOL, compare, require, save
from pipeline import check_routes, compare_runs


def scf_checks(cases, errors):
    table = HERE.parent/'casscf/stable/profiling/orbital-20261221/acceptance/differences.csv'
    refs = {'acceptance': {}, 'diagnostic': {}}
    with table.open() as stream:
        for entry in csv.DictReader(stream):
            label = entry['reference']
            ref = refs[entry['role']].setdefault(label, {})
            key, energy = entry['quantity'], float(entry['cpu_Eh'])
            require(math.isfinite(energy) and ref.setdefault(key, energy) == energy,
                    'inconsistent CPU references')
    results = {}
    for role, by_label in refs.items():
        stats = results[role] = {}
        for label, ref in by_label.items():
            name = label.split('-cpu')[0]
            rows = cases[name]['runs']['test']
            n = len(rows[0]['roots'])
            def energies(roots, rhf):
                return dict(rhf=[rhf], states=roots, gaps=[b-a for a, b in combinations(roots, 2)])
            expected = energies([ref['E'+str(i)] for i in range(n)], ref['RHF'])
            require(len(ref) == sum(map(len, expected.values())), 'incomplete CPU states')
            actual = [energies(row['roots'], row['rhf']) for row in rows]
            summary = stats[label] = {}
            for group, values in expected.items():
                diffs = [abs(x-y) for test in actual for x, y in zip(test[group], values, strict=True)]
                failed = sum(not d <= TOL for d in diffs)
                summary[group] = dict(checked=len(diffs), failed=failed, abs_fallback=0,
                                      max_abs_Eh=max(diffs, default=0.))
                if failed and role == 'acceptance':
                    errors.append(label+' '+group)
    require({k.split('-cpu')[0] for k in refs['acceptance']} == cases.keys(),
            'missing CPU CASSCF comparison')
    return results


def summarize(paths):
    cases, sources = {}, {}
    for path in paths:
        report = json.loads(path.read_text())
        require(report['mode'] == 'auto' and not report['failed_cases'] and
                report['tolerance_Eh'] == TOL, 'expected passing auto audit')
        for name, case in report['cases'].items():
            require(name not in cases, 'overlapping case lists')
            for row in case['runs']['test']:
                check_routes(row, report['mode'])
            require(compare_runs(**case['runs']) == case and not case['errors'], 'invalid paired data')
            cases[name] = case
    for tag in ('small', 'medium', 'rpsb6', 'tpe'):
        source = json.loads((HERE/'results'/(tag+'.json')).read_text())
        for name, case in source['cases'].items():
            require(not case['errors'] and name not in sources, 'invalid archived reference')
            backend = 'projected' if tag == 'tpe' else 'reference'
            sources[name] = tag, backend, case['runs'][backend+'.0.0']
    require(cases.keys() == sources.keys(), 'expected all eight molecular cases')
    errors, archived = [], {}
    for name, case in cases.items():
        tag, backend, ref = sources[name]
        rows = {(backend, 0): {0: ref}}
        tests = case['runs']['test']
        rows.update({('auto', i): {0: row} for i, row in enumerate(tests)})
        failures = []
        stats = compare(rows, ['auto'], [0], len(tests), failures, backend)
        archived[name] = dict(report=tag+'.json', baseline=backend, accuracy=stats)
        errors.extend(name+' '+err for err in failures)
    sums = {k: {side: sum(case['median_s'][side][k] for case in cases.values())
                for side in ('base', 'test')} for k in ('seconds', 'wall')}
    return dict(tolerance_Eh=TOL, sum_of_medians_s=sums, vs_archive=archived,
                vs_scf_cpu=scf_checks(cases, errors), errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.reports)
    save(args.output, result)
    print(result['sum_of_medians_s'], result['errors'])
    raise SystemExit(int(bool(result['errors'])))
