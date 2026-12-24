"""Exercise the seven standard GPU jobs at each existing precision."""
from contextlib import redirect_stdout
from copy import copy
import json
import sys

from .accuracy import compare
from .cases import SUITE, TASKS, select
from .prepare import PRECISIONS, PRECISION_SCHEMA, prepare
from .report import _usable, audit, read, sample, summarize
from .run import run
from .timings import require


def plans():
    task_sets = [TASKS[:n] for n in range(1, len(TASKS) + 1)]
    for precision in PRECISIONS:
        for method in ('rhf', 'casscf', 'xms-caspt2'):
            for tasks in (task_sets[:1] if method == 'rhf' else task_sets):
                tag = ''.join(task[0] for task in tasks)
                yield f'{precision}-{method}-{tag}', precision, method, tasks


def check_exports(folder, row):
    """Check the public ten-decimal exports against the parsed full precision log."""
    vectors = row['vectors']
    expected = {}
    if vectors:
        energies = row['energies']
        expected['ENERGY.out'] = [[f'{value:.10f}'] for value in energies.get('xms', energies['casscf'])]
        for name, values in vectors.items():
            job = SUITE['derivatives'][name]
            suffix = str(job['target'])
            if name == 'nac':
                suffix += '_' + str(job['target2'])
            file = f"{job['title'].upper()}_{suffix}.out"
            rows = [['0', '1', '2']]
            for index in range(0, len(values), 3):
                rows.append([str(index // 3), *(f'{x:.10f}' for x in values[index:index+3])])
            expected[file] = rows
    files = {p.name for pattern in ('ENERGY.out', 'FORCE*.out', 'NACME*.out') for p in folder.glob(pattern)}
    require(files == expected.keys(), f'Missing or unexpected exports: {sorted(files ^ expected.keys())}')
    for file, rows in expected.items():
        actual = [line.split() for line in (folder/file).read_text().splitlines() if line.strip()]
        require(actual == rows, f'{file} differs from logged state or Cartesian data')


def differences(left, right):
    """Compare shared observables only. Never use rounded export files for accuracy."""
    shared = {key: left[key].keys() & right[key].keys() for key in ('energies', 'vectors')}

    def subset(row):
        return {key: {k: row[key][k] for k in sorted(names)} for key, names in shared.items()}

    result = {}
    for delta in compare(subset(left), subset(right)):
        stage = delta['stage']
        if stage not in result or delta['ratio'] > result[stage]['ratio']:
            result[stage] = delta
    return result


def inspect(root, cases, *, measured=None):
    """Re-read raw samples. The caller may select a subset of the recorded cases."""
    rows, good, errors = [], {}, []
    for tag, precision, method, tasks in plans():
        path = root/tag
        try:
            summary = measured.get(tag) if measured is not None else None
            plan = summary['plan'] if summary else read(path/'plan.json')
            require((plan['precision_schema'], plan['precision'], plan['method'], tuple(plan['tasks'])) ==
                    (PRECISION_SCHEMA, precision, method, tasks), 'Unexpected run plan')
            jobs = summary['samples'] if summary else plan['jobs']
            by_case = {name: [] for name in cases}
            for job in jobs:
                if job['case'] in by_case and job['backend'] == 'gpu':
                    by_case[job['case']].append(job)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f'{tag}: {exc}')
            continue
        for name, matches in by_case.items():
            if (len(matches) != 1 or matches[0].get('sample') != 1 or matches[0].get('driver') != 'bagel'):
                errors.append(f'{tag}/{name}: expected one standard GPU sample')
                continue
            row = matches[0]
            if not summary:
                row = sample(path, plan, row)
                summarize([row])
            record = dict(case=name, job=tag, stages=row['coverage'].get('stages', {}),
                          exports='unchecked', accepted=False)
            rows.append(record)
            for field in ('execution', 'convergence', 'timing', 'wall_s', 'operator_accuracy',
                          'execution_error', 'solver_errors'):
                if field in row:
                    record[field] = row[field]
            if not _usable(row):
                errors.append(f'{tag}/{name}: incomplete calculation or backend audit')
                continue
            try:
                check_exports(path/row['path'], row)
                record['exports'] = 'complete' if row['vectors'] else 'log_only'
            except (OSError, ValueError) as exc:
                record['exports'] = 'failed'
                errors.append(f'{tag}/{name}: {exc}')
                continue
            good[name, precision, method, len(tasks)] = record, row
    for (name, precision, method, n), (record, row) in good.items():
        if n > 1 and (name, precision, method, n-1) in good:
            record['vs_previous_task'] = differences(good[name, precision, method, n-1][1], row)
        if precision != 'accurate' and (name, 'accurate', method, n) in good:
            record['vs_accurate'] = differences(good[name, 'accurate', method, n][1], row)
    investigate = any(row.get('operator_accuracy') == 'investigate' or
                      any(item['accuracy'] == 'investigate' for field in ('vs_previous_task', 'vs_accurate')
                          for item in row.get(field, {}).values()) for row in rows)
    return dict(samples=rows, errors=errors, investigate=investigate, accepted=False)


def workflows(args):
    select(args.cases, 'rhf', ['energy'], 'gpu')
    root = args.root.resolve()
    measured = {}
    if args.action != 'audit':
        root.mkdir(parents=True, exist_ok=False)
        for tag, precision, method, tasks in plans():
            job = copy(args)
            job.method, job.tasks, job.precision = method, list(tasks), precision
            if args.action == 'prepare':
                prepare(job, root/tag)
            else:
                with redirect_stdout(sys.stderr):
                    run(job, root/tag)
                measured[tag] = audit(root/tag)
        if args.action == 'prepare':
            return 0
    summary = inspect(root, args.cases, measured=measured)
    print(json.dumps(summary, allow_nan=False, ensure_ascii=False, indent=2))
    return int(bool(summary['errors']) or summary['investigate'])
