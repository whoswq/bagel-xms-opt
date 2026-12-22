"""Recompute paired errors from the saved spectra. Requires only Python 3.9+."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

METHODS = ('cas', 'balanced', 'full', 'xms', 'extended', 's25', 's400', 'xms01', 'xms03')
TARGETS = ('S0', 'S1', 'gap')
TIE = 1.0e-6  # mEh, equivalent to 1e-9 Eh


def require(x, label):
    if not x:
        raise ValueError(label)


def spectrum(row, method):
    e = row['reference']['cas_Eh'] if method == 'cas' else row[method]['energies_Eh']
    require(len(e) == 2 and all(map(math.isfinite, e)) and e[1] >= e[0], row['key'] + ' ' + method)
    return dict(S0=e[0], S1=e[1], gap=e[1] - e[0])


def validate(record):
    species = list(dict.fromkeys(x['species'] for x in record['points']))
    points = record['points']
    require(len(set(x['key'] for x in points)) == len(points), 'duplicate geometry')
    require(not any(x['failures'] for x in points), 'incomplete calculations')
    for x in points:
        key = x['key']
        ref = x['reference']
        require(
            ref['rhf_residual'] < 1.0e-11
            and ref['orbital_residual'] <= 1.0e-10
            and max(ref['ci_residuals']) <= 1.0e-11,
            key + ' reference',
        )
        errs = ref['cas_reconstruction_errors_Eh']
        require(max(abs(errs[0]), abs(errs[1]), abs(errs[0] - errs[1])) <= 1.0e-9, key + ' CAS errors')
        for m in record['smith_inputs']:
            require(max(x[m]['residuals']) < 1.0e-10 and max(x[m]['iterations']) <= 200, key + ' ' + m)
        for trial in ('diagonal', 'filtered' if 'filtered' in x['fci_runs'] else 'random'):
            t = x['fci_runs'][trial]
            require(
                all(t['converged'])
                and max(t['residual_norms_Eh']) < 1.0e-9
                and max(map(abs, t['spin_squared'])) < 1.0e-9
                and t['orthogonality_norm'] < 1.0e-9,
                key + ' ' + trial,
            )
            require(
                max(abs(i - j) for i, j in zip(x['fci']['energies_Eh'], t['energies_Eh'])) <= 1.0e-9,
                key + ' FCI',
            )
        require(x['fci_spectrum_check_Eh'] <= 1.0e-9, key + ' FCI cross-check')
        sub = x['model_check']
        require(
            (sub['status'] == 'matched')
            == (
                min(sub['principal_weights']) >= record['projector_cutoff']
                and sub['third_gap_Eh'] >= record['third_gap_Eh']
            ),
            key + ' model',
        )
        require(
            x['balanced']['qr_max_spectrum_error_Eh'] <= 1.0e-9
            and x['balanced']['qr_matrix_error_Eh'] <= x['balanced']['qr_matrix_limit_Eh'],
            key + ' QR',
        )
        for name in METHODS + ('fci',):
            spectrum(x, name)
    return species


def error(x, method, target):
    return 1000.0 * (spectrum(x, method)[target] - spectrum(x, 'fci')[target])


def paired(rows, method, target):
    vals = [error(x, method, target) for x in rows]
    delta = [abs(v) - abs(error(x, 'xms', target)) for x, v in zip(rows, vals)]
    i = max(range(len(vals)), key=lambda j: abs(vals[j]))
    return dict(
        n=len(vals),
        mean_signed_mEh=mean(vals),
        mae_mEh=mean(map(abs, vals)),
        rmse_mEh=math.sqrt(mean(v * v for v in vals)),
        median_abs_mEh=median(map(abs, vals)),
        max_abs_mEh=abs(vals[i]),
        worst=rows[i]['key'],
        mae_minus_xms_mEh=mean(delta),
        wins=sum(d < -TIE for d in delta),
        ties=sum(abs(d) <= TIE for d in delta),
        losses=sum(d > TIE for d in delta),
    )


def write_table(out, name, rows):
    with (out / name).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report(record, out):
    names = validate(record)
    rows = record['points']
    require(
        len(names) == 7
        and len(rows) == 35
        and all(sum(t['species'] == name for t in rows) == 5 for name in names),
        'incomplete panel',
    )
    main = [x for x in rows if x['species'] in record['main_species']]
    extra = [x for x in rows if x['species'] not in record['main_species']]
    eligible = lambda x: x['model_check']['status'] == 'matched'
    groups = dict(
        main=main,
        main_matched=list(filter(eligible, main)),
        minimal=extra,
        minimal_matched=list(filter(eligible, extra)),
        all=rows,
        matched=list(filter(eligible, rows)),
    )
    for name in names:
        chosen = [x for x in rows if x['species'] == name]
        groups[name] = chosen
        groups[name + '_matched'] = list(filter(eligible, chosen))
        if name in record['main_species']:
            groups['omit_' + name] = [x for x in main if x['species'] != name]
    stat = []
    for label, group in groups.items():
        if not group:
            continue
        for m in METHODS:
            for t in TARGETS:
                metrics = paired(group, m, t)
                stat.append(dict(group=label, method=m, target=t, **metrics))
                if (
                    t == 'gap'
                    and m in ('balanced', 'full', 'xms')
                    and (
                        label in names
                        or label in ['main', 'minimal_matched', 'all', 'matched']
                        or label.startswith('omit_')
                    )
                ):
                    print(
                        f"{label:18s} {m:9s} {len(group):2d} {metrics['mean_signed_mEh']:8.4f} "
                        f"{metrics['mae_mEh']:8.4f} {metrics['rmse_mEh']:8.4f} "
                        f"{metrics['max_abs_mEh']:8.4f} {metrics['wins']:2d} {metrics['losses']:2d}"
                    )
    energies = []
    for x in rows:
        ref = x['reference']
        model = x['model_check']
        trial = x['fci_runs']['diagonal']
        entry = dict(
            key=x['key'],
            species=x['species'],
            panel='main' if x in main else 'minimal',
            length_A=x['length_A'],
            status=model['status'],
            basis=x['job']['bagel'][0]['basis'],
            determinants=trial['determinants'],
            nact=ref['nact'],
            nclosed=ref['nclosed'],
            min_projection=min(model['principal_weights']),
            third_gap_Eh=model['third_gap_Eh'],
        )
        for m in ('fci',) + METHODS:
            for t, v in spectrum(x, m).items():
                entry[f'{m}_{t}_Eh'] = v
                if m != 'fci':
                    entry[f'{m}_{t}_error_mEh'] = error(x, m, t)
        entry['balanced_minus_full_gap_uEh'] = 1.0e6 * (
            spectrum(x, 'balanced')['gap'] - spectrum(x, 'full')['gap']
        )
        energies.append(entry)
    out.mkdir()
    write_table(out, 'errors.csv', energies)
    write_table(out, 'metrics.csv', stat)


def supplemental(record, folder, out):
    """Check matched geometries, unchanged DF Hamiltonians in water and declared failures."""
    lookup = {x['key']: x for x in record['points']}
    stats = []
    for name in ('control', 'water43', 'water44', 'tracked'):
        trial = json.loads((folder / (name + '.json')).read_text())
        ref = [
            x
            for x in lookup.values()
            if (x['species'] in record['main_species'] if name == 'control' else x['species'] == 'H2O')
        ]
        require(
            trial['panel'] == name and [x['key'] for x in trial['points']] == [x['key'] for x in ref],
            name + ' cases',
        )
        for x, y in zip(trial['points'], ref):
            molecule = dict(x['job']['bagel'][0])
            if name == 'control':
                require(
                    molecule['basis'] == 'sto-3g' and x['job']['bagel'][1:] == y['job']['bagel'][1:],
                    name + ' method',
                )
                molecule['basis'] = y['job']['bagel'][0]['basis']
            require(molecule == y['job']['bagel'][0], name + ' physical inputs')
            if name == 'water44' and x['failures']:
                require(
                    'reference' in x['failures']
                    and any('dsyev/pdsyevd' in d for d in x['failure_diagnostics']),
                    'unexpected failure',
                )
                continue
            if name != 'control':
                require(
                    all(abs(spectrum(x, 'fci')[t] - spectrum(y, 'fci')[t]) <= 1.0e-9 for t in TARGETS),
                    'water FCI change',
                )
            if name == 'tracked':
                require(
                    x['job']['bagel'][2]['active'] == [x['odd_orbital']['index'], 6]
                    and abs(x['odd_orbital']['rhf_Eh'] - x['reference']['rhf_Eh']) < 1.0e-9,
                    'px',
                )
        good = [x for x in trial['points'] if not x['failures']]
        print(name, 'failed', len(ref) - len(good), 'of', len(ref))
        if not good:
            require(name == 'water44', 'missing panel')
            continue
        require(len(good) == len(ref) or name == 'water44', 'missing points')
        species = validate(dict(record, points=good))
        groups = {'all': good}
        if len(species) > 1:
            groups.update({label: [x for x in good if x['species'] == label] for label in species})
        if name == 'tracked':
            groups['all35_with_px'] = [x for x in lookup.values() if x['species'] != 'H2O'] + good
            groups['matched_except_LiH_1.6'] = [
                x
                for x in lookup.values()
                if x['model_check']['status'] == 'matched' and x['key'] != 'LiH-2'
            ]
        for label, group in groups.items():
            for m in METHODS:
                for target in TARGETS:
                    stats.append(
                        dict(
                            panel=name, group=label, method=m, target=target, **paired(group, m, target)
                        )
                    )
    write_table(out, 'supplemental.csv', stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path(__file__).with_name('raw.json'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--supplemental', type=Path)
    a = p.parse_args()
    data = json.loads(a.input.read_text())
    report(data, a.out)
    if a.supplemental:
        supplemental(data, a.supplemental, a.out)
