"""Check the same-reference Oxazole CASSCF runs produced by oxazole.sh --energy."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

if __package__:
    from .full_summary import checks, orbital_bytes, parse_run, profile_fields, verify_input
    from .oxazole import cases, coverage, inputs, samples
else:
    from full_summary import checks, orbital_bytes, parse_run, profile_fields, verify_input
    from oxazole import cases, coverage, inputs, samples


def fixture(kind):
    _, mol, job, _ = next(case for case in cases() if case[0] == 'oxazole')
    blocks = inputs(mol, job)['cpu' if kind == 'cpu' else 'gpu']
    cas = blocks[-1]
    if kind.startswith('prod'):
        del cas['probe_initial']
        cas['casscf_opt']['gpu'] = dict(cas.pop('probe_replay_gpu'), enabled=True)
    if kind.endswith('adaptive'):
        cas['casscf_opt']['adaptive_fci_thresh'] = True
    if kind == 'prod_small':
        cas['casscf_opt']['gpu']['memory_fraction'] = .08
    return blocks


def production(folder, log, blocks):
    verify_input(folder, blocks)
    timing = (folder/'time.txt').read_text().split()
    if (len(timing) != 5 or timing[-1] != '0' or 'Second-order optimization converged.' not in log
            or 'Using the geometry in the archive file' not in log or 'using 8 threads per process' not in log
            or 'Convergence not reached' in log or 'EXCEPTION RAISED' in log):
        raise ValueError(f'failed production run in {folder}')
    method, = re.findall(r'METHOD: CASSCF\s+([\d.]+)', log)
    energies, = re.findall(r'CUDA_CASSCF energies (.*)', log)
    stats = profile_fields(log)
    return dict(casscf_s=float(method), process_s=float(timing[0]), rss_KiB=int(timing[3]),
                macros=int(stats['macros']), micros=int(stats['micros']),
                final_Eh=list(map(float, energies.split())),
                stages_s={key: float(stats[key]) for key in
                          ('setup', 'fci_xform', 'fci_rdm', 'fock_q', 'denom', 'micro', 'upd', 'semi')})


def report(root):
    cpu = parse_run(root/'cpu', 'cpu', fixture('cpu'))
    initial = orbital_bytes(root/'cpu'/'initial.bin')
    data = dict(initial_bytes=len(initial), cpu=cpu)
    for kind in ['gpu', 'adaptive', 'prod', 'prod_adaptive', 'prod_small', 'implicit', 'legacy']:
        single = kind in ('prod_small', 'implicit', 'legacy')
        folders = [root/kind] if single else [root/f'{kind}{i}' for i in range(1, 6)]
        group = []
        for folder in folders:
            log = (folder/'run.log').read_text()
            blocks = fixture(kind)
            if kind.startswith('prod'):
                run = production(folder, log, blocks)
            else:
                run = parse_run(folder, 'gpu', blocks)
                if orbital_bytes(folder/'initial.bin') != initial:
                    raise ValueError(f'initial orbitals changed in {folder}')
            run['coverage'] = coverage(log, run['macros'], run['micros'])
            run['device_samples'] = samples(folder)
            run['checks'] = checks(cpu['final_Eh'], run['final_Eh'])
            run['matrix'] = 'csr' if 'CUDA_CSF_MATRIX nnz=' in log else 'implicit'
            run['davidson_fallbacks'] = log.count('CUDA_CI_DAVIDSON_FALLBACK')
            if any(row['failed'] for row in run['checks'].values()):
                raise ValueError(f'final state energy or gap check failed in {folder}')
            group.append(run)
        times = [run['casscf_s'] for run in group]
        data[kind] = dict(casscf_s=times, median_s=median(times), below_2_s=sum(t < 2. for t in times),
                          speedup=cpu['casscf_s']/median(times), runs=group)
    return data


def write_csv(path, reports):
    """One row per fresh process. Stage times are overlapping diagnostics."""
    rows = []
    for batch, data in enumerate(reports, 1):
        for group in ('cpu', 'gpu', 'adaptive', 'prod', 'prod_adaptive', 'prod_small', 'implicit', 'legacy'):
            runs = [data[group]] if group == 'cpu' else data[group]['runs']
            for index, run in enumerate(runs, 1):
                row = dict(batch=batch, group=group, run=index, matrix=run.get('matrix', 'cpu'))
                row.update((key, run[key]) for key in ('casscf_s', 'process_s', 'macros', 'micros', 'rss_KiB'))
                row.update((key+'_s', val) for key, val in run['stages_s'].items())
                if group != 'cpu':
                    ci = run['coverage']['ci']
                    row.update((key, ci[key]) for key in ('iterations', 'davidson_images', 'schur_images', 'peak_bytes'))
                    row.update(run['device_samples'])
                    for obj in ('states', 'gaps'):
                        for field in ('max_error_Eh', 'abs_fallback', 'failed'):
                            row[obj+'_'+field] = run['checks'][obj][field]
                rows.append(row)
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    if args.prepare:
        for group in ['cpu', 'gpu', 'adaptive', 'prod', 'prod_adaptive', 'prod_small', 'implicit', 'legacy']:
            (args.directory/f'{group}.json').write_text(json.dumps(dict(bagel=fixture(group)), indent=2)+'\n')
    else:
        result = report(args.directory)
        if args.csv:
            write_csv(args.csv, [result])
        print(json.dumps(result, indent=2, allow_nan=False))
