"""Reproduce the Oxazole E+F+N benchmark, including full precision output."""
import argparse
import csv
import json
import math
import re
from statistics import mean, median
from pathlib import Path

if __package__:
    from .full_summary import checks, orbital_bytes, parse_run, profile_fields, update_times
    from .short_probe import ROOT, replace_once
    from .full_inputs import cases, inputs
else:
    from full_summary import checks, orbital_bytes, parse_run, profile_fields, update_times
    from short_probe import ROOT, replace_once
    from full_inputs import cases, inputs


def efn_input(device):
    path = next(source for name, _, _, source in cases() if name == 'oxazole')
    data = json.loads((ROOT / path).read_text())
    job = data['bagel'][1]['method'][0]
    job['probe_initial'] = True
    job['casscf_opt']['profile'] = True
    job['smith_opt']['profile'] = True
    if device:
        job['casscf_opt']['gpu'] = dict(enabled=True, device=0, memory_fraction=.95, ozaki2=True)
    return data


def force_probe():
    source = (ROOT / 'src/grad/force.cc').read_text()
    marker = '      auto force = make_shared<GradEval<CASPT2Grad>>(cinput, geom_, ref_);'
    source = replace_once(source, marker + '\n      energyvec = force->energyvec();\n      ref = force->ref();\n      if (compute_dipole)\n        force->compute_dipole();\n      vector<pair<string, shared_ptr<const GradInfo>>> jobs;', '''
      const double start_e = casopt::now_sec();
''' + marker + '''
      energyvec = force->energyvec();
      const double end_e = casopt::now_sec();
      ref = force->ref();
      if (compute_dipole)
        force->compute_dipole();
      vector<pair<string, shared_ptr<const GradInfo>>> jobs;''')
    marker = '        vector<shared_ptr<GradFile>> outs = force->compute_batch(jobs);'
    source = replace_once(source, marker, marker + r'''
        const double end_fn = casopt::now_sec();
        ostringstream probe;
        probe << scientific << setprecision(17) << "EFN_SECONDS " << end_e-start_e << " " << end_fn-end_e;
        probe << "\nEFN_ENERGY";
        for (double e:energyvec) probe << " " << e;
        for (size_t j=0;j<jobs.size();++j) {
          probe << "\nEFN_VECTOR " << jobs[j].first;
          for (size_t i=0;i<outs[j]->size();++i) probe << " " << outs[j]->data()[i];
        }
        cerr << probe.str() << endl;''')
    return '#include <src/casopt/profile.h>\n' + source


def vector_checks(ref, test):
    if len(ref) != 24 or len(test) != 24 or not all(math.isfinite(x) for x in ref+test):
        raise ValueError('expected two (8,3) arrays of finite components')
    errors = []
    failed = fallback = 0
    for i in range(0, 24, 3):
        a, b = ref[i:i+3], test[i:i+3]
        err = math.dist(a, b)
        rel = 1.e-12*max(math.hypot(*a), math.hypot(*b))
        failed += err > max(1.e-12, rel)
        fallback += rel < err <= 1.e-12
        errors.append(err)
    return dict(errors=errors, max_error=max(errors), worst_atom_1based=1+errors.index(max(errors)),
                failed=failed, abs_fallback=fallback)


def fields(log, name):
    line, = re.findall(r'^\s*' + re.escape(name) + r' (.*)$', log, re.M)
    return {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)}


def coverage(log, macros, micros):
    ci = fields(log, 'CUDA_CI')
    df = fields(log, 'CUDA_CAS_RAW_HITS')
    hv = fields(log, 'CUDA_CAS_HESSIAN')
    tr = sum(map(int, re.findall(r'CUDA_CI_TR steps=(\d+) rotations=\d+ resident=1', log)))
    ah = sum(map(int, re.findall(r'CUDA_CAS_MICRO steps=(\d+)', log)))
    if (ci['rows'] != 13860 or ci['states'] != 8 or ci['solves'] != macros
            or ci['natural'] != macros or ci['rdm'] != macros+1 or ci['denominator'] != macros-1
            or ci['transport'] != macros or ci['semi'] != 1 or ci['mo'] != macros
            or not ci['schur_calls'] or not ci['schur_images'] or not tr or not ah
            or tr+ah != micros or hv['steps'] != micros or hv['updates'] != macros-1
            or df['projections'] != macros or df['active'] != macros or 'semi_hit=1' not in log
            or ' match=0' in log or re.search(r'CUDA_CAS_ERI .*failed=[1-9]', log)):
        raise ValueError('incomplete CUDA execution or failed integral validation')
    return dict(ci=ci, df=df, hessian=hv, resident_trust_region=tr, resident_aughess=ah)


def samples(folder):
    with (folder/'monitor.csv').open() as f:
        data = [tuple(map(float, row[1:])) for row in csv.reader(f) if row]
    # Report peaks only. Polling covers the whole process, including startup
    # and the CPU-only gradient phase. GPU counters are board-wide.
    util, watts, mem = zip(*data)
    return dict(samples=len(data), peak_util_pct=max(util), peak_power_W=max(watts),
                peak_memory_MiB=max(mem), process_mean_util_pct=round(mean(util), 2),
                process_mean_power_W=round(mean(watts), 2))


def one(log, pattern):
    value, = re.findall(pattern, log, re.M)
    return value


def efn_run(folder, device):
    data = json.loads((folder/'input.json').read_text())
    log = (folder/'run.log').read_text()
    timing = (folder/'time.txt').read_text().split()
    if (data != efn_input(device) or len(timing) != 5 or timing[-1] != '0'
            or 'using 8 threads per process' not in log or 'SCF iteration converged.' not in log
            or 'Second-order optimization converged.' not in log or 'Convergence not reached' in log
            or device != ('CUDA_CI rows=' in log)):
        raise ValueError(f'failed or mismatched full job in {folder}')
    e, fn = map(float, one(log, r'^EFN_SECONDS (\S+) (\S+)$'))
    ref = float(one(log, r'- Reference calculation\s+([\d.]+)$'))
    rhf = float(one(log, r'CAS_REFERENCE_RHF seconds=(\S+)$'))
    mol = float(one(log, r'METHOD: MOLECULE\s+([\d.]+)$'))
    forces = float(one(log, r'METHOD: FORCES\s+([\d.]+)$'))
    if not 0 < rhf < ref < e < e+fn <= forces+.02 < float(timing[0])+.04:
        raise ValueError('inconsistent wall timers')
    stats = profile_fields(log)
    macro, micro = int(stats['macros']), int(stats['micros'])
    it, rms, *cas = map(float, one(log, r'^CAS_FINAL (.*)$').split())
    energies = list(map(float, one(log, r'^EFN_ENERGY (.*)$').split()))
    vectors = {k: list(map(float, v.split())) for k, v in re.findall(r'^EFN_VECTOR (\w+) (.*)$', log, re.M)}
    z = re.findall(r'^Z_NATIVE_RESIDUAL threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+) iterations=(\d+)', log, re.M)
    if (len(cas) != 8 or len(energies) != 8 or it+1 != macro or not 0 <= rms < 1.e-8
            or set(vectors) != {'force', 'nacme'} or len(z) != 2
            or any(not (0 <= float(g) < float(t) and 0 <= float(c) < float(t)) for t, g, c, _ in z)):
        raise ValueError('incorrect states or nonconverged solution')
    details = {}
    for key, t in re.findall(r'^\s+- (.+?)\s+([\d.]+)$', log, re.M):
        if key != 'Z-CASSCF solve (nested)':
            details.setdefault(key, []).append(float(t))
    walls = [float(t) for t in re.findall(r'^MACRO_WALL \d+ (\S+)$', log, re.M)]
    return dict(wall_s=float(timing[0]), user_s=float(timing[1]), system_s=float(timing[2]),
                rss_KiB=int(timing[3]), molecule_s=mol, forces_s=forces, energy_s=e, derivatives_s=fn,
                rhf_s=rhf, casscf_reference_s=ref-rhf, xms_after_ref_s=e-ref,
                startup_teardown_s=float(timing[0])-mol-e-fn, timers_s=details,
                macros=macro, micros=micro, gradient_rms=rms, update_intervals_s=walls,
                **update_times(log, macro, 8),
                cas_stages_s={k: float(stats[k]) for k in ('setup', 'fci_xform', 'fci_rdm',
                    'fock_q', 'metric', 'denom', 'micro', 'upd', 'total', 'semi')},
                casscf_Eh=cas, xms_Eh=energies, vectors=vectors, z_iterations=[int(i[-1]) for i in z],
                gpu=coverage(log, macro, micro) if device else None, monitor=samples(folder) if device else None)


def compare(root, prefix='efn'):
    folders = [root/(prefix+'_'+s) for s in ('cpu', 'gpu')]
    cpu, gpu = [efn_run(d, i == 1) for i, d in enumerate(folders)]
    if (cpu['macros'], cpu['micros']) != (gpu['macros'], gpu['micros']):
        raise ValueError('unequal iteration counts')
    initial = orbital_bytes(folders[0]/'initial.bin')
    if initial != orbital_bytes(folders[1]/'initial.bin'):
        raise ValueError('initial orbitals differ')
    return dict(initial_bytes=len(initial), cpu=cpu, gpu=gpu, speedup=cpu['wall_s']/gpu['wall_s'],
                accuracy=dict(**{k: checks(cpu[k+'_Eh'], gpu[k+'_Eh'], intermediate=k == 'first')
                                 for k in ('first', 'casscf', 'xms')},
                              **{k: vector_checks(cpu['vectors'][k], gpu['vectors'][k]) for k in ('force', 'nacme')}))


def report(root):
    result = compare(root)
    initial = orbital_bytes(root/'efn_cpu'/'initial.bin')
    _, mol, job, source = next(c for c in cases() if c[0] == 'oxazole')
    blocks = inputs(mol, job)
    result['source'] = source
    result['standalone'] = {}
    prod = root/'production'
    if prod.is_dir():
        expected = efn_input(True)
        method = expected['bagel'][1]['method'][0]
        del method['probe_initial'], method['casscf_opt']['profile'], method['smith_opt']['profile']
        log = (prod/'run.log').read_text()
        timing = (prod/'time.txt').read_text().split()
        if (json.loads((prod/'input.json').read_text()) != expected or len(timing) != 5 or timing[-1] != '0'
                or 'using 8 threads per process' not in log or 'Second-order optimization converged.' not in log
                or fields(log, 'CUDA_CI')['solves'] != result['gpu']['macros']
                or 'EFN_SECONDS' in log or 'CASOPT_PROF' in log):
            raise ValueError('unexpected production job')
        result['production'] = dict(wall_s=float(timing[0]), rss_KiB=int(timing[3]),
            forces_s=float(one(log, r'METHOD: FORCES\s+([\d.]+)$')),
            reference_s=float(one(log, r'- Reference calculation\s+([\d.]+)$')),
            monitor=samples(prod))
    if (root/'single').is_dir():
        d = root/'single'
        if orbital_bytes(d/'initial.bin') != initial:
            raise ValueError('unmatched single host thread reference')
        run = parse_run(d, 'gpu', blocks['gpu'], threads=1)
        result['one_host_thread'] = dict(casscf_s=run['casscf_s'], monitor=samples(d),
            coverage=coverage((d/'run.log').read_text(), run['macros'], run['micros']))
    for name in ('cpu', 'before', 'final'):
        side = 'cpu' if name == 'cpu' else 'gpu'
        runs = []
        for d in sorted(root.glob(name+'[0-9]*')):
            if orbital_bytes(d/'initial.bin') != initial:
                raise ValueError(f'unmatched reference at {d}')
            run = parse_run(d, side, blocks[side])
            if (run['macros'], run['micros']) != (result['cpu']['macros'], result['cpu']['micros']):
                raise ValueError(f'different iteration counts in {d}')
            if name == 'final':
                run['coverage'] = coverage((d/'run.log').read_text(), run['macros'], run['micros'])
            if side == 'gpu':
                run['monitor'] = samples(d)
            runs.append(run)
        if not runs:
            if name == 'before':
                continue
            raise ValueError(f'missing standalone CASSCF runs for {name}')
        result['standalone'][name] = dict(times_s=[r['casscf_s'] for r in runs],
            median_s=median(r['casscf_s'] for r in runs),
            median_stages_s={k: median(r['stages_s'][k] for r in runs) for k in runs[0]['stages_s']},
            median_update_s=median(r['update_mean_s'] for r in runs),
            energy_checks=[checks(result['cpu']['casscf_Eh'], r['final_Eh']) for r in runs],
            monitors=[r['monitor'] for r in runs if 'monitor' in r])
    return result


def write_timings(result, path):
    c, g = result['cpu'], result['gpu']
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scope', 'stage', 'cpu_8_s', 'gpu_1_host_8_s', 'cpu_over_gpu'])
        def row(group, stage, x, y):
            writer.writerow([group, stage, f'{x:.6f}', f'{y:.6f}', f'{x/y:.5f}' if y else ''])
        for key in ['wall_s', 'energy_s', 'derivatives_s', 'forces_s']:
            row('total', key[:-2], c[key], g[key])
        for key in ['molecule_s', 'rhf_s', 'casscf_reference_s', 'xms_after_ref_s', 'derivatives_s',
                    'startup_teardown_s']:
            row('partition', key[:-2], c[key], g[key])
        for key in c['cas_stages_s']:
            row('cas_profile', key, c['cas_stages_s'][key], g['cas_stages_s'][key])
        for i, (x, y) in enumerate(zip(c['update_intervals_s'], g['update_intervals_s']), 1):
            row('cas_update', i, x, y)
        for key, times in c['timers_s'].items():
            row('detail', key, sum(times), sum(g['timers_s'][key]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['cpu', 'gpu', 'probe', 'report'])
    parser.add_argument('directory', type=Path, nargs='?', default=Path('.'))
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    if args.mode == 'probe':
        print(force_probe())
    else:
        output = report(args.directory) if args.mode == 'report' else efn_input(args.mode == 'gpu')
        if args.mode == 'report' and args.csv:
            write_timings(output, args.csv)
        print(json.dumps(output, indent=2, allow_nan=False))
