"""Compare the first vertical singlet gaps from audited EOM and XMS energy runs.

The signed method difference has no numerical pass/fail threshold. State
ordering is by energy only. Do not infer state character from this table.
"""
import argparse
from math import isfinite
from pathlib import Path

from .cases import DEFAULT, base
from .eom import MATCHED, read_run, usable
from .prepare import write
from .report import read, sample

# Convert both full-precision gaps with a common factor (CODATA 2018).
EV = 27.211386245988


def xms_run(folder, plan, job):
    name = job['case']
    checked = sample(folder, plan, job)
    result = dict(execution=checked['execution'], convergence=checked['convergence'],
                  backend=job['backend'], precision=plan['precision'], source=checked['path'],
                  solver_errors=checked['solver_errors'])
    if (checked['execution'] != 'completed' or checked['convergence'] != 'converged'
            or checked['solver_errors'] or not checked['settings_match'] or checked['code'] != 0):
        return result
    energies = checked['energies']['xms']
    if (len(energies) != base(name)['bagel'][-1]['nstate'] or len(energies) < 2 or
            not all(map(isfinite, energies)) or sorted(energies) != energies):
        raise ValueError(f'{name}: invalid final XMS spectrum')
    result.update(ground=energies[0], excited=energies[1], gap=energies[1]-energies[0])
    return result


def compare_gap(run, xms):
    result = dict(accepted=False, eom_execution=run['execution'], eom_convergence=run['convergence'],
                  eom_coverage=run['coverage'], eom_error=run.get('error'), xms=xms)
    if 'gap' in xms:
        result['xms_eV'] = xms['gap']*EV
    if usable(run) and run['coverage'] in MATCHED:
        first, = run['roots']
        result.update(eom_gap=first['omega'], eom_eV=first['omega']*EV,
                      eom_total=first['total'], eom_ground=run['ground'], residual=first['residual'])
        if 'gap' in xms:
            result['eom_minus_xms_eV'] = (first['omega']-xms['gap'])*EV
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eom', type=Path, required=True, help='Single-root CASE/{cpu,gpu} tree')
    parser.add_argument('--xms', type=Path, nargs='+', required=True, help='Run directories with plan.json')
    parser.add_argument('--cases', choices=DEFAULT, nargs='+', default=DEFAULT)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='gpu')
    parser.add_argument('--cc3', action='store_true', help='Read EOM-CC3 instead of EOM-CCSD')
    parser.add_argument('--gpu-precision', choices=('fp64', 'accurate', 'fast'), default='fp64')
    parser.add_argument('--sample', type=int, default=1)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    targets = {}
    for index, folder in enumerate(args.xms):
        plan = read(folder/'plan.json')
        if plan['method'] != 'xms-caspt2' or plan['tasks'] != ['energy']:
            parser.error(f'Expected an XMS-CASPT2 energy run in {folder}')
        for job in plan['jobs']:
            name = job['case']
            if name not in args.cases or job['backend'] != args.backend or job['sample'] != args.sample:
                continue
            if name in targets:
                parser.error(f'Multiple XMS runs for {name}')
            targets[name] = dict(xms_run(folder, plan, job), archive_index=index)
    rows = {}
    for name in args.cases:
        run = read_run(args.eom/name/args.backend, name, args.backend, single=True,
                       cc3=args.cc3, gpu_precision=args.gpu_precision)
        rows[name] = compare_gap(run, targets.get(name, dict(execution='missing')))
        print(name, *(f'{key}={rows[name].get(key, "missing")}' for key in
                      ('eom_eV', 'xms_eV', 'eom_minus_xms_eV')))
    write(args.report, dict(eV_per_Eh=EV, backend=args.backend, cases=rows,
                            eom_method='eom-cc3' if args.cc3 else 'eom-ccsd',
                            requested_precision=args.gpu_precision if args.backend == 'gpu' else 'fp64'))
    return int(any('eom_minus_xms_eV' not in row for row in rows.values()))


if __name__ == '__main__':
    raise SystemExit(main())
