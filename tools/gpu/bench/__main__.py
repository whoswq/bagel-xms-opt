"""Prepare and audit geometry-started HF and multireference calculations."""
import argparse
import os
from pathlib import Path

from .cases import CASES, METHODS, TASKS, LOCAL, base, reference_method
from .prepare import PRECISIONS, prepare
from .report import report
from .run import run, destination
from .workflows import workflows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    for name in ('prepare', 'run', 'workflows'):
        p = commands.add_parser(name)
        p.add_argument('--tables', type=Path, help='BGCSF01 directory. Optional for input inspection')
        if name in ('run', 'workflows'):
            p.add_argument('--threads', type=int, default=4)
            p.add_argument('--device', default='0')
            p.add_argument('--lock', type=Path)
            p.add_argument('--gpu-binary', type=Path, default=os.getenv('BAGEL_GPU_BINARY'))
        if name == 'workflows':
            p.add_argument('action', choices=('prepare', 'run', 'audit'))
            p.add_argument('--root', type=Path, required=True, help='One directory for all applicable plans')
            eligible = [name for name, info in CASES.items() if 'capacity_method' not in info]
            p.add_argument('--cases', nargs='+', choices=eligible, required=True)
            p.set_defaults(backend='gpu', no_reuse_df=False, repeat=1, wide_probe=None, cuda_build=None)
            continue
        p.add_argument('--cases', nargs='+', choices=CASES, help='default: eight paired systems')
        p.add_argument('--method', choices=METHODS, default='casscf')
        p.add_argument('--tasks', nargs='+', choices=TASKS, default=['energy'])
        p.add_argument('--backend', choices=('cpu', 'gpu', 'both'), default='both')
        p.add_argument('--precision', choices=PRECISIONS, default='fast',
                       help='GPU profile (default fast). Use accurate for comparisons or fp64 for native arithmetic.')
        p.add_argument('--no-reuse-df', action='store_true')
        p.add_argument('--output', type=Path, help='fresh directory under .local/benchmarks by default')
        if name == 'run':
            p.add_argument('--repeat', type=int, default=1)
            p.add_argument('--cpu-binary', type=Path, default=os.getenv('BAGEL_CPU_BINARY'))
            p.add_argument('--wide-probe', type=Path,
                           help='optional legacy per-root diagnostic for dz14 (default: regular GPU binary)')
            p.add_argument('--cuda-build', type=Path, help='Use src/BAGEL from this GPU build directory')
    for name in ('audit', 'report'):
        p = commands.add_parser(name)
        p.add_argument('--runs', type=Path, default=LOCAL/'runs')
        p.add_argument('--gpu-reference', type=Path, help='Single matching accurate run directory')
    args = parser.parse_args(argv)
    try:
        if args.command == 'workflows':
            return workflows(args)
        if args.command == 'list':
            for name, info in CASES.items():
                mol, _, guess, cas = base(name)['bagel']
                model = f"SA{cas['nstate']}-CAS({guess['nelec']},{guess['nact']})"
                scope = 'default' if info['default'] else 'explicit'
                scope += ' cpu+gpu' if info['cpu'] else ' GPU only'
                if 'capacity_method' not in info:
                    scope += ' ' + reference_method(name)
                print(name, info['label'], model, mol['basis'], info['driver'], scope, sep='\t')
            return 0
        if args.command in ('audit', 'report'):
            return report(args.runs, display=args.command == 'report', gpu_reference=args.gpu_reference)
        path = destination(args)
        if path.exists():
            raise ValueError(f'Output already exists: {path}')
        print(path, flush=True)
        if args.command == 'prepare':
            prepare(args, path)
            return 0
        run(args, path)
        return report(path, display=True)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
