"""Keep the old command lines for archive replay, route suite commands here."""
import sys


def forward(method, *, derivatives=False):
    args = sys.argv[1:]
    if not args or args[0] not in ('list', 'prepare', 'run', 'audit', 'report'):
        return
    from .__main__ import main
    if args[0] in ('prepare', 'run'):
        flags = {arg.partition('=')[0] for arg in args}
        if '--method' not in flags:
            args.extend(['--method', method])
        if derivatives and '--tasks' not in flags:
            args.extend(['--tasks', 'energy', 'gradient', 'nac'])
    raise SystemExit(main(args))
