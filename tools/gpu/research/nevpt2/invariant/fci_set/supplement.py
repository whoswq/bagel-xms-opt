"""Paired basis sets and water model-space checks. Separate from the primary panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from solve import solve
from prepare import prepare, build_info, plan, save, MAIN


def records(path, points, subdir):
    for p in points:
        if 'reference' in p['failures']:
            log = (path / p['key'] / 'reference.log').read_text(errors='replace')
            p['failure_diagnostics'] = sorted(
                set(
                    x.strip()
                    for x in log.splitlines()
                    if 'Intel MKL ERROR:' in x or 'EXCEPTION RAISED:  dsyev' in x
                )
            )
    return dict(panel=subdir, points=points)


def run(build, out, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for subdir in ['control', 'water43', 'water44', 'tracked']:
            cases = [
                (key, sp, r, subdir)
                for key, sp, r in plan()
                if (sp in MAIN if subdir == 'control' else sp == 'H2O')
            ]
            path = out / subdir
            path.mkdir()
            list(pool.map(prepare, [(build, path, c) for c in cases]))
            points = list(pool.map(solve, [path / item[0] for item in cases]))
            save(out / (subdir + '.json'), records(path, points, subdir))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    build = args.build.resolve(strict=True)
    meta = build_info(build)
    out = args.out.resolve()
    out.mkdir()
    save(out / 'build.json', meta)
    run(build, out, args.workers)
