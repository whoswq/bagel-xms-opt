"""Measure independent preparation + restart processes for comparison with pipeline.py."""
import argparse
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import archive, compare, launch, link_table, parse_result, preparation, read_log, require, save
from pipeline import inputs, read


def measure(args, name, i):
    folder = args.work/'split'/name/str(i)
    folder.mkdir(exist_ok=True, parents=True)
    job, cas = preparation(name, True)
    link_table(folder, args.tables, cas['csf_table'])
    prep = archive(folder, job, args.exe.resolve())
    require(not prep['reused'], 'use a fresh work directory for each split run')
    restart = dict(bagel=[dict(title='load_ref', file='ref'), inputs(name, 'base')['bagel'][-1]])
    launch(args.exe.resolve(), folder, 'restart', restart)
    text, wall = read_log(folder, 'restart')
    require('NEVPT2_CUDA_GRAM' in text and 'NEVPT2_GRAM_FALLBACK' not in text, 'missing GPU Gram')
    row = parse_result(text, 'cuda', 0)
    row.update(prepare_s=prep['wall'], restart_s=wall, wall=prep['wall']+wall, archive_bytes=prep['archive_bytes'])
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exe', type=Path)
    ap.add_argument('--tables', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True, help='pipeline benchmark directory with base/ logs')
    ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--repeat', type=int, default=1)
    args = ap.parse_args()
    results = {}
    for name in args.cases:
        runs = [measure(args, name, i) for i in range(args.repeat)]
        base = read(args.work/'base'/name, name, 'base', 0)
        rows = {('split', i): {0: row} for i, row in enumerate(runs)}
        rows[('base', 0)] = {0: base}
        errors = []
        accuracy = compare(rows, ['split'], [0], args.repeat, errors, 'base')
        results[name] = dict(runs=runs, median_s={k: median(r[k] for r in runs)
                             for k in ('prepare_s', 'restart_s', 'seconds', 'wall')},
                             accuracy=accuracy, errors=errors)
    save(args.work/'split.json', results)
    raise SystemExit(int(any(data['errors'] for data in results.values())))
