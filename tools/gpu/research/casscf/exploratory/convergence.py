#!/usr/bin/env python3
"""Diagnose first crossings along a single TPE trajectory. Never certify these frames."""
import argparse
import csv
import math
import re
from pathlib import Path
from diagnostics import energy_vector, require, write


def diagnose(log, folder):
    text = log.read_text()
    es = {int(i): energy_vector(v, 3) for i, v in re.findall(r'^STEP_RESULT (\d+) (.+)$', text, re.M)}
    grad = {
        int(i): (float(g), float(c)) for i, g, c in re.findall(r'^STEP_RMS (\d+) (\S+) (\S+)$', text, re.M)
    }
    require(
        es.keys() == grad.keys()
        and list(grad) == list(range(len(es)))
        and all(0 <= g < math.inf and 0 <= c <= 1e-13 for g, c in grad.values()),
        'Incomplete strict-CI trace',
    )
    folder.mkdir(parents=True)
    points = {
        str(x): next((i for i, (r, _) in grad.items() if r < x), None)
        for x in (1e-8, 1e-9, 1e-10, 1e-11, 5e-12, 2e-12, 1e-12)
    }
    write(
        folder / 'crossings.json',
        dict(
            diagnostic_only=True,
            exit_code=int((log.parent / 'exit.txt').read_text()),
            completed_steps=len(grad),
            first_below=points,
        ),
    )
    with (folder / 'trace.csv').open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            ['iter', 'orbital_rms', 'ci_rms', 'mean_Eh', 'E0', 'E1', 'E2', 'gap10', 'gap20', 'gap21']
        )
        for i, e in es.items():
            gaps = (e[1] - e[0], e[2] - e[0], e[2] - e[1])
            w.writerow([i, *grad[i], math.fsum(e) / 3, *e, *gaps])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    diagnose(args.log, args.output)
