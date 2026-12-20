#!/usr/bin/env python3
"""Render a self-contained explorer of excited-state gaps and wavefunction overlaps."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compact(data, extra):
    traces = {}
    for name, run in {**data['runs'], **data['limited']}.items():
        if 'accepted' not in run:
            continue
        points = list(zip(run['accepted'], run['gap21_Eh']))
        if len(points) != len(run['steps_S12']) + 1:
            raise ValueError('Missing adjacent overlaps')
        traces[name] = dict(points=points, steps=run['steps_S12'], averaged=True,
                            limited=name in data['limited'])
    for tag, run in extra['runs'].items():
        name = 'SA2-8' if tag == 'resume20' else 'cpu-' + tag
        points = [(s['macro'],s['gap21']) for s in run['steps']]
        steps = [{k:s[k] for k in ('S12_singular','S12_abs')} for s in run['steps'][1:]]
        traces[name] = dict(points=points, steps=steps, averaged=False)
    return dict(traces=traces, pairs=data['pairs'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=HERE / 'results.json')
    p.add_argument('--output',type=Path,default=HERE / 'overlap.html')
    args = p.parse_args()
    data = compact(json.loads(args.results.read_text()),json.loads((HERE/'third_root.json').read_text()))
    payload = json.dumps(data, separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    args.output.write_text((HERE/'overlap.template').read_text().replace('/*DATA*/',payload))


if __name__ == '__main__':
    main()
