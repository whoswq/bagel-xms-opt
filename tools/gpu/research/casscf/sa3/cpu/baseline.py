#!/usr/bin/env python3
"""Retest the archived independent GPU trajectory against the first CPU solve."""
import argparse
import json
from pathlib import Path
import sys

from reference import CAS, prepare, validate
from report import analyze, energies

sys.path[:0] = [str(CAS/'sa3'), str(CAS.parents[1])]
from benchmark import check_energy, check_step_energy
from compare import Frames, array, characterize, pair, representation


def differences(cpu, gpu, first, second):
    expected = energies(cpu['casscf']['energies_Eh'])
    actual = energies(gpu['final'][k] for k in ('E0', 'E1', 'E2'))
    expected['RHF'] = cpu['rhf']['energy_Eh']
    actual['RHF'] = gpu['rhf']['energy']
    items = {k: dict(cpu_Eh=v, gpu_Eh=actual[k], delta_Eh=actual[k]-v,
                     **check_energy(v, actual[k])) for k, v in expected.items()}
    groups = {'states': ['E0', 'E1', 'E2'], 'gaps': ['gap10', 'gap20', 'gap21'], 'rhf': ['RHF']}
    failed = {g: sum(items[k]['failed'] for k in keys) for g, keys in groups.items()}
    # Only compare macro indices where both runs still have an unconverged state.
    steps = list(zip(first[:-1], second[:-1]))
    diagnostic = {}
    for group in ('states', 'gaps'):
        tests = [[check_step_energy(x[k], y[k]) for k in groups[group]] for x, y in steps]
        peak = max(((t['error'], i, k) for i, row in enumerate(tests)
                    for k, t in zip(groups[group], row)), default=(None, None, None))
        diagnostic[group] = dict(steps=len(steps),
            max_error_Eh=peak[0], max_iter=peak[1], max_item=peak[2],
            steps_outside=sum(any(t['failed'] for t in row) for row in tests),
            abs_fallback=sum(t['abs_fallback'] for row in tests for t in row))
    return dict(final=items, failed=failed, abs_fallback=0, intermediate=diagnostic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('cpu', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    data, rhf = prepare(root)
    state, first = validate(args.cpu, data)
    folder = root/'sa3-1220/gpu/expanded'
    gpu, second = analyze(folder, None)
    old = json.loads((CAS/'sa3/gpu/expanded/results.json').read_text())
    if gpu['final'] != old['final'] or not 0 <= gpu['ci_rms'] <= state['thresh_fci']:
        raise ValueError('Different archived GPU run or unconverged CI')
    results = differences(dict(rhf=rhf, casscf=state), gpu, first, second)
    s = array(args.cpu/'snapshots/overlap.bin', (778, 778))
    ops, _ = representation(data['bagel'][0]['geometry'], s, array(root/'stability-1220/H.bin', s.shape))
    # D2 alignment identifies equivalent orbital orientations. Energies keep their original order.
    left, right = Frames(args.cpu, s), Frames(folder, s)
    results['overlap'] = pair(left, right, ops)
    indices = {v['max_iter'] for v in results['intermediate'].values()} - {None}
    results['peak_step_overlap'] = {
        str(i): characterize(left.read(83, k=i), right.read(83, k=i), 83)
        for i in sorted(indices)}
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(any(results['failed'].values()))


if __name__ == '__main__':
    sys.exit(main())
