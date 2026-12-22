"""Cross-check the optional native CPU action and its adjoint against the dense panels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytic import sacasscf
from analytic.adjoint import audit
from cubic import Cubic
from cubic.device import audit as energy_check
from cubic.panel import read_inputs
from verify import compare, require, fixture


def trial(data, library):
    ref = Cubic(data, max_mib=6144)
    test = Cubic(data, max_mib=6144, sparse_library=library)
    return energy_check(ref, test)


def execute(args):
    rows = {}
    for tag, row, data in read_inputs(args.root, args.transfer, args.supplemental):
        rows[tag + '/' + row['key']] = trial(data, args.library)
    require(len(rows) == 72, 'incomplete fixed set')
    if args.ethylene:
        with np.load(args.ethylene) as z:
            rows['ethylene'] = trial(dict(z), args.library)

    # A nonsymmetric seed tests the nonadiabatic numerator and both pullbacks.
    data = fixture(seed=11)
    w = np.array([[0.3, 0.2], [0.5, -0.7]])
    left = Cubic(data, s=1.7).pullback(w)
    right = Cubic(data, s=1.7, sparse_library=args.library).pullback(w)
    cot = {k: compare(left[k], right[k]) for k in left}
    cartesian = {}
    for name in ('lih', 'df_lih', 'water', 'h3'):
        ref = sacasscf.prepare(audit.reference(name))
        a = Cubic(ref.data).response(ref)
        b = Cubic(ref.data, sparse_library=args.library).response(ref)
        cartesian[name] = audit.compare(a, b, name == 'h3')
    matrices = ('image', 'third', 'heff')
    arrays = [r[k] for r in rows.values() for k in matrices]
    total = audit.combine(
        [*(dict(states=r['states'], gaps=r['gaps']) for r in rows.values()), *cartesian.values()]
    )
    total['operator'] = dict(
        checked=len(arrays),
        abs_fallback=sum(v['abs_fallback'] for v in arrays),
        failed=sum(v['failed'] for v in arrays),
        max_error=max(v['error'] for v in arrays),
    )
    print(total)
    require(all(r['failed'] == 0 for r in total.values()), total)
    return dict(environment=audit.environment(), total=total, cartesian=cartesian, cotangent=cot, panel=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=Path)
    p.add_argument('root', type=Path)
    p.add_argument('transfer', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--supplemental', type=Path)
    p.add_argument('--ethylene', type=Path)
    args = p.parse_args()
    report = execute(args)
    with args.out.open('x') as f:
        print(json.dumps(report, allow_nan=False, indent=2), file=f)
