"""Test the cubic adjoint against a forward derivative for every Cartesian component."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from analytic import pt, sacasscf
from analytic.adjoint import audit
from cubic import Cubic
from cubic.interaction import rotate
from response import herm
from verify import compare, require


class Forward(pt.Surface):
    def wave(self, tangent=None):
        result = super().wave(tangent)
        if tangent is not None:
            self.dx = result[len(self.c) :]
        return result


def delta_v(y, dh, deri, dci, **_):
    """d(H-H_D) in a frozen central semicanonical frame, including the SA Fock response."""
    p, sl, o, r = y.p, y.sl, y.o, y.rot
    fc = pt._close(dh, deri, p)
    d = y.density(dci @ y.u)
    f = fc + pt._jk(deri, sl, y.dm) + pt._jk(y.data['eri'], sl, d + d.T)
    const = np.trace((2 * f - dh - fc)[:p, :p])
    h = dh.copy()
    h[:p, :p] -= f[:p, :p]
    h[sl, sl] -= fc[sl, sl]
    h[o:, o:] -= f[o:, o:]
    g = deri.copy()
    g[(sl,) * 4] = 0.0
    return const, r.T @ h @ r, rotate(g, r)


def run_one(name, order, s, library=None):
    ref = sacasscf.prepare(audit.reference(name))
    model = Cubic(ref.data, order=order, s=s, max_mib=6144, sparse_library=library)
    z = model.response(ref)
    half = Forward(ref.data, order=order, s=0.5 * s, eta=1.0e-6)
    test = compare(half.x[len(half.c) :], model.x)
    base, m, n = model._ref, len(model.energies), ref.mol.natm
    num = np.empty((m, m, n * 3))
    residuals = []
    for j, v in enumerate(np.eye(n * 3).reshape(-1, n, 3)):
        tangent = ref.direction(v)
        residuals.append(ref.info['last_solve_residual'])
        # base.direction differentiates the original energy and the graph
        # connection in the corrected eigenbasis. Supply dK3 explicitly.
        raw = base.direction(**tangent)['numerator']
        half.direction(**tangent)
        dvx = model.plan.apply(model.x, delta_v(half, **tangent))
        dk = herm(2 * half.dx.T @ model.image + model.x.T @ dvx)
        num[:, :, j] = raw + herm(base.v.T @ dk @ base.v)
    num = num.reshape(m, m, n, 3)
    den = np.subtract.outer(model.energies, model.energies).T
    nac = np.zeros_like(num)
    np.divide(num, den[:, :, None, None], where=den[:, :, None, None] != 0.0, out=nac)
    grads = num[np.arange(m), np.arange(m)].copy()
    degenerate = np.ptp(model.energies) < 1.0e-7
    if degenerate:
        grads[:] = np.nan
        nac[0, 1] = nac[1, 0] = np.nan
    direct = dict(energies=model.energies, numerator=num, gradients=grads, nac=nac)
    stats = audit.compare(z, direct, degenerate)
    # The forward and reverse sweeps share the central eigensystem.
    for key in ('states', 'gaps'):
        del stats[key]
    return dict(
        name=name,
        order=order,
        s=s,
        generator=test,
        checks=stats,
        max_forward_residual=max(residuals),
        max_z_residual=max(d['residual'] for d in z['info']['solves']),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--ethylene', type=Path, help='also check 3 roots of ethylene with the sparse CPU library')
    args = p.parse_args()
    rows = []
    for inputs in [
        ('lih', 0, 1.7),
        ('df_lih', 'balanced', 100.0),
        ('water', 'balanced', 100.0),
        ('water', 1, 1.7),
        ('h3', 'balanced', 100.0),
    ]:
        row = run_one(*inputs)
        print(inputs, row['checks'], flush=True)
        rows.append(row)
    if args.ethylene:
        rows.append(run_one('ethylene', 'balanced', 100.0, args.ethylene))
        print(rows[-1], flush=True)
    totals = audit.combine([r['checks'] for r in rows])
    result = dict(environment=audit.environment(), total=totals, cases=rows)
    with args.out.open('x') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    require(all(r['failed'] == 0 for r in totals.values()), totals)
