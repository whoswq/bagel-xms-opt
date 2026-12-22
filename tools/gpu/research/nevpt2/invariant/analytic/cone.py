"""Full graph test on the two branching coordinates of equilateral H3."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import gto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytic import exterior, pt, sa_refs, sacasscf
from verify import require


# Orthonormal distortions of the three H atoms, identical to topology.h3.
base = np.array([[1.0, 0.0], [-0.5, np.sqrt(0.75)], [-0.5, -np.sqrt(0.75)]]) / np.sqrt(3.0)
modes = np.zeros((2, 3, 3))
modes[0, :, :2] = base @ np.diag([1.0, -1.0])
modes[1, :, :2] = base[:, ::-1]


def point(x, y):
    mc = sa_refs.reference('h3', x * modes[0] + y * modes[1])
    ref = sacasscf.prepare(mc)
    obj = pt.Surface(ref.data, order='balanced', eta=1.0e-6)
    return mc, ref, obj


def overlap(a, b):
    ma, _, p = a
    mb, _, q = b
    s = ma.mo_coeff.T @ gto.intor_cross('int1e_ovlp', ma.mol, mb.mol) @ mb.mo_coeff
    return exterior.overlap(p, q, p.rot.T @ s @ q.rot)


def loop(center, radius, n, shift=0.0):
    points, slopes, angles, connections = [], [], [], []
    for t in np.arange(n) * (2 * np.pi / n):
        x, y = radius * np.array([np.cos(t), np.sin(t)])
        curr = point(x + shift, y)
        points.append(curr)
        mc, ref, obj = curr
        tang = obj.direction(**ref.direction(x * modes[1] - y * modes[0]))
        connections.append(tang['nac'][0, 1])
        slopes.append(np.ptp(obj.energies) / radius)
        u, s, v = np.linalg.svd(overlap(center, curr))
        require(s.min() > 0.99, 'model subspace changed')
        h = ((u @ v) * (obj.energies - obj.energies.mean())) @ (u @ v).T
        angles.append(np.arctan2(2 * h[0, 1], h[0, 0] - h[1, 1]))
    link = np.array([overlap(points[j - 1], v).diagonal() for j, v in enumerate(points)])
    phase = np.sign(link).prod(axis=0)
    ang = np.unwrap(angles + angles[:1])
    winding = int(np.rint((ang[-1] - ang[0]) / (2 * np.pi)))
    require(
        abs(link).min() > 0.9 and np.all(phase == (1 if shift else -1)) and abs(winding) == int(not shift),
        'incorrect graph holonomy',
    )
    transported = np.cumprod(np.sign(link[1:].prod(axis=1)))
    integral = float(np.dot(np.r_[1.0, transported], connections) * 2 * np.pi / n)
    return dict(
        radius_bohr=radius,
        offset_bohr=shift,
        points=n,
        slopes_Eh_per_bohr=[min(slopes), max(slopes)] if not shift else None,
        min_overlap=float(abs(link).min()),
        signs=phase.tolist(),
        winding=winding,
        abs_nac_integral=abs(integral),
    )


def run():
    center = point(0.0, 0.0)
    mc, ref, obj = center
    derivs = [obj.direction(**ref.direction(v)) for v in modes]
    require(
        all(np.isnan(d['nac'][0, 1]) and np.isnan(d['gradients']).all() for d in derivs),
        'no individual gradients or derivative coupling at the intersection',
    )
    h = np.stack([d['numerator'] for d in derivs], axis=2)
    jac = np.stack([h[0, 0] - h[1, 1], 2 * h[0, 1]])
    slopes = np.linalg.svd(jac, compute_uv=False)
    require(slopes.min() > 0.1, 'rank deficient')
    rings = [loop(center, r, 20) for r in (0.006, 0.003)]
    outside = loop(center, 0.003, 20, shift=0.009)
    require(max(abs(np.array(rings[-1]['slopes_Eh_per_bohr']) - slopes)) < 5.0e-4, 'nonlinear gap')
    return dict(
        order='balanced',
        eta=1.0e-6,
        s=100.0,
        gap_Eh=float(np.ptp(obj.energies)),
        jacobian_Eh_per_bohr=jac.tolist(),
        singular_Eh_per_bohr=slopes.tolist(),
        enclosing=rings,
        outside=outside,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = run()
    with args.output.open('x') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
