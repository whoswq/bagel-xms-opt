"""Exact winding and perturbation bounds for polygonal ethylene gap vectors."""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
from math import isqrt
from pathlib import Path


# Evaluate all geometric predicates exactly on the saved binary64 coordinates.
DIGITS = 20


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def diff(a, b):
    return (a[0]-b[0], a[1]-b[1])


def segment_sq(a, b):
    """Squared distance to the closed chord, including coincident endpoints."""
    v = diff(b, a)
    den, num = dot(v, v), -dot(a, v)
    if num <= 0:
        return dot(a, a)
    if num >= den:
        return dot(b, b)
    return dot(a, a) - num*num/den


def floor_root(x):
    return isqrt((x.numerator*10**(2*DIGITS)) // x.denominator)


def ceil_root(x):
    k = floor_root(x)
    return k + (k*k*x.denominator < x.numerator*10**(2*DIGITS))


def fixed(n):
    return format(Decimal(n).scaleb(-DIGITS), 'f')


def polygon(points):
    if len(points) < 3 or any(len(p) != 2 for p in points):
        raise ValueError('expected 2D vertices on a closed loop')
    return [tuple(Fraction(float(y)) for y in p) for p in points]


def analyze(reference, trial):
    """Winding of trial and an edgewise sufficient homotopy test relative to reference."""
    p, q = polygon(reference), polygon(trial)
    if len(p) != len(q):
        raise ValueError('different sampling grids')
    errors = [dot(d, d) for d in map(diff, p, q)]
    failed, margins, distances = [], [], []
    winding = 0
    for i, a in enumerate(q):
        j = (i+1) % len(p)
        b = q[j]
        distances.append(segment_sq(a, b))
        # Half-open crossings of the ray x>0, y=0. Horizontal edges contribute zero.
        cross = a[0]*b[1]-a[1]*b[0]
        if a[1] <= 0 < b[1] and cross > 0:
            winding += 1
        elif b[1] <= 0 < a[1] and cross < 0:
            winding -= 1
        d2 = segment_sq(p[i], p[j])
        err2 = max(errors[i], errors[j])
        if d2 <= err2:
            failed.append(i)
        margins.append(floor_root(d2)-ceil_root(err2))
    dmin = min(distances)
    return dict(signed_winding=winding if dmin else None,
                min_vertex_norm_lower_Eh=fixed(floor_root(min(dot(a, a) for a in q))),
                min_chord_norm_lower_Eh=fixed(floor_root(dmin)),
                max_vertex_shift_upper_Eh=fixed(ceil_root(max(errors))),
                min_margin_lower_Eh=fixed(min(margins)),
                limiting_edge=margins.index(min(margins)), failed_edges=failed,
                certified=not failed)


def verify(report):
    """Recompute certificates from the serialized vertices without running PySCF."""
    cases = report['cases']
    base = cases['shared']['F_Eh']
    expected = analyze(base, base)['signed_winding']
    for name, case in cases.items():
        if len(case['F_Eh']) != report['n']:
            raise ValueError(f'{name}: missing vertices')
        fresh = analyze(base, case['F_Eh'])
        if fresh != case['polygon']:
            raise ValueError(f'{name}: inconsistent polygon data')
        if fresh['certified'] and fresh['signed_winding'] != expected:
            raise ValueError(f'{name}: winding disagrees with homotopy')


def run():
    import numpy as np
    import twist as t

    settings = {
        'shared': ('shared', t.S, t.ETA),
        'full': ('full', t.S, None),
        's25': ('shared', 25., t.ETA),
        's400': ('shared', 400., t.ETA),
        'eta1e-5': ('shared', t.S, 1.e-5),
        'eta1e-3': ('shared', t.S, 1.e-3),
        'eta0.1': ('shared', t.S, .1),
        's1': ('shared', 1., t.ETA),
        'casscf': ('casscf', None, None),
    }
    template = json.loads(Path(__file__).with_name('cpu32.json').read_text())
    xy = np.array(template['centers']['shared']['delta_rad'])
    radius, n = template['inner_radius_rad'], template['n']
    gradients, retries = [], []

    def compute(q):
        mc = t.casscf(t.geometry(q))
        if mc.reseeded:
            retries.append(q.tolist())
        gradients.append(np.linalg.norm(mc.get_grad()))
        t.require(gradients[-1] < 1.e-6, 'CASSCF gradient')
        data = t.dyall.cas_input(mc)
        cas = t.Frame(mc.mol, mc.mo_coeff[:, :9].copy(), np.asarray(mc.e_states), np.array(mc.ci))
        frames = {'casscf': cas}
        for name, (method, s, eta) in settings.items():
            if method == 'casscf':
                continue
            r = t.solve(data, method, s, eta if eta is not None else t.ETA)
            v, e, h = r['vectors'], r['energies'], r['heff']
            t.require(np.linalg.norm(r['h0']-np.diag(cas.e)) < 1.e-9, 'wrong model roots')
            t.require(np.linalg.norm(h@v-v*e) < 1.e-12 and
                      np.linalg.norm(v.T@v-np.eye(3)) < 1.e-12, 'invalid eigenvectors')
            frames[name] = t.Frame(cas.mol, cas.mo, e, np.einsum('ji,jab->iab', v, cas.ci))
        t.require(min(f.e[2]-f.e[1] for f in frames.values()) > .05, 'S2 intrudes')
        return frames

    centers = compute(xy)
    ref, cas = centers['shared'], centers['casscf']
    t.require(ref.gap < 1.e-9 and cas.gap > .01, 'invalid center')
    # Fix relative signs using a nonzero transition coordinate in the nondegenerate
    # CASSCF pair. Align the degenerate shared pair to it by one polar factor.
    active = cas.mo[:, 7:9]
    dm = t.fci.direct_spin1.trans_rdm1(cas.ci[0], cas.ci[1], 2, (1, 1))
    z = cas.mol.intor_symmetric('int1e_r', comp=3)[2]
    moment = np.sum(dm*(active.T @ z @ active))
    t.require(abs(moment) > 1.e-4, 'ambiguous orientation of the common frame')
    u, sv, vh = np.linalg.svd(t.overlap(cas, ref, crosscheck=True)[:2, :2])
    t.require(sv[-1] > .9, 'poor center overlap')
    align = np.diag([1., np.sign(moment)]) @ u @ vh
    ci = ref.ci.copy()
    ci[:2] = np.einsum('ij,jab->iab', align, ci[:2])
    anchor = t.Frame(ref.mol, ref.mo, ref.e, ci)

    theta = np.arange(n)*2*np.pi/n
    paths = [compute(q) for q in xy + radius*np.stack([np.cos(theta), np.sin(theta)], axis=1)]
    cases = {}
    for name, (method, s, eta) in settings.items():
        path = [p[name] for p in paths]
        vectors, singular = zip(*(t.transport(anchor, f) for f in path))
        links = np.array([t.overlap(path[i-1], f).diagonal() for i, f in enumerate(path)])
        gaps = np.array([f.gap for f in path])
        t.require(max(abs(np.linalg.norm(vectors, axis=1)-gaps)) < 1.e-12, 'gap projection')
        t.require(abs(links).min() > .9 and min(gaps) > 1.e-6, 'under-resolved loop')
        cases[name] = dict(method=method, s=s, eta=eta, F_Eh=np.asarray(vectors).tolist(),
                           center_gap_Eh=centers[name].gap, min_vertex_gap_Eh=min(gaps),
                           min_S2_S1_gap_Eh=min(f.e[2]-f.e[1] for f in path),
                           min_center_overlap=min(singular), min_abs_link=abs(links).min(),
                           berry_signs=np.prod(np.sign(links), axis=0).astype(int).tolist())
    for row in cases.values():
        row['polygon'] = analyze(cases['shared']['F_Eh'], row['F_Eh'])
    deviation = max(abs(np.linalg.norm(cases['shared']['F_Eh'], axis=1) -
                        template['centers']['shared']['inner']['gaps_Eh']))
    t.require(deviation < 1.e-9, 'reference loop disagrees with cpu32.json')
    return dict(n=n, center_rad=xy.tolist(), radius_rad=radius, device='cpu',
                reference='shared', orientation='positive CASSCF 0-1 transition z',
                abs_transition_z_bohr=abs(moment), max_gap_error_vs_cpu32_Eh=deviation,
                max_orbital_gradient=max(gradients), reseeded_rad=retries, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path, help='check the stored polygon certificates only')
    args = parser.parse_args()
    if args.verify:
        payload = json.loads(args.verify.read_text())
        verify(payload)
        print('Verified', len(payload['cases']), 'polygon records, including failed edges')
    else:
        text = json.dumps(run(), indent=2, allow_nan=False)
        verify(json.loads(text))
        print(text)
