"""Count sparse external products by spin occupancy. No large matrices are built."""
from itertools import product
import json
from math import comb, prod
from pathlib import Path
import sys


def count(o, a, v, occ):
    """Each row is a spectator determinant after removing one or two electrons."""
    products = removable = incidence = 0
    for removed in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
        groups = []
        for spin, d in enumerate(removed):
            options = []
            for holes, particles in product(range(min(o, 2+d)+1), range(min(2, v)+1)):
                active = occ[spin] + holes - particles - d
                if not 0 <= active <= a:
                    continue
                mult = comb(o, holes)*comb(v, particles)*comb(a, active)
                for core in range(min(holes, d)+1):
                    for virt in range(min(v-particles, d-core)+1):
                        act = d-core-virt
                        width = comb(holes, core)*comb(v-particles, virt)*comb(a-active, act)
                        if width:
                            options.append(((holes, particles, mult), holes-core, particles+virt, act, width))
            groups.append(options)
        rows = {}
        for left, right in product(*groups):
            key = (left[0], right[0])
            h, p = left[1]+right[1], left[2]+right[2]
            # A two-electron excitation can replace at most two spin
            # orbitals in total, conserving alpha and beta separately.
            if max(left[1:3])+max(right[1:3]) > 2 or h+p == 0:
                continue
            pair = h == p == 2
            width = left[-1]*right[-1]
            entry = rows.setdefault(key, [0, 0])
            entry[0] += width
            if pair and not (left[3] or right[3]):
                entry[1] += width
        for key, (total, ext) in rows.items():
            multiplicity = prod(x[2] for x in key)
            incidence += multiplicity*total
            products += multiplicity*total**2
            removable += multiplicity*ext**2
    ne = 2*o + sum(occ)
    det, rem = divmod(incidence, ne + comb(ne, 2))
    if rem:
        raise ValueError('incomplete annihilator count')
    return dict(external=det, incidence=incidence, products_per_root=products,
                external_22_per_root=removable, remaining_per_root=products-removable)


def verify_scalar(folder, library):
    """Numerical check using the STO-3G archive from measure.py and the existing integral probe."""
    base = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(base), str(base / 'torsion')]
    from compare_ci import expansion, np
    from cubic import Cubic
    from cubic.interaction import integrals
    from verify import compare, require, state_check

    job = json.loads((folder/'reference.json').read_text())
    data, _, _ = expansion.reconstruct(folder, job['bagel'][2])
    model = Cubic(data, sparse_library=library)
    ref = model._ref
    p = count(ref.p, ref.a, ref.n-ref.o, ref.occ)
    require(p['products_per_root'] == model.plan.sparse.products and p['external'] == len(model.x),
            'mismatch with sparse implementation')
    c, h, g = integrals(ref)
    h[ref.sl, :] = h[:, ref.sl] = 0.
    for axis in range(4):
        g.swapaxes(0, axis)[ref.sl] = 0.
    x = np.zeros_like(model.x)
    pair_rows = sum(len(q.x)*len(ref.c) for q in ref.pairs)
    x[-pair_rows:] = model.x[-pair_rows:]
    term = x.T @ model.plan.apply(x, (c, h, g))
    scalar = float(np.trace(term)/ref.m)
    require(abs(scalar) > 1.e-8, 'empty control')
    result = compare(term, scalar*np.eye(ref.m))
    # In this frame the full third-order matrix is ref.heff.
    restored = np.linalg.eigvalsh(ref.heff-term) + scalar
    return dict(scalar_Eh=scalar, matrix=result, restored=state_check(restored, model.energies))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    known = json.loads((root/'torsion/sparse.json').read_text())['models']
    for k, (o, a, n) in {'22': (7, 2, 1), '43': (6, 3, 2), '44': (6, 4, 2)}.items():
        control = count(o, a, 14-o-a, (n, n))
        if (control['products_per_root'] != known[k]['sparse_products'] or
                control['external'] != known[k]['external_determinants']):
            raise ValueError(k)
    results = {str(n): count(6, 3, n-9, (2, 2)) for n in (14, 26, 48, 82, 116)}
    if len(sys.argv) == 3:
        results['sto3g_test'] = verify_scalar(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(results, indent=2, allow_nan=False))
