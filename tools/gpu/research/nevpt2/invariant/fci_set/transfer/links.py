"""Neighboring active orbital, CAS and FCI overlaps, in the original lab frame."""
import argparse
import json
from pathlib import Path

from scan import prep, np, require, solve, save
from prepare import fci


def vectors(folder, row):
    """Embed a CAS pair and the first three full singlets in the same string ordering."""
    with np.load(folder / 'input.npz') as z:
        data = dict(z)
    trial = 'filtered' if 'filtered' in row['fci_runs'] else 'random'
    run, roots = solve.solve_ci(data, trial)
    err = np.subtract(run['energies_Eh'], row['fci_runs'][trial]['energies_Eh'])
    require(all(run['converged']) and max(run['residual_norms_Eh']) < 1.e-9 and
            max(map(abs, run['spin_squared'])) < 1.e-9 and max(np.max(abs(err)), np.ptp(err)) < 1.e-9,
            'FCI rerun failed')
    p, a, na = map(int, (data['nclosed'], data['nact'], data['nelec'][0]))
    n = len(data['h'])
    strings = fci.cistring.make_strings(range(a), na)
    addr = fci.cistring.strs2addr(n, p + na, (strings << p) | ((1 << p) - 1))
    cas = np.zeros((2, *roots[0].shape))
    for i, state in enumerate(data['ci'].T):
        cas[i][np.ix_(addr, addr)] = state.reshape(len(addr), len(addr))
    return dict(cas=cas, fci=roots)


def state_link(mo, electrons, left, right):
    # Determinants of the occupied minors include the displaced inactive orbitals.
    return np.array([[fci.addons.overlap(v, w, len(mo), electrons, s=mo) for w in right]
                     for v in left])


def run(build, cases, out, rows):
    out.mkdir()
    results = []
    previous = None
    for row in rows:
        folder = cases / row['key']
        curr = vectors(folder, row)
        if previous is not None and row['species'] == previous['species']:
            left = cases / previous['key']
            scratch = out / row['key']
            scratch.mkdir()
            ref = row['reference']
            n, p, a = ref['nmo'], ref['nclosed'], ref['nact']
            electrons = tuple(p + k for k in ref['nelec'])
            pair = []
            for label, i, j in [('forward', left, folder), ('reverse', folder, left)]:
                log, _ = prep.execute(scratch, label, build / 'overlap', i / 'ref', j / 'ref')
                require(list(map(int, prep.field(log, 'MO_OVERLAP'))) == [n, n], 'MO space changed')
                pair.append(np.fromfile(scratch / 'cross.bin').reshape(n, n, order='F'))
            mo = pair[0]
            err = np.linalg.norm(mo - pair[1].T)
            require(err <= 1.e-12 * max(1., np.linalg.norm(mo), np.linalg.norm(pair[1])),
                    'forward and reverse MO overlaps disagree')
            act = mo[p:p + a, p:p + a]
            result = dict(left=previous['key'], right=row['key'], transpose_error=float(err),
                          active_singular=np.linalg.svd(act, compute_uv=False).tolist())
            for name in ('cas', 'fci'):
                cross = state_link(mo, electrons, prev[name], curr[name])
                result[name] = dict(overlap=cross.tolist(),
                                    pair_singular=np.linalg.svd(cross[:2, :2], compute_uv=False).tolist())
            results.append(result)
        previous, prev = row, curr
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = args.run.resolve(strict=True)
    record = json.loads(args.raw.read_text())
    links = run(args.build.resolve(strict=True), root / 'cases', root / 'links', record['points'])
    save(args.output, links)
