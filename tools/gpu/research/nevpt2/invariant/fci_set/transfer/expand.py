"""Post hoc LiH2+ test: add a third singlet and the next active orbital together."""
import argparse
import json
from pathlib import Path
import re

from links import vectors, state_link
from scan import prep, solve, np, require, save, S, ORDERS, SHIFT
from prepare import fci
from verify_roots import lanczos


def read_energies(text):
    require('SS-SR internal contraction' in text and 'XMS-CASPT2 rotation matrix' in text
            and 'AUTO_CODEGEN_V2 active: CASPT2_sourceq' in text and 'freezing ' not in text,
            'unexpected XMS setup')
    rhf = re.search(r'RHF_RESULT energy=(\S+) residual=(\S+)', text)
    require(rhf and 0 <= float(rhf[2]) <= 1.e-11 and 'SCF iteration converged.' in text,
            'RHF failure')
    left, right = text.split('Second-order optimization converged.')
    dec = r'^\s*(\d+) +([012]) +(\* +)?(-?[0-9.]+) +([0-9.eE+-]+)'
    orbital = [row for row in re.findall(dec, left, re.M) if row[1] == '0'][-1]
    final = re.findall(dec, right.split('METHOD: CASSCF')[0], re.M)[-3:]
    states = ['0', '1', '2']
    require(0 <= float(orbital[-1]) <= 1.e-10 and [r[1] for r in final] == states
            and all(r[2] and 0 <= float(r[-1]) <= 1.e-11 for r in final), 'CAS failure')
    # The 2-root export probe cannot read an SA3 archive. Check the reconstructed
    # spectrum against the eigenvalues of the printed XMS reference matrix.
    rows = text.split('++ Reference energies in XMS basis ++')[1].strip().splitlines()[1:4]
    ref = np.array([r.split()[1:] for r in rows], dtype=float)
    require(ref.shape == (3, 3) and np.allclose(ref, ref.T, atol=1.e-10, rtol=0), 'bad CAS matrix')
    pt = re.findall(r'^CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)', text, re.M)
    steps = re.findall(r'^CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=1 gpu_steps=0',
                       text, re.M)
    require([i for i, _ in pt] == states == [i for i, _, _ in steps] and
            all(0 < int(j) <= 200 and 0 <= float(r) < 1.e-10 for i, j, r in steps), 'XMS failure')
    energies = [float(e) for _, e in pt]
    require(min(np.diff(energies)) > 0, 'bad root order')
    return dict(rhf_Eh=float(rhf[1]), rhf_residual=float(rhf[2]), orbital_residual=float(orbital[-1]),
                ci_residuals=[float(r[-1]) for r in final], cas_xms_basis_Eh=ref.tolist(),
                xms=dict(energies_Eh=energies, iterations=[int(j) for _, j, _ in steps],
                         residuals=[float(r) for _, _, r in steps]))


def enlarged_input(folder, old, build, result):
    matrices = []
    for label, a, b in [('forward', old, folder), ('reverse', folder, old)]:
        log, _ = prep.execute(folder, label, build / 'overlap', a / 'ref', b / 'ref')
        require(list(map(int, prep.field(log, 'MO_OVERLAP'))) == [13, 13], 'expected 13 MOs')
        matrices.append(np.fromfile(folder / 'cross.bin').reshape(13, 13, order='F'))
    u = matrices[0]
    result['transpose_error'] = float(np.linalg.norm(u - matrices[1].T))
    result['rotation_error'] = float(np.linalg.norm(u.T @ u - np.eye(13)))
    require(max(result['transpose_error'], result['rotation_error']) < np.sqrt(13)*1.e-12,
            'not the same complete one-particle space')
    with np.load(old / 'input.npz') as z:
        h = u.T @ z['h'] @ u
        eri = z['eri']
        for _ in range(4):
            eri = np.tensordot(eri, u, axes=(0, 0))
        nuc = float(z['enuc'])
    sl = slice(1, 4)
    f = h + 2 * eri[:, :, 0, 0] - eri[:, 0, 0, :]
    ecore = nuc + h[0, 0] + f[0, 0]
    solver = fci.direct_spin0.FCISolver()
    e, roots = solver.kernel(f[sl, sl], eri[sl, sl, sl, sl], 3, (1, 1), nroots=3, ecore=ecore)
    require(np.all(solver.converged) and len(roots) == 3 and
            max(abs(fci.spin_op.spin_square0(x, 3, (1, 1))[0]) for x in roots) < 1.e-10,
            'non-singlet CAS')
    result['cas_Eh'] = e.tolist()
    diff = e - np.linalg.eigvalsh(result['cas_xms_basis_Eh'])
    result['cas_max_check_Eh'] = float(max(max(abs(diff)), np.ptp(diff)))
    require(result['cas_max_check_Eh'] < 1.e-9, 'CAS archive reconstruction')
    ci = np.column_stack([x.ravel() for x in roots])
    return u, dict(h=h, eri=eri, enuc=nuc, nclosed=1, nact=3, nelec=(1, 1), ci=ci)


def recheck(data, result):
    # Cross-check the old/new determinant overlap against a fresh FCI calculation
    # in the enlarged reference's MO basis. Compare squared entries to remove signs.
    report, e, vec = lanczos(data)
    error = e - result['fci_Eh']
    delta = float(max(max(abs(error)), np.ptp(error)))
    require(delta < 1.e-9, 'FCI spectrum changed across MO frames')
    singlets = [w for w, spin in zip(report['energies_Eh'], report['spin_squared']) if abs(spin) < 1.e-9]
    require(len(singlets) >= 4, 'unresolved fourth singlet')
    addr = fci.cistring.strs2addr(13, 2, np.array([3, 5, 9], dtype=np.int64))
    m = fci.cistring.num_strings(13, 2)
    overlap = vec[(addr[:, None]*m + addr[None, :]).ravel()].T @ data['ci']
    direct, previous = overlap**2, result['squared_cas_overlaps']
    err = float(np.linalg.norm(direct - previous))
    require(err <= 1.e-12 * max(1., np.linalg.norm(direct), np.linalg.norm(previous)),
            'FCI/CAS overlaps inconsistent across MO frames')
    result.update(fci_fourth_gap_Eh=singlets[3] - singlets[2], fci_spectrum_error_Eh=delta,
                  overlap_matrix_error=err)


def point(row, cases, out, build):
    old, folder = cases / row['key'], out / row['key']
    folder.mkdir()
    job = row['job']
    job['bagel'][2].update(nact=3, nstate=3)
    job['bagel'].append(prep.xms_job(SHIFT)['smith'])
    save(folder / 'job.json', job)
    text, _ = prep.execute(folder, 'combined', build / 'BAGEL', 'job.json')
    result = dict(key=row['key'], length_A=row['length_A'], **read_energies(text))
    require(abs(result['rhf_Eh'] - row['reference']['rhf_Eh']) <= 1.e-9, 'RHF changed')
    u, data = enlarged_input(folder, old, build, result)
    np.savez(folder / 'input.npz', **data)
    # Explicitly occupy MO 0 with alpha and beta and one active MO per spin.
    addr = fci.cistring.strs2addr(13, 2, np.array([3, 5, 9], dtype=np.int64))
    roots = vectors(old, row)['fci']
    triple = np.zeros((3, *roots[0].shape))
    for target, ci in zip(triple, data['ci'].T):
        target[np.ix_(addr, addr)] = ci.reshape(3, 3)
    overlap = state_link(u, (2, 2), roots, triple)
    result['squared_cas_overlaps'] = (overlap**2).tolist()
    result['pair_weights'] = (np.linalg.svd(overlap[:2, :2], compute_uv=False)**2).tolist()
    result['triple_weights'] = (np.linalg.svd(overlap, compute_uv=False)**2).tolist()
    result['fci_Eh'] = row['fci_runs']['filtered' if 'filtered' in row['fci_runs'] else 'random']['energies_Eh']
    recheck(data, result)
    for key, order in ORDERS.items():
        result[key] = solve.run_model(data, order, S)
    print(row['key'], result['pair_weights'][-1], result['triple_weights'][-1], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.raw.read_text())['points']
    out = args.run.resolve(strict=True) / 'expanded'
    out.mkdir()
    results = [point(row, out.parent / 'cases', out, args.build.resolve(strict=True))
               for row in rows if row['species'] == 'LiH2plus']
    save(args.output, dict(cas=[2, 3], nstate=3, s=S, eta=1.e-6, shift_Eh=SHIFT, points=results))
