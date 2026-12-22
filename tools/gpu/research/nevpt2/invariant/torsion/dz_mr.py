"""All-electron, reflection-resolved MR-CISD controls on the existing ethylene cut."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy.sparse.csgraph import connected_components
import pyblock2
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
from pyscf import scf, mcscf, fci, cc, ao2mo, lib, gto
from pyscf.tools import fcidump
from expansion import reconstruct, require

ROOT = Path(__file__).resolve().parent / 'ccpvdz'
METHODS = dict(c='cubic', s='second', x='xms')
CENTERS = json.loads((ROOT / 'line43.json').read_text())['methods']
ANGLES = {'a': 81.0, 'b': 84.0, 'm': 86.0, **{k: CENTERS[m]['theta_deg'] for k, m in METHODS.items()}}


def archive(root, q):
    folder = root / '43-path' / f'{q:.12f}_+0.000000000000'
    job = json.loads((folder / 'reference.json').read_text())['bagel']
    d, e, _ = reconstruct(folder, job[2], expected_mos=48)
    h, g = d['h'], d['eri']
    # These archived MOs already transform by irreps. Identify the two connected
    # blocks, then check all four-index selection rules before symmetrizing.
    n, p = connected_components(abs(h) > 1.0e-6)
    require(n == 2 and np.array_equal(np.bincount(p), [33, 15]), 'expected mirror-adapted orbitals')
    cross = p[:, None] ^ p
    forbidden = (cross[:, :, None, None] ^ cross) != 0
    leak = [np.linalg.norm(h[cross != 0]), np.linalg.norm(g[forbidden])]
    require(max(leak) < 1.0e-8, 'unexpected inter-irrep mixing')
    h[cross != 0] = 0.0
    g[forbidden] = 0.0
    occ = fci.cistring.gen_occslst(range(6, 9), 2)
    parity = p[occ].sum(axis=1) % 2
    odd = (parity[:, None] ^ parity).ravel()
    weight = odd @ (d['ci'] ** 2)
    require(
        np.max(abs(weight - np.rint(weight))) < 1.0e-10 and abs(weight[0] - weight[1]) > 0.99, 'root identity'
    )
    refs = [e[np.flatnonzero(np.rint(weight) == i)[0]] for i in [0, 1]]
    return (
        (h, g, d['enuc'], p),
        job[0]['geometry'],
        dict(discarded_integral_norms_Eh=leak, cas_odd_weights=weight, cas_by_parity_Eh=refs),
    )


def mean_field(atoms, ints, spin=0):
    # Use the orthonormal BAGEL MOs as a working AO basis in PySCF. No refit.
    h, g, e, p = ints
    mol = gto.M(
        atom=[(a['atom'], a['xyz']) for a in atoms], basis='cc-pvdz', symmetry='Cs', spin=spin, verbose=0
    )
    require(mol.nao == 48 and mol.nelectron == 16 and mol.irrep_id == [0, 1], 'bad symmetry')
    mol.incore_anyway = True
    mol.symm_orb = [np.eye(48)[:, p == i] for i in [0, 1]]
    mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf.get_hcore = lambda *args: h
    mf.get_ovlp = lambda *args: np.eye(48)
    mf.energy_nuc = lambda *args: e
    mf._eri = ao2mo.restore(8, g, 48)
    return mf


def optimize(atoms, ints, irrep):
    h, g, e, p = ints
    mf = mean_field(atoms, ints)
    mf.mo_coeff = lib.tag_array(np.eye(48), orbsym=p)
    mf.mo_occ = np.r_[[2.0] * 8, [0.0] * 40]
    mf.mo_energy = mf.get_fock().diagonal()
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver = fci.direct_spin0_symm.FCI(mf.mol)
    mc.fcisolver.wfnsym = irrep
    mc.conv_tol = 1.0e-11
    mc.conv_tol_grad = 2.0e-6
    mc.max_cycle_macro = 100
    # In the common CAS(4,3) expansion the dominant open-shell CSF has
    # orbitals 7 and 9 singly occupied and orbital 8 doubly occupied.
    mc.kernel(mf.mo_coeff[:, [0, 1, 2, 3, 4, 5, 7, 6] + list(range(8, 48))])
    u = mc.mo_coeff
    sy = u.orbsym
    require(
        mc.converged
        and np.linalg.norm(u.T @ u - np.eye(48)) < 1.0e-12
        and np.linalg.norm(u[p[:, None] != sy]) < 1.0e-12,
        'state-specific orbitals',
    )
    odd = ((sy[7:9, None] ^ sy[7:9]) * (mc.ci**2)).sum()
    ss = mc.fcisolver.spin_square(mc.ci, 2, mc.nelecas)[0]
    require(abs(odd - irrep) < 1.0e-10 and abs(ss) < 1.0e-10, 'state-specific spin or parity')
    return (u.T @ h @ u, ao2mo.restore(1, ao2mo.incore.full(mf._eri, u), 48), e, sy), mc.e_tot


# Bond dimension, final Davidson threshold, sweep tolerance and optional cutoff.
SETTINGS = {
    600: ('1e-14', '5e-10', ''),
    1200: ('1e-16', '1e-10', 'cutoff 1e-18\n'),
    1800: ('1e-17', '1e-11', 'cutoff 1e-19\n'),
}


def config(ncore, irrep, spin, dim):
    threshold, tol, cutoff = SETTINGS[dim]
    return f"""orbitals FCIDUMP
nelec 16
spin {spin}
irrep {irrep+1}
sym cs
prefix ./scratch
memory 5 g
num_thrds 1
noreorder
mrcisd {ncore} {9-ncore} 39
big_site drt
schedule
0 100 1e-7 1e-5
2 {dim} 1e-11 1e-7
4 {dim} {threshold} 0.0
end
twodot
maxiter {42 if ncore==6 else 24}
sweep_tol {tol}
{cutoff}outputlevel 1
"""


def as_integrals(folder):
    d = fcidump.read(str(folder / 'FCIDUMP'), verbose=False)
    return d['H1'], d['H2'], d['ECORE'], np.array(d['ORBSYM']) - 1


def solve(folder, ints, ncore, irrep, spin=0, dim=600):
    folder.mkdir(parents=True)
    h, g, e, p = ints
    fcidump.from_integrals(str(folder / 'FCIDUMP'), h, g, 48, 16, e, tol=1.0e-14, orbsym=list(p + 1))
    settings = config(ncore, irrep, spin, dim)
    (folder / 'run.in').write_text(settings)
    driver = Path(pyblock2.__file__).parent / 'driver/block2main'
    with folder.with_suffix('.log').open('x') as log:
        subprocess.run(
            [sys.executable, '-uB', driver, 'run.in'],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def coupled_cluster(atoms, folder, irrep):
    """Use CCSD(T) only for the even singlet and for the odd high-spin auxiliary state."""
    mf = mean_field(atoms, as_integrals(folder), irrep * 2)
    eye = np.eye(48)
    if not irrep:
        mf.irrep_nelec = {"A'": 14, 'A"': 2}
        dm = 2 * eye[:, :8] @ eye[:, :8].T
    else:
        mf.irrep_nelec = {"A'": (7, 6), 'A"': (2, 1)}
        dm = np.stack([eye[:, :n] @ eye[:, :n].T for n in [9, 7]])
    mf.conv_tol = 1.0e-12
    mf.kernel(dm0=dm)
    require(mf.converged, 'HF')
    corr = cc.CCSD(mf)
    corr.conv_tol = 1.0e-10
    corr.conv_tol_normt = 1.0e-8
    corr.max_cycle = 150
    _, a, b = corr.kernel()
    require(corr.converged, 'CCSD')
    et = corr.ccsd_t()
    return dict(
        irrep=irrep,
        spin=irrep,
        s2=mf.spin_square()[0],
        e_hf=mf.e_tot,
        ccsd=corr.e_tot,
        triples=et,
        total=corr.e_tot + et,
        t1=np.sqrt(sum(np.linalg.norm(aa) ** 2 for aa in a)) / 4,
        t2max=np.max([np.max(abs(m)) for m in b]),
    )


def cas_projection(folder, ncore):
    """Norm with and without projectors at the two ends of the spin-adapted chain."""
    driver = DMRGDriver(
        scratch=str(folder / 'scratch'), stack_mem=2 * 2**30, n_threads=1, symm_type=SymmetryTypes.SU2
    )
    ket = driver.load_mps('KET')
    # A completed two-site sweep saves a split end tensor. Read the split
    # representation in memory without moving the center or rewriting files.
    require(ket.canonical_form in ('L' * (ket.n_sites - 1) + 'S', 'C' + 'R' * (ket.n_sites - 1)), 'MPS end')
    ket.dot = 1
    ket.center = ket.n_sites - 1 if ket.canonical_form[-1] == 'S' else 0
    m = MPSTools.from_block2(ket)

    def norm(project):
        env = {}
        for block in m.tensors[0].blocks:
            left, right = block.q_labels
            if project and left.n != 2 * ncore:
                continue
            env[right] = block.reduced.T @ block.reduced
        for tensor in m.tensors[1:-1]:
            new = {}
            for block in tensor.blocks:
                left, _, right = block.q_labels
                if left in env:
                    new[right] = new.get(right, 0) + np.einsum(
                        'lpr,lm,mps->rs', block.reduced, env[left], block.reduced, optimize=True
                    )
            env = new
        value = 0.0
        for block in m.tensors[-1].blocks:
            left, right = block.q_labels
            if project and right.n:
                continue
            if left in env:
                value += np.sum((env[left] @ block.reduced) * block.reduced)
        return value

    n, w = norm(False), norm(True)
    driver.finalize()
    require(abs(n - 1.0) < 1.0e-12 and 0 < w <= 1.0, 'MPS norm')
    return dict(total_weight=n, cas_weight=w)


def check_dump(folder, ints):
    h, g, e, p = ints
    h2, packed, e2, p2 = as_integrals(folder)
    errs = [abs(e - e2), np.linalg.norm(h - h2), np.linalg.norm(g - ao2mo.restore(1, packed, 48))]
    require(
        np.array_equal(p2, p)
        and all(v <= 1.0e-12 * max(1.0, np.linalg.norm(op)) for v, op in zip(errs, [e, h, g])),
        'different integrals',
    )
    return errs


def record(folder, ncore, irrep, spin=0, dim=600):
    job = config(ncore, irrep, spin, dim)
    require((folder / 'run.in').read_text() == job, 'different CI settings')
    text = folder.with_suffix('.log').read_text()
    require(re.search(rf'^MPS = .*< N=16 S={spin//2} PG={irrep} >', text, re.M), 'wrong spin or symmetry')
    require('ATTENTION' not in text and 'DMRG-MRCISD Energy =' in text, 'unfinished CI calculation')

    def load(name):
        return np.load(folder / 'scratch' / (name + '.npy')).ravel()

    e = load('sweep_energies')
    b = load('bond_dims')
    w = load('discarded_weights')
    last = float(text.split('DMRG-MRCISD Energy =')[-1].split()[0])
    require(
        len(e) == len(w) == len(b)
        and np.isfinite(e).all()
        and b[-1] == dim
        and abs(e[-1] - last) < 1.0e-11
        and abs(e[-1] - e[-2]) < float(SETTINGS[dim][1]),
        'bad CI convergence',
    )
    elapsed = float(re.findall(r'Time elapsed =\s+(\S+)', text)[-1])
    result = dict(energies_Eh=e, bond_dims=b, discarded_weights=w, elapsed_s=elapsed, irrep=irrep, spin=spin)
    if spin == 0:
        result.update(cas_projection(folder, ncore))
    return result


def save(path, obj):
    with path.open('x') as f:
        print(json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()), file=f)


def point(archive_root, work, key, mode):
    q = ANGLES[key]
    ints, atoms, meta = archive(archive_root, q)
    out = dict(theta_deg=q, **meta)
    for i in [0, 1]:
        for prefix, ncore in [('h', 6), ('u', 7)]:
            folder = work / f'{prefix}{key}{i}'
            repeats = []
            if key in METHODS:
                repeats.append(('tight', work / ('k' + folder.name), 1200))
                if prefix == 'h':
                    repeats.append(('larger', work / ('j' + folder.name), 1800))
            if prefix == 'u':
                data, ref = optimize(atoms, ints, i)
            else:
                data, ref = ints, meta['cas_by_parity_Eh'][i]
            if mode == 'run':
                solve(folder, data, ncore, i)
                if prefix == 'u':
                    save(folder / 'cc.json', coupled_cluster(atoms, folder, i))
                    if i == 1:
                        solve(work / ('t' + key), data, ncore, i, spin=2)
                for _, more, dim in repeats:
                    solve(more, data, ncore, i, dim=dim)
                continue
            entry = record(folder, ncore, i)
            entry['FCIDUMP_difference'] = check_dump(folder, data)
            entry['cas_Eh'] = ref
            for label, more, dim in repeats:
                check_dump(more, data)
                entry[label] = record(more, ncore, i, dim=dim)
            if prefix == 'u':
                ccdata = json.loads((folder / 'cc.json').read_text())
                ccdata.pop('seconds', None)
                require(
                    ccdata['spin'] == i
                    and abs(ccdata['total'] - ccdata['ccsd'] - ccdata['triples']) < 1.0e-12,
                    'CC result',
                )
                entry['cc'] = ccdata
                if i == 1:
                    trip = work / ('t' + key)
                    check_dump(trip, data)
                    out['triplet'] = record(trip, ncore, i, spin=2)
            out.setdefault('common' if ncore == 6 else 'relaxed', []).append(entry)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archives', type=Path, help='work directory of dz_crossings.py for model 43')
    p.add_argument('work', type=Path)
    p.add_argument('--run', choices=tuple(ANGLES), help='compute one geometry and retain all solver files')
    p.add_argument('--collect', type=Path, help='validate completed calculations and write JSON')
    a = p.parse_args()
    if bool(a.run) == bool(a.collect):
        p.error('choose one of --run or --collect')
    a.work.mkdir(exist_ok=True, parents=True)
    if a.run:
        point(a.archives, a.work, a.run, 'run')
    else:
        records = [point(a.archives, a.work, k, 'read') for k in sorted(ANGLES, key=ANGLES.get)]
        save(a.collect, dict(block2=version('block2'), pyscf=version('pyscf'), points=records))
