"""Re-evaluate an occupied space in PySCF order. No SCF steps or timing comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import df, gto, scf
from pyscf.ao2mo import _ao2mo
from scipy.linalg import eigh


def molecule(source, directory):
    spec = json.loads(source.read_text())['bagel'][0]
    assert spec['angstrom']
    atoms = [(a['atom'], np.asarray(a['xyz']) / (5.2917721067e-11 * 1.e10))
             for a in spec['geometry']]

    def basis(name):
        shells = json.loads((directory / (name + '.json')).read_text())
        return {el: [['spdfghi'.index(s['angular']), *map(list, zip(s['prim'], *s['cont'], strict=True))]
                     for s in shells[el]] for el in sorted({a[0] for a in atoms})}

    mol = gto.M(atom=atoms, unit='Bohr', basis=basis(spec['basis']), cart=False,
                symmetry=False, verbose=0)
    return mol, df.addons.make_auxmol(mol, basis(spec['df_basis']))


def occupied_pairs(mol, aux, c):
    """Contract before whitening so different metrics use identical raw integrals."""
    k = c.shape[1]
    y = np.empty((aux.nao, k*k))
    loc = aux.ao_loc_nr()
    for first in range(0, aux.nbas, 64):
        stop = min(aux.nbas, first+64)
        raw = df.incore.aux_e2(mol, aux, aosym='s2ij',
                               shls_slice=(0, mol.nbas, 0, mol.nbas, first, stop))
        _ao2mo.nr_e2(np.ascontiguousarray(raw.T), c, (0, k, 0, k),
                     aosym='s2', out=y[loc[first]:loc[stop]])
        del raw
    return y


def evaluate(w, v, pairs, k, e1, nuc):
    mask = w > 1.e-8
    x = (v[:, mask].T @ pairs) / np.sqrt(w[mask, None])
    trace = x.reshape(-1, k, k).trace(axis1=1, axis2=2)
    coul = 2*float(trace @ trace)
    exc = -float(x.ravel() @ x.ravel())
    return dict(rank=int(mask.sum()), near_cutoff=w[:4].tolist(), coul=coul, exc=exc,
                energy=nuc+e1+coul+exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('occupied', type=Path, help='NumPy matrix with one column per doubly occupied MO')
    parser.add_argument('--metric-dir', type=Path, help='optional GPU4PySCF j2c.npy, w.npy and v.npy')
    parser.add_argument('--basis-dir', type=Path, default=Path(__file__).resolve().parents[3]/'src/basis')
    args = parser.parse_args()
    mol, aux = molecule(args.input, args.basis_dir)
    c = np.load(args.occupied)
    k = mol.nelectron // 2
    if c.shape != (mol.nao, k) or not np.isfinite(c).all():
        raise ValueError('invalid occupied space')
    orth = float(np.linalg.norm(c.T @ mol.intor_symmetric('int1e_ovlp') @ c - np.eye(k)))
    if orth > 1.e-7:
        raise ValueError('orbitals not orthonormal in input AO basis')
    nuc = float(mol.energy_nuc())
    e1 = 2*float(np.trace(c.T @ scf.hf.get_hcore(mol) @ c))
    pairs = occupied_pairs(mol, aux, c)
    out = dict(occupied=args.occupied.name, orth_error=orth, e1=e1, nuclear=nuc)
    metric = aux.intor_symmetric('int2c2e')
    out['cpu'] = evaluate(*eigh(metric, driver='evd'), pairs, k, e1, nuc)
    if args.metric_dir:
        j, w, v = [np.load(args.metric_dir / (key + '.npy')) for key in ('j2c', 'w', 'v')]
        out['metric_max_abs_diff'] = float(np.max(np.abs(metric-j)))
        if out['metric_max_abs_diff'] > 1.e-7:
            raise ValueError('inconsistent auxiliary basis ordering')
        out['gpu_metric_cpu_evd'] = evaluate(*eigh(j, driver='evd'), pairs, k, e1, nuc)
        out['gpu_metric_gpu_evd'] = evaluate(w, v, pairs, k, e1, nuc)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
