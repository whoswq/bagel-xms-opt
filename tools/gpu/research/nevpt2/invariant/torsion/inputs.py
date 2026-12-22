"""Read STO-3G orbital prints and pack inputs for the ethene post-CASSCF tests.

The standalone packer needs only the standard library. Orbital diagnostics
use the integral and orbital files together and keep the BAGEL MO order.
"""
import argparse
from pathlib import Path
import tarfile


def read_molden(folder):
    """Read the 14 BAGEL ethene STO-3G columns, validating every AO row."""
    import numpy as np

    columns = []
    for block in (folder / 'mo.molden').read_text().split(' Ene=')[1:]:
        rows = [line.split() for line in block.splitlines()[3:] if line.strip()]
        if [int(i) for i, _ in rows] != list(range(1, 15)):
            raise ValueError('unexpected Molden AO order')
        columns.append([float(x) for _, x in rows])
    mo = np.asarray(columns).T
    if mo.shape != (14, 14) or not np.isfinite(mo).all():
        raise ValueError('invalid STO-3G orbital print')
    return mo


def verified_basis(folder, atoms, h):
    """Recompute the AO metric and bare one-electron Hamiltonian using BAGEL units."""
    import numpy as np
    from pyscf import gto

    xyz = [(atom['atom'], np.asarray(atom['xyz']) / 0.52917721067) for atom in atoms]
    mol = gto.M(atom=xyz, basis='sto-3g', unit='Bohr', verbose=0)
    mo = read_molden(folder)
    s = mol.intor_symmetric('int1e_ovlp')
    core = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
    ds = np.linalg.norm(mo.T @ s @ mo - np.eye(14))
    dh = np.linalg.norm(mo.T @ core @ mo - h)
    if not (ds < 1.0e-11 and dh < 1.0e-10):
        raise ValueError('different geometry or MO convention')
    tests = dict(molden_orthogonality=ds, molden_hcore_Eh=dh)
    return tests, (mol, s, mo)


def paths(base):
    for angle in range(0, 91, 15):
        for case in ('refs', 'bigger', 'larger'):
            p = base / case / f'{angle:03d}'
            yield p / 'input.npz'
            yield p / 'reference.json'
            if case == 'refs':
                yield p / 'mo.molden'
            else:
                yield p / 'cross.bin'
    yield base / 'tilt/control.json'
    yield base / 'tilt/refs/090/input.npz'
    yield base / 'tilt/refs/090/reference.json'


def pack(base, dest):
    members = list(paths(base))
    with tarfile.open(dest, 'x:gz', dereference=True) as archive:
        for p in members:
            info = archive.gettarinfo(str(p), arcname=str(p.relative_to(base)))
            if not info.isfile():
                raise ValueError(p)
            info.uid = info.gid = info.mtime = 0
            info.mode = 0o644
            info.uname = info.gname = ''
            with p.open('rb') as f:
                archive.addfile(info, f)
    with tarfile.open(dest, 'r:gz') as archive:
        if len(archive.getmembers()) != len(members):
            raise ValueError('incomplete input set')
        for p in members:
            if archive.extractfile(str(p.relative_to(base))).read() != p.read_bytes():
                raise ValueError(p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    pack(a.base, a.out)
