"""Post hoc enlargement of the torsion reference to three singlets in CAS(4,3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as ref
from reference import c, np, require


def reconstruct(folder, cas, *, expected_mos=14):
    """Keep the four-electron occupation, six singlets and absolute integral check of this scan."""
    require((cas['nclosed'], cas['nact'], cas['nstate']) == (6, 3, 3), 'expected SA3 CAS(4,3)')
    data, archived, tests, spectrum = c.cas_spectrum(
        folder, cas, pairs=2, expected_mos=expected_mos, spin_tol=1.0e-10
    )
    require(data['ci'].shape == (9, 3) and len(spectrum) == 6, 'CAS(4,3) singlets')
    require(tests['max_integral_symmetry_error_Eh'] < 1.0e-12, 'integral permutation error')
    tests.pop('transform_s')
    tests['cas_singlets_Eh'] = spectrum
    return data, archived, tests


def compare_basis(smaller, folder, data):
    c.read_log(folder, 'overlap')
    u = np.fromfile(folder / 'cross.bin').reshape(14, 14, order='F')
    with np.load(smaller / 'input.npz') as x:
        rotated = np.einsum('ijkl,ia,jb,kc,ld->abcd', x['eri'], u, u, u, u, optimize=True)
        errors = dict(
            orthogonality=np.linalg.norm(u.T @ u - np.eye(14)),
            enuc_Eh=abs(float(x['enuc']) - data['enuc']),
            h_Eh=np.linalg.norm(u.T @ x['h'] @ u - data['h']),
            eri_Eh=np.linalg.norm(rotated - data['eri']),
        )
    require(max(errors.values()) < 1.0e-10, 'different molecular Hamiltonian')
    return u, errors


if __name__ == '__main__':
    models = (ref.Model('bigger', 6, 3, reconstruct), ref.Model('larger', 6, 4, c.reconstruct))
    ref.run(models, compare_basis)
