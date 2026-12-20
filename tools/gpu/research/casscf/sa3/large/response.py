"""Apply the reduced singlet resolvent without storing every CI eigenvector."""
from time import monotonic
import numpy as np
import scipy.linalg as la
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from roots import SA3, Singlet


def response(ham, w, z, ops, targets=3):
    # Apply a shift within the averaged subspace and explicitly project
    # the right-hand sides onto the complementary CI subspace.
    avg = z[:,:targets]
    if la.norm(avg.T @ avg-np.eye(targets)) > 1.e-10 or w[targets]-w[targets-1] <= 1.e-8:
        raise ValueError('Invalid averaged CI subspace')
    shift = 1.+w[targets-1]-w[0]
    answer = 0.
    for i in range(targets):
        start = monotonic()
        b = np.stack([op @ avg[:,i] for op in ops]).T
        b -= avg @ (avg.T @ b)
        shifted = np.array(ham, dtype=float, order='F', copy=True)
        shifted[np.diag_indices_from(shifted)] -= w[i]
        shifted = la.blas.dsyrk(shift, avg, beta=1., c=shifted, lower=1, overwrite_c=1)
        # Positive pivots also check separation from lower roots in the complement.
        factor = la.cholesky(shifted, lower=True, overwrite_a=True, check_finite=False)
        y = la.solve_triangular(factor, b, lower=True, check_finite=False)
        answer += (2./targets) * (y.T @ y)
        cols = np.linspace(0, b.shape[1]-1, 9, dtype=int)
        sample = la.solve_triangular(factor, y[:,cols], lower=True, trans='T', check_finite=False)
        err = ham @ sample - w[i]*sample - b[:,cols]
        err += shift*avg @ (avg.T @ sample)
        defect = la.norm(err) / max(1.,la.norm(b[:,cols]))
        if not defect < 2.e-10:
            raise ValueError(f'Invalid reduced resolvent at root {i}, defect {defect}')
        print('CI response', i, 'residual', defect, 'seconds', monotonic()-start, flush=True)
        del shifted, factor, b, y
    return answer


class Large(SA3):
    def __init__(self, path, targets=3):
        if targets not in (2,3):
            raise ValueError('Expected two or three averaged roots')
        self.targets = targets
        super().__init__(path, orbitals=10, pairs=5)

    def densities(self, roots):
        if roots.shape != (self.n, self.targets):
            raise ValueError('Unexpected averaged CI state count')
        return Singlet.densities(self, roots * np.sqrt(2./self.targets))

    def solve(self, h, v, full=False):
        start = monotonic()
        ham = self.hamiltonian(h, v)
        sparse = csr_matrix(ham)
        # Request two external roots to check the boundary of the average.
        w, z = eigsh(sparse, k=5, which='SA', ncv=36, tol=2.e-14,
                     v0=np.random.default_rng(8811).standard_normal(self.n))
        residual = la.norm(sparse @ z-z*w,axis=0)
        if max(residual)>1.e-10 or w[self.targets]-w[self.targets-1] < 1.e-8 or not np.isfinite(w).all():
            raise ValueError(f'Unconverged singlets or closed boundary {w}, {residual}')
        if full:
            self.reference = ham
        print('Roots', w, 'residual', max(residual), 'seconds', monotonic()-start, flush=True)
        return w,z,ham,residual

    def kernel(self,w,z):
        return response(self.reference,w,z,self.ops,self.targets)
