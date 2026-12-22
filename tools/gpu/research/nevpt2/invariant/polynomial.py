"""Matrix-free action of the regularized Dyall kernel via Chebyshev polynomials.

Use a single fixed width and tolerance for every geometry and fragment.
Floating-point rounding is separate from the analytical tail bounds.
"""
import numpy as np
from scipy.special import ive


def coefficients(width, s, tol, max_order=4096):
    """Return odd coefficients for f_s and even ones for exp(-s d^2/2)."""
    if width is None or not (0 < width < np.inf and 0 < s < np.inf and 1.e-15 <= tol < 1.):
        raise ValueError('polynomial needs a positive common window (Eh), s and a valid tolerance')
    a = .5*s*width*width
    orders = np.arange(max_order+2)
    c, b = (ive(orders, scale) for scale in (a, a/2))
    k = orders[1:-1]
    fbound = (2*a/width)*(c[1:-1]+c[2:])
    rbound = (a/2)/(k+1)*(b[1:-1]+b[2:])
    ok = np.flatnonzero(np.maximum(fbound, rbound) <= tol)
    if not len(ok):
        raise ValueError('polynomial degree limit exceeded')
    n = int(ok[0]+1)
    signs = 1.-2.*(np.arange(n) % 2)
    f = (4./width)*signs*np.cumsum(c[n:0:-1])[::-1]
    r = np.r_[b[0], -2*signs*b[1:n+1]]
    info = dict(window_Eh=float(width), degree=2*n, kernel_tail=float(fbound[n-1]),
                residual_tail=float(rbound[n-1]))
    return f, r, info


def interval(block, xp):
    """Enclose the spin-block eigenvalues by row sums, without dense assembly."""
    def limits(arr):
        d = xp.diag(arr)
        radius = xp.abs(arr).sum(axis=1)-xp.abs(d)
        return d-radius, d+radius
    lo, hi = limits(block.left)
    l, h = limits(block.right)
    # SpinHamiltonian stores every string destination, including the diagonal.
    m = block.mixed
    d = m.diagonal()
    r = xp.abs(m.data.reshape(len(block), -1)).sum(axis=1)-xp.abs(d)
    d, r = d.reshape(block.n, block.m), r.reshape(block.n, block.m)
    return float((lo[:, None]+l[None, :]+d-r).min()), float((hi[:, None]+h[None, :]+d+r).max())


def contract(block, eig_bounds, b, shift, poly, xp):
    """Tile b has axes [active determinant, external label, model root]."""
    f, r, info = poly
    width = info['window_Eh']
    lower = eig_bounds[0]+float(shift.min())
    upper = eig_bounds[1]+float(shift.max())
    if not (-width <= lower <= upper <= width):
        raise ValueError(f'polynomial window {width} Eh cannot certify [{lower}, {upper}] Eh')
    def apply(q):
        return ((block @ q.reshape(len(block), -1)).reshape(b.shape)+q*shift)/width
    even = b
    odd = apply(b)
    t = f[0]*odd
    rem = r[0]*even
    for j in range(1, len(r)):
        even = 2.*apply(odd)-even
        rem += r[j]*even
        if j < len(f):
            odd = 2.*apply(even)-odd
            t += f[j]*odd
    m = b.shape[-1]
    corr = b.reshape(-1, m).conj().T @ t.reshape(-1, m)
    stats = xp.stack([xp.sum(xp.abs(x)**2) for x in (b, rem, t)])
    return corr, stats, rem.transpose(1, 0, 2).reshape(-1, m)
