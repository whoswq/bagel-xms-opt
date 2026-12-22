"""Directional response of a regularized Hermitian second-order block.

All tangents are in differentiable frames. The code is an independent, small
CPU implementation for checking formulas, not the production energy path.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import exprel


def herm(x):
    return .5*(x+x.conj().T)


def kernel(x, s):
    return s*x*exprel(-s*x*x)


def divided(x, y, s):
    """First divided difference of f_s including coincident and zero nodes.

    Use |u|>=|v| to avoid growing exponentials and a small u-v divisor.
    The numerator is O(u) even when u and v both approach zero.
    """
    swap = np.abs(x) < np.abs(y)
    u, v = np.where(swap, y, x), np.where(swap, x, y)
    term = s*(u+v)*np.exp(-s*v*v)*exprel(-s*(u+v)*(u-v))-kernel(v, s)
    return np.divide(term, u, out=np.full_like(term, s, dtype=float), where=u != 0.)


def block(a, d, b, da, dd, db, s):
    """Return just the Hermitian correction and its directional derivative.

    Evaluate the Fréchet action with separate row/column divided differences.
    No derivatives of eigenvectors, choices inside a degenerate eigenspace,
    or inverse gaps between model states are needed.
    """
    if not 0 < s < np.inf:
        raise ValueError('expected finite positive s')
    for matrix in (a, d, da, dd):
        if not np.allclose(matrix, matrix.conj().T, rtol=0., atol=1.e-10):
            raise ValueError('non-Hermitian input or direction')
    e, u = np.linalg.eigh(a)
    z, v = np.linalg.eigh(d)
    delta = z[:, None]-e[None, :]
    c, dc = (v.conj().T @ k @ u for k in (b, db))
    h, g = u.conj().T @ da @ u, v.conj().T @ dd @ v
    f = kernel(delta, s)
    x, dx = f*c, np.asarray(f*dc, dtype=np.result_type(c, dc, h, g, float))
    for j in range(len(e)):
        t = delta[:, j]
        dx[:, j] += (g*divided(t[:, None], t[None, :], s)) @ c[:, j]
    for i in range(len(z)):
        t = delta[i]
        dx[i] -= c[i] @ (h*divided(t[:, None], t[None, :], s))
    k = -herm(c.conj().T @ x)
    dk = -herm(dc.conj().T @ x + c.conj().T @ dx)
    return u @ k @ u.conj().T, u @ dk @ u.conj().T


def chart(z, dz, eta):
    """Thin orthonormal frame and one horizontal lift of its derivative."""
    if not 0 < eta < np.inf:
        raise ValueError('expected finite positive eta')
    k = z.shape[1]
    q, r = np.linalg.qr(np.vstack((z, eta*np.eye(k))), mode='reduced')
    dw = np.vstack((dz, np.zeros((k, k))))
    rhs = dw-q @ (q.conj().T @ dw)
    dq = solve_triangular(r.T, rhs.T, lower=True).T
    return q[:len(z)], q[len(z):], dq[:len(z)], dq[len(z):]


def shared(a, h, z, da, dh, dz, eta):
    """Projected active block and source map without the external Fock offsets."""
    y, tail, dy, dt = chart(z, dz, eta)
    if z.shape[1] % len(a):
        raise ValueError('the same number of columns per reference is required')
    copies = np.eye(z.shape[1]//len(a))
    aux = np.kron(copies, a)
    k = y.conj().T @ h @ y + tail.conj().T @ aux @ tail
    dk = y.conj().T @ dh @ y + tail.conj().T @ np.kron(copies, da) @ tail
    dk += 2*herm(dy.conj().T @ h @ y + dt.conj().T @ aux @ tail)
    return herm(k), y.conj().T, herm(dk), dy.conj().T


def compression_bound(a, d, b, q, s):
    """A priori bound for compressing any one block, including auxiliary rows.

    Pass the whole augmented d, and b padded by zeros. No diagonalization of
    the full operator is needed. This can be loose at large s.
    """
    if not (0 < s < np.inf and q.shape[0] == len(d) and
            b.shape == (len(d), len(a)) and
            np.linalg.norm(q.conj().T @ q-np.eye(q.shape[1])) < 1.e-10):
        raise ValueError('invalid projection')
    small_b = q.conj().T @ b
    dq = d @ q
    leakage = np.linalg.norm(dq-q @ (q.conj().T @ dq), ord='fro')
    omitted = np.linalg.norm(b-q @ small_b, ord='fro')
    return float(np.linalg.norm(b, 2)*(np.sqrt(s)*omitted+s*leakage*np.linalg.norm(small_b, 'fro')))


def observables(h, dh, connection, min_gap=1.e-7):
    """Adiabatic slopes and derivative couplings of the model-space eigenstates."""
    if not np.allclose(connection, -connection.conj().T, rtol=0., atol=1.e-10):
        raise ValueError('connection must be anti-Hermitian')
    e, u = np.linalg.eigh(h)
    g = u.conj().T @ (dh + connection @ h - h @ connection) @ u
    gaps = e[None, :]-e[:, None]
    if np.any(np.diff(e) <= min_gap):
        raise ValueError('degenerate group: use the projected matrix derivative')
    nac = np.divide(g, gaps, out=np.zeros_like(g), where=gaps != 0)
    return e, u, g.diagonal().real, nac


def bch(a, d, b, s):
    """Generators in the input gauge for the finite-s second-order construction."""
    e, u = np.linalg.eigh(a)
    z, v = np.linalg.eigh(d)
    delta = z[:, None]-e[None, :]
    c = v.conj().T @ b @ u
    g = kernel(delta, s/2)
    x = v @ (-g*c) @ u.conj().T
    residual = v @ (np.exp(-.5*s*delta**2)*c) @ u.conj().T
    # K_ij = (old - direct BCH)_ij / (e_i-e_j), without an inverse gap.
    k = np.zeros_like(a, dtype=np.result_type(a, b, d, float))
    for r, t in enumerate(delta):
        p = t*g[r]
        k -= .5*np.outer(c[r].conj(), c[r])*divided(t[:, None], t[None, :], s/2)*(
            p[:, None]-p[None, :])
    return x, residual, u @ k @ u.conj().T
