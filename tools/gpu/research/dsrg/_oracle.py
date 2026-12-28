# SPDX-License-Identifier: GPL-3.0-or-later
"""Dense spin-free SA-DSRG-MRPT2c oracle for tiny tests only.

Use the unreduced singlet CSF graph, including core and external orbitals,
and the bare commutators in Park, arXiv:2111.07253, Eqs. (15)-(18),(44)-(50).
The density fitting factors are contracted before the orbital transformation.
No solver contractions, generated tables or CSF orbital rotations are used.
"""
from itertools import product

import numpy as np

from tools.gpu.research.nevpt2.invariant.csf.graph import Space, stack


def _graph(data):
    h, df = data["h1"], data["df"]
    n, c, a = len(h), data["nclosed"], data["nact"]
    if n > 6:
        raise ValueError("dense CSF oracle supports at most six orbitals")
    space = Space(n, 2*c + data["nelec_active"])
    d = len(space)
    e = stack(space).toarray().reshape(n, n, d, d)
    occ = np.array([np.diag(e[i, i]) for i in range(n)])
    holes = 2*c - occ[:c].sum(0)
    particles = occ[c+a:].sum(0)
    cas = np.flatnonzero((holes == 0) & (particles == 0))

    def lift(m):
        return np.einsum("pq,pqij->ij", m, e)

    ham = lift(h) + data["enuc"] * np.eye(d)
    for b in df:
        op = lift(b)
        ham += (op @ op - lift(b @ b)) / 2
    return ham, e, cas, holes, particles


def fixture(closed, active, ne, virtual, frozen=0, roots=2):
    """Synthetic molecular integrals and converged CAS eigenvectors."""
    n = closed + active + virtual
    rng = np.random.default_rng(305)
    h = rng.normal(scale=0.12, size=(n, n))
    b = rng.normal(scale=0.15, size=(7, n, n))
    data = dict(h1=h+h.T+np.diag(np.linspace(-1.8, 1.3, n)),
                df=b+b.swapaxes(1, 2), enuc=0.45, nclosed=closed,
                nact=active, nelec_active=ne, nfrozen=frozen, nvirt=virtual)
    ham, _, rows, _, _ = _graph(data)
    es, cs = np.linalg.eigh(ham[np.ix_(rows, rows)])
    return dict(data, ci=cs[:, :roots], e_cas=es[:roots])


def _cumulant3(g, g2, g3):
    """Spin traces of the third cumulant in (p,q,r,s,t,u) pair order.

    The disconnected product of three one-body densities has spin factors
    1, -1/2 and +1/4 for an identity, a transposition and a 3-cycle.
    """
    d = np.einsum("pq,rs,tu->pqrstu", g, g, g)
    wedge = d - (d.swapaxes(1, 3)+d.swapaxes(3, 5)+d.swapaxes(5, 1))/2
    wedge += (d.transpose(0, 3, 2, 5, 4, 1)+d.transpose(0, 5, 2, 1, 4, 3))/4
    prod = np.einsum("pq,rstu->pqrstu", g, g2)
    pair = prod - (prod.swapaxes(1, 3)+prod.swapaxes(1, 5))/2
    return (g3 + 2*wedge - pair - pair.transpose(2, 3, 4, 5, 0, 1)
            - pair.transpose(4, 5, 0, 1, 2, 3))


def _rdms(active, x):
    """Vacuum-normal spin-summed transitions via dense generator products."""
    delta = np.eye(len(active))
    one = active @ x
    two = (np.einsum("pqij,rsjb->pqrsib", active, one, optimize=True)
           - np.einsum("qr,psib->pqrsib", delta, one))
    g = np.einsum("ia,pqib->pqab", x, one)
    g2 = np.einsum("ia,pqrsib->pqrsab", x, two)
    g3 = (np.einsum("qpia,rstuib->pqrstuab", one, two, optimize=True)
          - np.einsum("qr,pstuab->pqrstuab", delta, g2)
          - np.einsum("qt,pursab->pqrstuab", delta, g2))
    return g, g2, g3


def _normal_three(active, x):
    """Evaluate the irreducible three-body transition by complex step.

    For a transition dyad minus its trace times the SA ensemble, the first
    variation of lambda_3 equals the transition of the normal ordered rank
    three operator. This also retains the exact scalar SA expectation.
    """
    g, g2, g3 = _rdms(active, x)
    m = x.shape[1]
    avg = [np.trace(d, axis1=-2, axis2=-1)/m for d in (g, g2, g3)]
    step = 1.e-20
    for i, j in product(range(m), repeat=2):
        z = [v + 1j*step*(d[..., i, j] - (i == j)*v)
             for d, v in zip((g, g2, g3), avg)]
        g3[..., i, j] = _cumulant3(*z).imag / step
    return g3


def _amplitudes(f, eri, g, eps, closed, active, frozen, s):
    """Direct scalar evaluation in Park's index order, t2[i,j,a,b]."""
    holes = range(frozen, closed+active)
    particles = range(closed, len(f))
    act = range(closed, closed+active)
    t2 = np.zeros_like(eri)
    vtilde = np.zeros_like(eri)
    t1 = np.zeros_like(f)

    def kernel(d):
        return -np.expm1(-s*d*d)/d if d else 0.

    for i, j, a, b in product(holes, holes, particles, particles):
        if i in act and j in act and a in act and b in act:
            continue
        d = eps[i]+eps[j]-eps[a]-eps[b]
        t2[i, j, a, b] = eri[a, i, b, j] * kernel(d)
        vtilde[i, j, a, b] = eri[a, i, b, j] * (1 + np.exp(-s*d*d))
    u = 2*t2 - t2.swapaxes(2, 3)
    for i, a in product(holes, particles):
        if i in act and a in act:
            continue
        eff = f[i, a]
        for p, q in product(act, repeat=2):
            eff += g[p, q]*u[i, q, a, p]*(eps[p]-eps[q])/2
        t1[i, a] = eff*kernel(eps[i]-eps[a])
    return t1, t2, vtilde


def oracle(data, s, *, connection=None):
    """Return H_CAS and per-sector full BCH and discarded NO3 contributions."""
    ham, e, rows, nh, nv = _graph(data)
    c, frozen, n = data["nclosed"], data["nfrozen"], len(e)
    a = data["nact"]
    core, act, vir = slice(frozen, c), slice(c, c+a), slice(c+a, n)
    x = np.zeros((len(ham), data["ci"].shape[1]))
    x[rows] = data["ci"]
    g = np.einsum("ir,pqij,jr->pq", x, e, x, optimize=True)/x.shape[1]
    eri = np.einsum("Qpq,Qrs->pqrs", data["df"], data["df"])
    fock = data["h1"] + np.einsum("rs,pqrs->pq", g, eri-eri.swapaxes(1, 2)/2)
    rot = np.eye(n)
    for block in (core, act, vir):
        rot[block, block] = np.linalg.eigh(fock[block, block])[1]
    f = rot.T @ fock @ rot
    eps = np.diag(f)
    g = rot.T @ g @ rot
    eri = np.einsum("pi,qj,rk,sl,pqrs->ijkl", rot, rot, rot, rot, eri, optimize=True)
    # Rotate generators instead of rotating the states.
    e = np.einsum("pi,qj,pqxy->ijxy", rot, rot, e, optimize=True)
    f0 = np.einsum("i,iixy->xy", eps, e)
    t1, t2, vt = _amplitudes(f, eri, g, eps, c, a, frozen, s)

    def apply_t(z):
        ez = e @ z
        y = np.einsum("ia,aixy->xy", t1, ez)
        for i, j, p, q in zip(*np.nonzero(t2)):
            # GNO doubles. No scalar term survives the external excitation.
            two = e[p, i] @ ez[q, j] - (i == q)*ez[p, j]
            two -= g[p, i]*ez[q, j] + g[q, j]*ez[p, i]
            two += (g[p, j]*ez[q, i] + g[q, i]*ez[p, j])/2
            y += (t2[i, j, p, q]/2)*two
        return y

    # On the model columns A = T. Contract the two nested commutators
    # explicitly, avoiding the modified one-electron integral altogether.
    tx = apply_t(x)
    if connection is not None:
        generator = np.einsum("pq,pqxy->xy", rot.T @ connection @ rot, e)
        z = x.T @ generator @ tx
        return x.T @ generator @ x, z-z.T
    m = 2*ham @ x + f0 @ tx - apply_t(f0 @ x)
    full = {}
    for h, p in product(range(3), repeat=2):
        if h or p:
            pick = (nh == h) & (nv == p)
            z = m[pick].T @ tx[pick]
            full[f"{h}h{p}p"] = (z + z.T)/2

    # The only rank-three terms are double-double products joined by
    # one external line. A closed slot gives the opposite fermionic sign.
    w = {
        "0h1p": np.einsum("ijvc,klvd->ikjcdl", vt[act, act, vir, act], t2[act, act, vir, act]),
        "1h0p": -np.einsum("cjab,ckde->dajbek", vt[core, act, act, act], t2[core, act, act, act]),
    }
    normal = _normal_three(e[act, act][:, :, rows][:, :, :, rows], data["ci"])
    discarded = {}
    for key, v in w.items():
        z = np.einsum("ijklmn,ijklmnab->ab", v, normal)
        discarded[key] = (z + z.T)/2
    return x.T @ ham @ x, full, discarded
