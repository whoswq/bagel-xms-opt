"""Explicit model choices for spin-free calculations and separated products.

These are wrappers around dyall.solve. They change the partition when necessary,
so neither choice is silently made by the fixed-Ms benchmark solver.
"""
from math import sqrt
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

import dyall
from dyall import check, dimension


def raising(a, occ):
    """S+ from this fixed-Ms sector. S- on its target is the adjoint."""
    if not occ[1] or occ[0] == a:
        return csr_matrix((0, dimension(a, occ)))
    dst = (occ[0]+1, occ[1]-1)
    ops = tuple(((p,), (a+p,)) for p in range(a))
    row, col, sign = dyall.action_map(a, occ, dst, ops)
    d = dimension(a, dst)
    return csr_matrix((sign.astype(float), (row % d, col)), shape=(d, dimension(a, occ)))


def spin_blocks(ci, nact, nelec, tol=1.e-9):
    """Resolve a spin-closed model and lift each multiplet to M=S isometrically."""
    a = int(nact)
    occ = tuple(map(int, nelec))
    check(len(occ) == 2 and all(0 <= i <= a for i in occ) and 0 < a <= 24
          and tuple(nelec) == occ and nact == a, 'invalid spin sector')
    c = np.asarray(ci)
    check(c.ndim == 2 and len(c) == dimension(a, occ) and c.shape[1]
          and np.linalg.norm(c.conj().T @ c-np.eye(c.shape[1])) < 1.e-10, 'invalid model columns')
    m = (occ[0]-occ[1])*.5
    op = raising(a, occ)
    s2c = m*(m+1)*c + op.T @ (op @ c)
    s2 = c.conj().T @ s2c
    leakage = np.linalg.norm(s2c-c @ s2)
    check(leakage < tol, f'model is not closed under S^2 (residual {leakage})')
    eig, u = np.linalg.eigh(s2)
    twice = np.rint(np.sqrt(np.maximum(0., 1+4*eig))-1).astype(int)
    check(np.all(twice >= abs(2*m)) and np.all((twice-sum(occ)) % 2 == 0)
          and np.max(abs(eig-.25*twice*(twice+2))) < tol, 'unresolved spin')
    if np.all(twice == twice[0]):
        u = np.eye(c.shape[1], dtype=c.dtype)
    for tag in np.unique(twice):
        w = u[:, twice == tag]
        v = c @ w
        sector, ms, s = occ, m, float(tag)*.5
        while ms < s:
            step = op if sector == occ else raising(a, sector)
            v = (step @ v)/sqrt((s-ms)*(s+ms+1))
            sector = (sector[0]+1, sector[1]-1)
            ms += 1
        check(np.linalg.norm(v.conj().T @ v - np.eye(v.shape[1])) < 1.e-10,
              'spin lift lost orthogonality')
        yield int(tag), w, sector, v, float(leakage)


def solve_spin(h, eri, nclosed, nact, nelec, enuc, ci, **options):
    """One independent equal-weight Dyall problem per S, returned in the original gauge.

    No spin-orbit coupling. Energies reported once per multiplet represented
    at the input M. In a tie, columns are returned with a definite spin.
    """
    t0 = perf_counter()
    pieces, specs, transforms, columns = {}, [], {}, []
    for tag, w, sector, v, leak in spin_blocks(ci, nact, nelec):
        r = dyall.solve(h, eri, nclosed, nact, sector, enuc, v, **options)
        pieces[tag] = r
        transforms[tag] = w
        for j, e in enumerate(r['energies']):
            specs.append((float(e), tag))
            columns.append(w @ r['vectors'][:, j])

    def restore(key):
        return sum(w @ pieces[tag][key] @ w.conj().T for tag, w in transforms.items())

    order = np.argsort([e for e, tag in specs], kind='stable')
    return dict(heff=restore('heff'), h0=restore('h0'), delta=restore('delta'),
                energies=np.asarray([specs[i][0] for i in order]),
                twice_spin=np.asarray([specs[i][1] for i in order]),
                vectors=np.column_stack(columns)[:, order], spin_leakage=leak,
                blocks=pieces, transforms=transforms, seconds=perf_counter()-t0)


def product_support(coeff, tol=1.e-11):
    """Minimal Cartesian closure of a subspace in known fragment reference bases.

    coeff[l,r,i] embeds requested states in an orthonormal tensor-product basis.
    Return orthonormal local supports. An uncertain support is rejected, not
    truncated geometry by geometry.
    """
    x = np.asarray(coeff)
    check(x.ndim == 3 and min(x.shape) and 0 < tol < .01, 'invalid product coefficients')
    flat = x.reshape(-1, x.shape[-1])
    check(np.linalg.norm(flat.conj().T @ flat-np.eye(x.shape[-1])) < 1.e-10,
          'product selection must be orthonormal')
    bases = []
    for t in (x, x.swapaxes(0, 1)):
        v, singular, _ = np.linalg.svd(t.reshape(len(t), -1), full_matrices=False)
        check(not np.any((singular >= tol) & (singular <= 100*tol)), 'ambiguous fragment support')
        bases.append(v[:, singular > 100*tol])
    q = np.kron(*bases)
    check(np.linalg.norm(flat-q @ (q.conj().T @ flat)) < 10*tol, 'incomplete support')
    return tuple(bases)


def separated(left, right, coeff, **options):
    """Exact separation by construction for explicitly noninteracting fragments.

    Diagonalize the parent before choosing product levels. Requires spectral
    local supports. No automatic fragmentation of an interacting molecule.
    """
    bases = product_support(coeff)
    local = [dyall.solve(**dict(data, ci=data['ci'] @ q), **options)
             for q, data in zip(bases, (left, right))]
    l, r = local
    kl, kr = (q.shape[1] for q in bases)
    h = np.kron(l['heff'], np.eye(kr))+np.kron(np.eye(kl), r['heff'])
    energies = np.add.outer(l['energies'], r['energies'])
    vec = np.kron(l['vectors'], r['vectors'])
    q = np.kron(*bases)
    return dict(local=local, heff=h, embedding=q, vectors=q @ vec,
                energies=energies, support_ranks=(kl, kr),
                weights=np.abs(np.asarray(coeff).reshape(len(q), -1).conj().T @ q @ vec)**2)


def candidate_orbitals(resonance, threshold, cluster_tol=1.e-8):
    """Rank whole semicanonical Fock clusters by the residual they participate in.

    Indices are in the local frame returned by solve, not the input MO frame.
    Each excitation contributes once per external hole and particle. Cluster
    scores should not be summed as an estimate of the global residual.
    """
    check(0 < threshold < np.inf and cluster_tol >= 0, 'invalid screening parameters')
    e, w = resonance['eps'], resonance['orbital_weights']
    p, a = resonance['nclosed'], resonance['nact']
    result = []
    for kind, first, last in [('closed', 0, p), ('virtual', p+a, len(e))]:
        while first < last:
            j = first+1
            while j < last and e[j]-e[j-1] <= cluster_tol:
                j += 1
            strength = float(np.sqrt(w[first:j].sum()))
            result.append(dict(kind=kind, indices=list(range(first, j)), norm=strength,
                               energy_span=[float(e[first]), float(e[j-1])],
                               selected=strength >= threshold))
            first = j
    return result


def singlet_spectrum(h, g, occ, max_dim=2500):
    """Complete small-CAS diagonalization in ker(S+) at Ms=0, excluding S=2,4,..."""
    a = len(h)
    check(occ[0] == occ[1] and dimension(a, occ) <= max_dim, 'invalid singlet space')
    hact = dyall.active_h(h, g, occ, max_dim)
    plus = raising(a, occ)
    # In the complete determinant space S+ maps M=0 onto M=1.
    w = np.linalg.qr(plus.T.toarray(), mode='complete')[0][:, plus.shape[0]:]
    check(np.linalg.norm(plus @ w) < 1.e-10, 'invalid singlet projector')
    e, v = np.linalg.eigh(w.T @ hact @ w)
    return e, w @ v


def promote_singlets(data, resonance, indices, roots, max_dim=2500, cluster_tol=1.e-8,
                     min_isolation=1.e-7):
    """Rebuild singlet CASCI at fixed orbitals. Keep the promoted set fixed on a scan.

    Pass the result of solve(inspect_resonance=True)['resonance'] at this geometry.
    Does not silently tune the window, the number of roots, or the orbital solution.
    """
    p, a = int(data['nclosed']), int(data['nact'])
    n = len(data['h'])
    check((p, a, n) == (resonance['nclosed'], resonance['nact'], len(resonance['eps'])),
          'model dimensions differ')
    chosen = set(indices)
    check(chosen and chosen <= (set(range(n))-set(range(p, p+a))), 'invalid promotion')
    for group in candidate_orbitals(resonance, 1., cluster_tol):
        members = set(group['indices'])
        check(not (chosen & members) or members <= chosen, 'would split a Fock cluster')
    nc = p-len(chosen & set(range(p)))
    na = a+len(chosen)
    occ = tuple(int(i)+p-nc for i in data['nelec'])
    check(occ[0] == occ[1] and dimension(na, occ) <= max_dim and na <= 24,
          'expected a bounded even-electron singlet problem')
    order = (sorted(set(range(p))-chosen)+sorted(chosen & set(range(p)))+
             list(range(p, p+a))+sorted(chosen & set(range(p+a, n)))+
             sorted(set(range(p+a, n))-chosen))
    r = resonance['rotation'][:, order]
    h = r.T @ data['h'] @ r
    g = data['eri']
    if g.ndim == 3:
        g = r.T @ g @ r
        l = np.einsum('Qii->Q', g[:, :nc, :nc])
        f = h+2*np.einsum('Qpq,Q->pq', g, l)-np.einsum('Qpi,Qqi->pq', g[:, :, :nc], g[:, :, :nc])
        b = g[:, nc:nc+na, nc:nc+na].reshape(len(g), -1)
        ga = (b.T @ b).reshape((na,)*4)
    else:
        for _ in range(4):
            g = np.tensordot(g, r, axes=(0, 0))
        f = h+2*np.einsum('pqii->pq', g[:, :, :nc, :nc])-np.einsum('piiq->pq', g[:, :nc, :nc, :])
        ga = g[(slice(nc, nc+na),)*4]
    energies, vectors = singlet_spectrum(f[nc:nc+na, nc:nc+na], ga, occ, max_dim)
    check(1 <= roots <= len(energies), 'invalid singlet count')
    if len(energies) > roots:
        check(energies[roots]-energies[roots-1] > min_isolation, 'would split a singlet cluster')
    ci = vectors[:, :roots]
    return dict(h=h, eri=g, ci=ci, nclosed=nc, nact=na, nelec=occ, enuc=data['enuc']), r
