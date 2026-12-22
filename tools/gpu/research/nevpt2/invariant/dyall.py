"""Research solver for regularized multistate Dyall PT2.

Spin-free real orbitals, complex or real orthonormal model columns.
No frozen core. Spatial indices in closed, active, virtual order.
The only determinant diagonalizations are *inside* the active shell.
"""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import ao2mo, fci, lib


def check(condition, message):
    if not condition:
        raise ValueError(message)


def cas_input(mc, ci=None):
    """Use a converged PySCF CAS wavefunction, including its DF factors when present."""
    check(mc.converged, 'CASSCF/CASCI did not converge')
    mo = mc.mo_coeff
    check(mo.ndim == 2 and np.isrealobj(mo), 'real spatial MOs required')
    if ci is None:
        ci = mc.ci
    if np.ndim(ci) == 2:
        ci = [ci]
    c = np.column_stack([np.asarray(root).ravel() for root in ci])
    df = getattr(mc, 'with_df', None)
    if df:
        eri = np.concatenate([mo.T @ lib.unpack_tril(l) @ mo for l in df.loop()])
    else:
        eri = ao2mo.restore(1, ao2mo.kernel(mc.mol, mo), mo.shape[1])
    return dict(h=mo.T @ mc.get_hcore() @ mo, eri=eri, nclosed=mc.ncore, nact=mc.ncas, nelec=mc.nelecas,
                enuc=mc._scf.energy_nuc(), ci=c)


def from_cas(mc, ci=None, **kw):
    return solve(**cas_input(mc, ci), **kw)


def dimension(n, occ):
    return comb(n, occ[0])*comb(n, occ[1])


def active_h(h, g, occ, limit):
    d = dimension(len(h), occ)
    check(d <= limit, f'active block {occ} needs {d} determinants (max_dim={limit})')
    addr, a = fci.direct_spin1.pspace(h, g, len(h), occ, np=d)
    check(np.array_equal(addr, np.arange(d)), 'incomplete active space')
    return a


@lru_cache(maxsize=32)
def spin_links(a, n):
    """Matrix elements of a†p aq. The occupied diagonal is a single row per string."""
    size, degree = comb(a, n), 1+n*(a-n)
    links = fci.cistring.gen_linkstr_index(range(a), n)
    index = np.empty((size, degree), dtype=np.int32)
    index[:, 0] = np.arange(size)
    index[:, 1:] = links[:, n:, 2]
    t = np.zeros((size, degree, a*a))
    if n:
        pos = np.maximum(0, np.arange(links.shape[1])-n+1)
        t[np.arange(size)[:, None], pos, links[:, :, 0]*a+links[:, :, 1]] = links[:, :, 3]
    order = np.argsort(index, axis=1)
    rows = np.arange(size)[:, None]
    return index[rows, order], t[rows, order].reshape(size*degree, -1)


class SpinHamiltonian:
    """Exact spin-separated active Hamiltonian with a sparse opposite-spin term."""
    def __init__(self, h, g, occ, limit, xp):
        self.xp = xp
        a = len(h)
        self.n, self.m = (comb(a, i) for i in occ)
        check(len(self) <= limit, f'active block {occ} needs {len(self)} determinants')
        self.left, self.right = (xp.asarray(active_h(h, g, (n, 0), limit)) if n
                                 else xp.zeros((1, 1)) for n in occ)
        ia, ta = spin_links(a, occ[0])
        ib, tb = spin_links(a, occ[1])
        na, ra = ia.shape
        nb, rb = ib.shape
        # FCI on one spin gives all one-body and same-spin interactions.
        # Opposite spins have only the direct Coulomb interaction.
        v = xp.asarray(ta) @ xp.asarray(g.reshape(a*a, a*a)) @ xp.asarray(tb.T)
        values = v.reshape(na, ra, nb, rb).transpose(0, 2, 1, 3).ravel()
        column = (nb*xp.asarray(ia)[:, None, :, None]+xp.asarray(ib)[None, :, None, :]).ravel()
        row = xp.arange(na*nb+1, dtype=xp.int32)*(ra*rb)
        if xp is np:
            from scipy.sparse import csr_matrix
        else:
            from cupyx.scipy.sparse import csr_matrix
        self.mixed = csr_matrix((values, column, row), shape=(len(self), len(self)))
        # Sorted, distinct string destinations on each spin imply the same
        # for their Cartesian product. Avoid per-matmul GPU sort and dedup.
        if xp is not np:
            self.mixed.has_sorted_indices = True
            self.mixed.has_canonical_format = True

    def __len__(self):
        return self.n*self.m

    def __matmul__(self, rhs):
        n, m = self.n, self.m
        x = self.xp.ascontiguousarray(rhs)
        y = self.mixed @ x
        y += (self.left @ x.reshape(n, -1)).reshape(x.shape)
        y += (self.right @ x.reshape(n, m, -1)).reshape(x.shape)
        return y


def prepare(h, eri, nclosed, nact, nelec, enuc, ci, max_dim, xp, contraction, frame=None):
    p, a = int(nclosed), int(nact)
    n = len(h)
    occ = tuple(map(int, nelec))
    check(nclosed == p and nact == a and 0 <= p and 0 < a <= min(n-p, 24)
          and len(occ) == 2 and all(0 <= i <= a for i in occ) and tuple(nelec) == occ,
          'invalid closed, active or spin dimensions')
    check(np.isrealobj(h) and np.isrealobj(eri) and np.isfinite(enuc), 'real integrals required')
    h, eri = np.asarray(h, dtype=float), np.asarray(eri, dtype=float)
    df = eri.ndim == 3 and eri.shape[1:] == (n, n)
    check(h.shape == (n, n) and (df or eri.shape == (n,)*4) and np.isfinite(h).all()
          and np.isfinite(eri).all(), 'invalid h or eri')
    check(np.allclose(h, h.T, rtol=0, atol=1e-10), 'non-Hermitian one-body operator')
    c = np.asarray(ci, dtype=np.complex128 if np.iscomplexobj(ci) else np.float64)
    check(c.ndim == 2 and c.shape[1] and c.shape[0] == dimension(a, occ)
          and np.linalg.norm(c.conj().T @ c - np.eye(c.shape[1])) < 1.e-10,
          'expected orthonormal model columns in alpha-major/beta-minor determinant order')
    sl = slice(p, p+a)
    if df:
        closed = eri[:, :, :p].transpose(1, 0, 2).reshape(n, -1)
        fc = h + 2*np.einsum('Qpq,Q->pq', eri, np.trace(eri[:, :p, :p], axis1=1, axis2=2))
        fc -= closed @ closed.T
        la = eri[:, sl, sl].reshape(len(eri), a*a)
        ga = (la.T @ la).reshape((a,)*4)
    else:
        fc = (h + 2*np.einsum('pqii->pq', eri[:, :, :p, :p])
              - np.einsum('piiq->pq', eri[:, :p, :p, :]))
        ga = eri[sl, sl, sl, sl]
    ecore = float(enuc) + np.trace((h+fc)[:p, :p])
    ha = fc[sl, sl]
    if contraction in ('shared', 'polynomial'):
        hcas = SpinHamiltonian(ha, ga, occ, max_dim, xp)
        hc = _host(hcas @ xp.asarray(c))
    else:
        hcas = active_h(ha, ga, occ, max_dim)
        hc = hcas @ c
    model = c.conj().T @ hc
    residual = np.linalg.norm(hc - c @ model)
    check(residual < 1.e-7, f'CAS model is not a spectral subspace, residual {residual}')
    # Equal weights: take the real spin-summed trace density of P, never a root's density.
    dm = np.zeros((a, a))
    for v in c.T:
        dm += fci.direct_spin1.make_rdm1(v.real.copy(), a, occ)
        if np.iscomplexobj(c):
            dm += fci.direct_spin1.make_rdm1(v.imag.copy(), a, occ)
    dm /= c.shape[1]
    if df:
        fock = fc + np.einsum('Qpq,Q->pq', eri, la @ dm.ravel())
        fock -= .5*np.einsum('Qpu,Qqu->pq', eri[:, :, sl] @ dm, eri[:, :, sl])
    else:
        fock = fc + np.einsum('pquv,vu->pq', eri[:, :, sl, sl], dm)
        fock -= .5*np.einsum('puvq,vu->pq', eri[:, sl, sl, :], dm)
    rot = np.eye(n)
    eps = np.zeros(n)
    for block in [slice(p), slice(p+a, n)]:
        eps[block], rot[block, block] = np.linalg.eigh(fock[block, block])
    if frame is not None:
        frame.update(rotation=rot, eps=eps, nclosed=p, nact=a)
    # Use exactly the same external gauge for every state and every pair.
    fc = rot.T @ fc @ rot
    # Each annihilator is closed or active. No virtual-virtual pair is needed.
    o = p+a
    r = xp.asarray(rot)
    if df:
        pair = (r.T @ xp.asarray(eri[:, :, :o]) @ r[:o, :o]).reshape(len(eri), n*o)
        g = (pair.T @ pair).reshape(n, o, n, o)
    else:
        g = xp.asarray(eri[:, :o, :, :o])
        for mat in [r, r[:o, :o]]*2:
            g = xp.tensordot(g, mat, axes=(0, 0))
    e, u = np.linalg.eigh(model)
    return (p, a, occ, fc, g, eps, ecore, hcas, ga, c @ u, e, u, residual)


@lru_cache(maxsize=64)
def strings(a, occ):
    alpha, beta = (fci.cistring.make_strings(range(a), k) for k in occ)
    return ((alpha[:, None] << a) + beta).ravel()


def action_map(a, occ, target, ops):
    """Batch equal-rank operator strings. Use alpha then beta for fermion phases."""
    src, dst = strings(a, occ), strings(a, target)
    indices = []
    groups = {}
    for k, (create, destroy) in enumerate(ops):
        groups.setdefault((len(destroy), len(create)), []).append((k, destroy+create[::-1]))
    for (nd, nc), items in groups.items():
        ids, cols = zip(*items)
        bits = np.broadcast_to(src, (len(items), len(src))).copy()
        legal = np.ones_like(bits, dtype=bool)
        parity = np.zeros_like(bits)
        for j, pos in enumerate(np.asarray(cols).T):
            pos = pos[:, None]
            mask = 1 << ((pos+a) % (2*a))
            legal &= ((bits & mask) == 0) if j >= nd else ((bits & mask) != 0)
            lower = np.where(pos < a, ((1 << pos)-1) << a, (((1 << a)-1) << a) | (mask-1))
            parity ^= bits & lower
            bits ^= mask
        k, i = np.nonzero(legal)
        ph = parity[k, i]
        for shift in (32, 16, 8, 4, 2, 1):
            ph ^= ph >> shift
        rows = np.asarray(ids)[k]*len(dst) + np.searchsorted(dst, bits[k, i])
        indices.append((rows, i, (1-2*(ph & 1)).astype(np.int8)))
    return tuple(np.concatenate(parts) for parts in zip(*indices))


cached_action = lru_cache(maxsize=16)(action_map)


@lru_cache(maxsize=1)
def image_kernel(xp):
    return xp.RawKernel(Path(__file__).with_name('images.cu').read_text(), 'images')


def device_images(a, occ, target, ops, c, xp):
    """Map long batches directly on the device without building a dense CPU bit table."""
    enc = np.zeros((len(ops), 4), dtype=np.int32)
    for i, (cr, de) in enumerate(ops):
        enc[i, :len(cr)+len(de)] = [-(x+1) for x in de]+[x+1 for x in cr[::-1]]
    lookup = []
    for n in target:
        ids = np.zeros(1 << a, dtype=np.int32)
        ids[fci.cistring.make_strings(range(a), n)] = np.arange(comb(a, n))
        lookup.append(xp.asarray(ids))
    ns, m = c.shape
    nd, nb = dimension(a, target), comb(a, target[1])
    size = ns*len(ops)
    out = xp.zeros((len(ops), nd, m), dtype=xp.float64)
    image_kernel(xp)((min(65535, (size+255)//256),), (256,),
                     (xp.asarray(strings(a, occ)), xp.asarray(enc), *lookup, xp.asarray(c, order='C'),
                      np.int32(a), np.int32(ns), np.int32(nd), np.int32(nb), np.int32(m),
                      np.int64(size), out))
    return out


def apply_strings(a, occ, target, ops, c, xp=np):
    # Cache topology only, never orbitals, amplitudes or molecular integrals.
    if len(ops)*len(c) > 4000000:
        if xp is not np and np.isrealobj(c) and a <= 16:
            return device_images(a, occ, target, ops, c, xp)
        # Bound temporary storage for CPU and general complex input.
        width = max(1, 1000000//len(c))
        out = xp.zeros((len(ops), dimension(a, target), c.shape[1]), dtype=c.dtype)
        for k in range(0, len(ops), width):
            rows, i, ph = action_map(a, occ, target, ops[k:k+width])
            chunk = out[k:k+width].reshape(-1, c.shape[1])
            chunk[xp.asarray(rows)] = xp.asarray(ph)[:, None]*xp.asarray(c)[xp.asarray(i)]
        return out
    rows, i, ph = cached_action(a, occ, target, ops)
    if len(ops)*len(c) < 100000:
        xp = np
    result = xp.zeros((len(ops)*dimension(a, target), c.shape[1]), dtype=c.dtype)
    result[xp.asarray(rows)] = xp.asarray(ph)[:, None]*xp.asarray(c)[xp.asarray(i)]
    result = result.reshape(len(ops), -1, c.shape[1])
    return result


# Active operators follow the two-body convention <pq||rs> a+p a+q a_s a_r.
# The fixed external string has the particles first in pq and the holes first in rs.
def operators(a, holes, particles):
    for rank in range(max(len(holes), len(particles)), 3):
        for cr in combinations(range(2*a), rank-len(particles)):
            for de in combinations(range(2*a), rank-len(holes)):
                if sum(particles)+sum(k//a for k in cr) == sum(holes)+sum(k//a for k in de):
                    yield cr, de


def external(space, spin):
    if not spin:
        return np.zeros((1, 0), dtype=np.intp)
    if len(spin) == 1:
        return space[:, None]
    if spin[0] == spin[1]:
        return space[np.array(np.triu_indices(len(space), 1)).T]
    return np.stack(np.meshgrid(space, space, indexing='ij'), axis=-1).reshape(-1, 2)


def plans(a, p, holes, particles, ops, xp):
    """Group operator columns by rank and direct/exchange spin selection."""
    batches = {}
    for k, (cr, de) in enumerate(ops):
        left = particles + tuple(i//a for i in cr)
        right = holes + tuple(i//a for i in de)
        key = (len(left), left == right, left == right[::-1])
        batches.setdefault(key, []).append((k, tuple(p+i%a for i in cr+de)))
    for (rank, direct, exchange), entries in batches.items():
        col, coords = zip(*entries)
        groups = [xp.asarray(x)[None, :] for x in zip(*coords)]
        yield xp.asarray(col), groups[:rank-len(particles)], groups[rank-len(particles):], direct, exchange


def coefficients(fc, g, hidx, vidx, schedule, width, xp):
    v = xp.empty((len(hidx), width), dtype=fc.dtype)
    for col, cr, de, direct, exchange in schedule:
        left = [i[:, None] for i in vidx.T] + cr
        right = [i[:, None] for i in hidx.T] + de
        if len(left) == 1:
            v[:, col] = fc[left[0], right[0]]
        else:
            i, j = left
            k, l = right
            x = g[i, k, j, l] if direct else 0.
            if exchange:
                x = x - g[i, l, j, k]
            v[:, col] = x
    return v

def contract(d, b, s, xp, scalar, eye):
    """Contract one tile. Keep the odd continuation at d=0, even for complex gauges."""
    x = -s*d*d
    damp = xp.exp(x)
    if xp is np and np.min(d) > .5/np.sqrt(s):
        # Subtraction is well conditioned. Most large tiles are far from resonance.
        t = b/d
        if np.max(x) > -38.:
            t *= 1.-damp
    else:
        t = b*(-xp.expm1(x)/xp.where(d == 0, 1., d))
    corr = eye*(b @ t) if scalar else b.conj().T @ t
    if xp is np and np.isrealobj(b):
        w, y = b.ravel(), t.ravel()
        stats = np.array([w @ w, (w*w) @ damp.ravel(), y @ y])
    else:
        weight = xp.abs(b)**2
        stats = xp.stack([xp.sum(weight), xp.sum(weight*damp), xp.sum(xp.abs(t)**2)])
    return corr, stats


def _array_module(device):
    if device == 'cpu':
        return np
    check(device == 'cuda', 'device must be cpu or cuda')
    import cupy as cp
    check(cp.cuda.runtime.getDeviceCount() == 1, 'expose exactly one CUDA device')
    return cp


def _host(x):
    return x.get() if hasattr(x, 'get') else np.asarray(x)


@lru_cache(maxsize=1)
def pair_kernel(xp):
    source = Path(__file__).with_name('contract.cu').read_text()
    return xp.RawKernel(source, 'pair_contract')


def contract_pair(b, gap, offset, s, xp):
    blocks = min((len(b)+255)//256, 4096)
    tmp = xp.empty((blocks, 6), dtype=xp.float64)
    pair_kernel(xp)((blocks,), (256,), (xp.ascontiguousarray(b), xp.ascontiguousarray(gap),
                                        xp.ascontiguousarray(offset), np.int32(len(gap)),
                                        np.int64(len(b)), np.float64(s), tmp))
    sums = tmp.sum(axis=0)
    return xp.stack((sums[:2], sums[1:3])), sums[3:]


def shared_projection(block, images, c, e, same_sector, special, one, eta, xp):
    """A smooth, shared contraction for all roots and all strings of one spin type.

    Orthonormalize [Z; eta I] in an augmented space. The auxiliary block of
    the Hamiltonian is I x A, which retains a noninteracting spectator's
    energy. The physical coupling has no auxiliary component.
    """
    c, e = xp.asarray(c), xp.asarray(e)
    nops, dim, m = images.shape
    if special is not None:
        # One external hole or particle: keep the actual source for each
        # external orbital and the entire one-fermion manifold.
        rhs = (special @ images.reshape(nops, -1)).reshape(-1, dim, m)
        cols = xp.concatenate((images[:one], rhs), axis=0)
    else:
        # For neutral excitations remove the bare identity. Its model
        # component is restored as an exact invariant block below.
        cols = images[int(same_sector):]
    z = cols.transpose(1, 0, 2).reshape(dim, -1)
    if same_sector:
        z = z - c @ (c.conj().T @ z)
    k = z.shape[1]
    padded = xp.concatenate((z, eta*xp.eye(k, dtype=z.dtype)), axis=0)
    q, _ = xp.linalg.qr(padded, mode='reduced')
    y, tail = q[:dim], q[dim:]
    # The column ordering is (operator, root), so each copy gets all model energies.
    small = y.conj().T @ (block @ y)
    small += tail.conj().T @ (xp.tile(e, k//m)[:, None]*tail)
    eig, vec = xp.linalg.eigh((small + small.conj().T)*.5)
    w = y @ vec
    if same_sector:
        return xp.concatenate((e, eig)), xp.concatenate((c, w), axis=1)
    return eig, w


def solve(h, eri, nclosed, nact, nelec, enuc, ci, *, s=100., device='cpu', max_dim=2500,
          tile_mib=64, fused=True, max_damped_fraction=None, contraction='full', eta=1.e-4,
          inspect_resonance=False, max_residual_norm=None, window=None, kernel_tol=1.e-12):
    """Return total Heff and mixing columns in the *input* gauge, in Hartree.

    nelec = (active alpha, active beta), ci has shape (determinants, roots).
    eri[p,q,r,s]=(pq|rs) or whitened factors eri[Q,p,q], real spatial MOs.
    contraction='full' diagonalizes each full active block. 'shared' is a
    different, smoothly contracted approximation with dimensionless eta>0.
    'polynomial' applies the uncontracted kernel by recurrence with a fixed
    common half-width window in Eh and a coefficient tail target kernel_tol.
    inspect_resonance adds the first-order rotation residual and orbital weights.
    max_residual_norm is an optional absolute spectral-norm rejection in Eh.
    """
    start = perf_counter()
    xp = _array_module(device)
    check(0. < tile_mib < np.inf and 0. < s < np.inf, 'invalid tile or flow parameter')
    check(max_damped_fraction is None or 0 <= max_damped_fraction <= 1, 'invalid damping limit')
    check(contraction in ('full', 'shared', 'polynomial') and 0. < eta < np.inf,
          'invalid contraction or eta')
    poly = None
    if contraction == 'polynomial':
        import polynomial
        poly = polynomial.coefficients(window, s, kernel_tol)
    check(max_residual_norm is None or 0 <= max_residual_norm < np.inf, 'invalid residual limit')
    frame = {} if inspect_resonance or max_residual_norm is not None else None
    p, a, occ, fc, g, eps, ecore, hcas, ga, c, e, u, residual = prepare(
        h, eri, nclosed, nact, nelec, enuc, ci, max_dim, xp, contraction, frame)
    n, m = len(fc), len(e)
    ha = fc[p:p+a, p:p+a]
    fc, eps = map(xp.asarray, (fc, eps))
    eye = xp.eye(m, dtype=c.dtype)
    if frame is not None:
        gram = xp.zeros_like(eye)
        weights = np.zeros(n)
    prepare_time = perf_counter() - start
    sectors, diagnostics = {}, {}
    # Group by active electron counts, so each spectrum is computed just once.
    groups = {}
    # For a common spin-flip parity the partner contributes the same *matrix*.
    # Use an exact test. General mixtures, open shells and broken spin symmetry
    # go through the complete sum.
    paired = False
    if occ[0] == occ[1]:
        zc = c.reshape(comb(a, occ[0]), -1, m)
        paired = np.array_equal(zc, zc.swapaxes(0, 1)) or np.array_equal(zc, -zc.swapaxes(0, 1))
    for nh, nv in product(range(3), repeat=2):
        if nh+nv == 0 or nh > 2*p or nv > 2*(n-p-a):
            continue
        for hs in combinations_with_replacement([0, 1], nh):
            for vs in combinations_with_replacement([0, 1], nv):
                partner = tuple(tuple(1-x for x in seq[::-1]) for seq in (hs, vs))
                if paired and (hs, vs) > partner:
                    continue
                mult = 2 if paired and (hs, vs) != partner else 1
                target = tuple(occ[i]+hs.count(i)-vs.count(i) for i in (0, 1))
                if all(0 <= x <= a for x in target):
                    groups.setdefault(target, []).append((hs, vs, mult))
    tile_count = fused_count = largest = 0
    for target, cases in groups.items():
        eig = None
        block = None
        for hs, vs, mult in cases:
            nh, nv = len(hs), len(vs)
            label = f'{nh}h{nv}p'
            holes, virtuals = external(np.arange(p), hs), external(np.arange(p+a, n), vs)
            count = len(holes)*len(virtuals)
            if not count:
                continue
            scalar = nh == nv == 2
            ops = tuple(operators(a, hs, vs))
            if not ops:
                continue
            plan = list(plans(a, p, hs, vs, ops, xp))
            if not scalar:
                if block is None:
                    if target == occ:
                        block = hcas
                    elif contraction in ('shared', 'polynomial'):
                        block = SpinHamiltonian(ha, ga, target, max_dim, xp)
                    else:
                        block = active_h(ha, ga, target, max_dim)
                    if poly is not None:
                        bounds = polynomial.interval(block, xp)
                images = xp.asarray(apply_strings(a, occ, target, ops, c, xp))
                if poly is not None:
                    z = images.reshape(len(ops), -1)
                    largest = max(largest, len(block))
                elif contraction == 'shared':
                    special = None
                    if nh+nv == 1:
                        ih = xp.asarray(np.repeat(holes, len(virtuals), axis=0))
                        iv = xp.asarray(np.tile(virtuals, (len(holes), 1)))
                        special = coefficients(fc, g, ih, iv, plan, len(ops), xp)
                    eig = shared_projection(block, images, c, e, target == occ, special, a, eta, xp)
                elif eig is None:
                    if xp is not np and len(block) <= 96:
                        eig = tuple(map(xp.asarray, np.linalg.eigh(block)))
                    else:
                        eig = xp.linalg.eigh(xp.asarray(block))
                if poly is None:
                    energies, vectors = eig
                    largest = max(largest, len(energies))
                    # [active operator, active eigenstate x reference]
                    z = vectors.conj().T @ images.transpose(1, 0, 2).reshape(len(block), -1)
                    z = z.reshape(len(energies), len(ops), m).transpose(1, 0, 2).reshape(len(ops), -1)
                    gap = energies[:, None] - xp.asarray(e)[None, :]
                del images
            work = 256 + 24*len(ops)
            if not scalar:
                work += 192*m*len(block) if poly is not None else 96*m*len(energies)
            tile = max(1, int(tile_mib*2**20)//work)
            holes, virtuals = xp.asarray(holes), xp.asarray(virtuals)
            corr = sectors.setdefault(label, xp.zeros_like(eye))
            stats = diagnostics.setdefault(label, xp.zeros(3))
            for begin in range(0, count, tile):
                tile_count += 1
                idx = xp.arange(begin, min(begin+tile, count))
                ih, iv = holes[idx//len(virtuals)], virtuals[idx % len(virtuals)]
                offset = xp.sum(eps[iv], axis=1) - xp.sum(eps[ih], axis=1)
                v = coefficients(fc, g, ih, iv, plan, len(ops), xp)
                if scalar:
                    # a+b <- i+j leaves the active eigenstate unchanged.
                    term, sums = contract(offset, v[:, 0], s, xp, True, eye)
                elif poly is not None:
                    b = (v @ z).reshape(len(v), len(block), m).transpose(1, 0, 2)
                    shift = offset[:, None]-xp.asarray(e)[None, :]
                    term, sums, rem = polynomial.contract(block, bounds, b, shift, poly, xp)
                else:
                    b = (v @ z).reshape(-1, m)
                    if fused and xp is not np and m == 2 and b.dtype == np.float64:
                        term, sums = contract_pair(b, gap, offset, s, xp)
                        fused_count += 1
                    else:
                        d = (gap[None, :, :] + offset[:, None, None]).reshape(-1, m)
                        term, sums = contract(d, b, s, xp, False, eye)
                corr -= mult*term
                stats += mult*(m if scalar else 1)*sums
                if frame is not None:
                    if scalar:
                        mass = v[:, 0]**2*xp.exp(-s*offset**2)
                        gram += mult*xp.sum(mass)*eye
                        mass *= m
                    else:
                        if poly is None:
                            diff = gap[None, :, :]+offset[:, None, None]
                            rem = b*xp.exp(-.5*s*diff.reshape(-1, m)**2)
                            del diff
                        gram += mult*(rem.conj().T @ rem)
                        mass = xp.sum(xp.abs(rem.reshape(len(v), -1))**2, axis=1)
                        del rem
                    mass = mult*_host(mass)
                    for indices in (ih, iv):
                        if indices.shape[1]:
                            np.add.at(weights, _host(indices), mass[:, None])
            if not scalar:
                del z
    matrices = {}
    for key, value in sectors.items():
        raw = _host(value)
        matrices[key] = u @ ((raw + raw.conj().T)*.5) @ u.conj().T
    trace = {k: _host(v) for k, v in diagnostics.items()}
    total = sum(trace.values(), np.zeros(3))
    h0 = (u*e) @ u.conj().T + ecore*np.eye(m)
    correction = sum(matrices.values(), np.zeros_like(h0))
    heff = h0 + correction
    check(np.isfinite(heff).all() and np.isfinite(total).all(), 'nonfinite PT2 result')
    fraction = float(total[1]/total[0]) if total[0] else 0.
    extra = {}
    if poly is not None:
        extra['polynomial'] = dict(**poly[2], energy_tail_Eh=float(poly[2]['kernel_tail']*total[0]))
    if frame is not None:
        rr = u @ _host(gram) @ u.conj().T
        norm = float(np.sqrt(max(0., np.linalg.eigvalsh(rr)[-1])))
        check(abs(np.trace(rr).real-total[1]) < 1.e-11*max(1., total[1]), 'residual trace mismatch')
        extra['resonance'] = dict(**frame, gram=rr, orbital_weights=weights, norm=norm)
        if max_residual_norm is not None:
            check(norm <= max_residual_norm, f'coupled external states: residual norm {norm} Eh')
    if max_damped_fraction is not None:
        check(fraction <= max_damped_fraction, 'strong damping: review roots and active orbitals')
    energies, vectors = np.linalg.eigh(heff)
    return dict(heff=heff, h0=h0, delta=correction, energies=energies, vectors=vectors,
                sectors=matrices, diagnostics=trace, s=s, device=device, tiles=tile_count,
                contraction=contraction, eta=eta if contraction == 'shared' else None,
                largest_external_block=largest,
                residual=residual, coupling_norm=float(np.sqrt(total[0])),
                damped_fraction=fraction, fused_tiles=fused_count,
                damped_weight=float(total[1]), amplitude_norm=float(np.sqrt(total[2])),
                prepare_s=prepare_time, seconds=perf_counter()-start, **extra)
