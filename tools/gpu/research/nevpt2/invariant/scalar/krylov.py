"""Spin-scalar spatial-column block Krylov contraction for multistate Dyall PT2.

Local, CPU-only small-CAS research implementation. Energies in Hartree.
No change of order, free index or contraction is made inside a calculation.
"""
from itertools import product
from math import comb, factorial, prod, sqrt
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import get_lapack_funcs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall
from dyall import check


def orders(order, nh, nv):
    """One system-independent order schedule. The 2h2p scalar needs no Krylov space."""
    check((nh, nv) in tuple(product(range(3), repeat=2)) and nh+nv, 'invalid excitation class')
    if nh == nv == 2:
        return 0
    if order in ('balanced','extended'):
        if order == 'extended' and (nh,nv) == (1,0):
            return 6
        if nh+nv == 3:
            return 6
        if nh == nv == 1:
            return 5
        return 4 if nh == 2 else 3
    check(isinstance(order, (int, np.integer)) and order > 0, 'expected positive order or a named schedule')
    return int(order)


def _limit(nbytes, cap, reason):
    check(nbytes <= cap, f'{reason} needs about {nbytes / 2**20:.1f} MiB, exceeds max_mib')


def _workspace(rows, width, roots, largest_source, itemsize, compact):
    # Keep the entire physical Krylov block, but only the reduced square pencil.
    reduced = min(width, rows*roots) if compact else width
    extra = 4*rows*width if compact else 0
    return itemsize*(6*(rows+reduced)*reduced+extra+2*largest_source)


class _Model:
    """Active Hamiltonians are shared across spatial labels and excitation classes."""
    def __init__(self, h, eri, nclosed, nact, nelec, enuc, ci, max_dim, max_mib):
        self.cap = max_mib*2**20
        self.limit = max_dim
        self.n = len(h)
        occ_size = int(nclosed+nact)
        _limit(24*(self.n*occ_size)**2, self.cap, 'two-electron preparation')
        (self.p, self.a, self.occ, self.fc, self.g, self.eps, self.ecore, cas, self.ga,
         self.c, self.e, self.u, self.residual) = dyall.prepare(
             h, eri, nclosed, nact, nelec, enuc, ci, max_dim, np, 'shared')
        self.m = len(self.e)
        self.ha = self.fc[self.p:occ_size, self.p:occ_size]
        self.ops = {self.occ: self._form(cas)}
        self.holes = np.arange(self.p)
        self.particles = np.arange(occ_size, self.n)

    @staticmethod
    def _form(op):
        # Same exact matrix, two multiplication implementations.
        if len(op) > 512:
            return op
        n, m = op.n, op.m
        matrix = op.mixed.toarray().reshape(n, m, n, m)
        i, j = np.arange(n), np.arange(m)
        matrix[:, j, :, j] += op.left
        matrix[i, :, i, :] += op.right
        return matrix.reshape(n*m, n*m)

    def operator(self, target):
        if target not in self.ops:
            self.ops[target] = self._form(
                dyall.SpinHamiltonian(self.ha, self.ga, target, self.limit, np))
        return self.ops[target]

    def classes(self):
        for nh, nv in product(range(3), repeat=2):
            if nh+nv not in (0, 4) and nh <= 2*len(self.holes) and nv <= 2*len(self.particles):
                yield nh, nv

    def layout(self, nh, nv):
        """Rows are (ordered spins, retained spatial labels, determinant), columns (ell, root)."""
        spaces = [self.holes]*nh+[self.particles]*nv
        free, rest = spaces[0], spaces[1:]
        count = prod(map(len, rest))
        scale = sqrt(factorial(nh)*factorial(nv))
        # Unlike spin-orbital determinant labels, each spatial slot includes all
        # labels. The direct/exchange terms cancel repeated identical spin orbitals.
        layout = []
        rows = 0
        largest_source = 0
        for spins in product((0, 1), repeat=nh+nv):
            hs, vs = spins[:nh], spins[nh:]
            target = tuple(self.occ[i]+hs.count(i)-vs.count(i) for i in (0, 1))
            if not all(0 <= x <= self.a for x in target):
                continue
            ops = tuple(dyall.operators(self.a, hs, vs))
            if not ops:
                continue
            d = dyall.dimension(self.a, target)
            check(d <= self.limit, 'external sector exceeds max_dim')
            rows += d*count
            layout.append((hs, vs, ops, target))
            largest_source = max(largest_source, len(ops)*(d*self.m+count*len(free)))
        _limit(64*count*len(free)*(nh+nv), self.cap, 'external orbital indices')
        # Flatten in retained-label-major, free-label-minor order for batched GEMM.
        axes = list(np.meshgrid(*rest, free, indexing='ij'))
        indices = np.stack([axes[-1]]+axes[:-1], axis=-1).reshape(-1, len(spaces))
        ih, iv = indices[:, :nh], indices[:, nh:]
        keep = indices[::len(free), 1:]
        nh_ret = max(0, nh-1)
        delta = self.eps[keep[:, nh_ret:]].sum(axis=1)-self.eps[keep[:, :nh_ret]].sum(axis=1)
        offset = (-1 if nh else 1)*self.eps[free]
        return layout, rows, largest_source, ih, iv, offset, delta, scale

    def source(self, nh, nv, order, *, compact=False):
        layout, rows, largest_source, ih, iv, offset, delta, scale = self.layout(nh, nv)
        if not layout:
            return None
        count, nf = len(delta), len(offset)
        ncols = nf*self.m
        width = order*ncols
        size = self.c.dtype.itemsize
        _limit(_workspace(rows, width, self.m, largest_source, size, compact), self.cap, 'Krylov workspace')
        chunks, start = [], 0
        b = np.empty((rows, ncols), dtype=self.c.dtype)
        for hs, vs, ops, target in layout:
            block = self.operator(target)
            img = dyall.apply_strings(self.a, self.occ, target, ops, self.c)
            plan = dyall.plans(self.a, self.p, hs, vs, ops, np)
            coeff = dyall.coefficients(self.fc, self.g, ih, iv, plan, len(ops), np)
            value = (coeff @ img.reshape(len(ops), -1)).reshape(count, nf, len(block), self.m)
            end = start+count*len(block)
            b[start:end] = value.transpose(0, 2, 1, 3).reshape(-1, ncols)/scale
            chunks.append((slice(start, end), block))
            start = end
        return b, chunks, delta, offset

    def pair(self, s):
        """Exact closed-shell 2h2p scalar with ordered spatial orbitals."""
        p, j = self.p, self.p+self.a
        v = self.g[j:, :p, j:, :p]
        h, a = self.eps[:p], self.eps[j:]
        _limit(64*v.size, self.cap, '2h2p tensor')
        single = a[:, None]-h
        d = single[:, :, None, None]+single[None, None, :, :]
        weight = v*(2*v-v.transpose(2, 1, 0, 3))
        f = np.divide(-np.expm1(-s*d*d), d, out=np.zeros_like(d), where=d != 0)
        c = -(weight*f).sum()
        stats = self.m*np.array([weight.sum(), (weight*np.exp(-s*d*d)).sum(), (weight*f*f).sum()])
        return np.eye(self.m)*c, stats


def _apply(chunks, delta, x):
    """Action of D0, excluding the free orbital's energy."""
    out = np.empty_like(x)
    for sl, op in chunks:
        arr = x[sl].reshape(len(delta), len(op), -1)
        if isinstance(op, np.ndarray):
            y = op @ arr
        else:
            z = arr.transpose(1, 0, 2).reshape(len(op), -1)
            y = (op @ z).reshape(len(op), len(delta), -1).transpose(1, 0, 2)
        out[sl] = (y+delta[:, None, None]*arr).reshape(-1, x.shape[1])
    return out


def assemble(data, max_dim=2500, max_mib=1024.):
    """Dense derivative fixtures by class (A, D0, B, offset), in the input gauge.

    The exact 2h2p scalar lies outside this mapping. For finite differences
    transport orbital and determinant frames as well as model columns.
    """
    ref = _Model(**data, max_dim=max_dim, max_mib=max_mib)
    a = (ref.u*ref.e) @ ref.u.conj().T
    out = {}
    used = 0
    for nh, nv in ref.classes():
        src = ref.source(nh, nv, 1)
        if src is None:
            continue
        b, chunks, delta, offset = src
        used += 8*len(b)**2+b.nbytes
        _limit(used+16*len(b)**2, ref.cap, 'dense derivative fixture')
        d = _apply(chunks, delta, np.eye(len(b)))
        b = (b.reshape(-1, ref.m) @ ref.u.conj().T).reshape(b.shape)
        out[f'{nh}h{nv}p'] = (a, d, b, offset)
    return out


def _active_moments(phi, op, e, nt):
    """Return Phi^H Lambda^t(Phi), with Lambda(X)=H_act X-X A."""
    d, nops, m = phi.shape
    p = phi.reshape(d, -1)
    q = p
    roots = np.tile(e, nops)
    moments = []
    for t in range(nt):
        if t:
            q = op @ q-q*roots
        val = (p.conj().T @ q).reshape(nops, m, nops, m).transpose(0, 2, 1, 3)
        moments.append(val.reshape(nops*nops, m*m))
    return moments


def _separate(moments, coeff, delta, active, m, right_coeff=None):
    """Binomial expansion of the retained scalar shifts. Two equivalent GEMM orders."""
    nr, nf, nop = coeff.shape
    nt = len(moments)
    if right_coeff is None:
        right_coeff = coeff
    if nf*nop > 2*m*m*(nf+nop):
        # Contract both active labels before reducing the retained space.
        # This avoids an (nf*nop)^2 temporary for large active operator sets.
        powers = np.vstack([np.ones_like(delta), np.multiply.accumulate(
            np.broadcast_to(delta, (nt-1, nr)), axis=0)])
        left = coeff.reshape(nr*nf, nop)
        right = right_coeff.transpose(0, 2, 1)
        for t in range(nt):
            a = active[t].reshape(nop, nop, m, m).transpose(0, 2, 3, 1)
            temp = left @ a.reshape(nop, -1)
            folded = temp.reshape(nr, nf*m*m, nop) @ right
            summed = powers[:nt-t] @ folded.reshape(nr, -1)
            bins = np.array([comb(j, t) for j in range(t, nt)])
            block = summed.reshape(nt-t, nf, m, m, nf).swapaxes(3, 4)
            moments[t:] += bins[:, None, None]*block.reshape(nt-t, nf*m, nf*m)
    else:
        # Sum all retained labels first. Batch the remaining t powers in one product.
        v = coeff.reshape(nr, nf*nop)
        weighted = right_coeff.reshape(nr, nf*nop)
        stacked = np.hstack(active)
        for p in range(nt):
            if p:
                weighted = weighted*delta[:, None]
            pair = (v.T @ weighted).reshape(nf, nop, nf, nop).transpose(0, 2, 1, 3)
            raw = pair.reshape(nf*nf, nop*nop) @ stacked[:, :(nt-p)*m*m]
            block = raw.reshape(nf, nf, nt-p, m, m).transpose(2, 0, 3, 1, 4)
            bins = np.array([comb(j, p) for j in range(p, nt)])
            moments[p:] += bins[:, None, None]*block.reshape(nt-p, nf*m, nf*m)


def _direct(moments, coeff, delta, phi, op, e, tile):
    """Retain only two powers of the physical source at a time."""
    nr, nf, nop = coeff.shape
    width, d = nf*len(e), len(op)
    shift = np.tile(e, nf)
    for j in range(0, nr, tile):
        v, gap = coeff[j:j+tile], delta[j:j+tile]
        x = (v.reshape(-1, nop) @ phi.reshape(nop, -1)).reshape(len(v), nf, d, -1)
        z = x.transpose(2, 0, 1, 3).reshape(d, -1)
        left = z.reshape(-1, width).conj().T
        steps = (gap[:, None]-shift).ravel()
        for t in range(len(moments)):
            if t:
                z = op @ z+z*steps
            moments[t] += left @ z.reshape(-1, width)


def _spin_trace(ref, groups, ih, iv, delta, nf, nt, moments):
    """For triples, the spin sum is identical for either active-spin direction.

    With direct/exchange coefficients D,E the three compatible external
    spin words contribute (D-E)^2, D^2 and E^2. Including 1/2 for the
    ordered pair, this is [(D+E)^2+3(D-E)^2]/4 as a Gram bilinear form.
    """
    tic = perf_counter()
    u = np.arange(ref.p, ref.p+ref.a)
    a, i = iv[:, :1], ih[:, :1]
    if iv.shape[1] == 2:
        b = iv[:, 1:]
        direct, exchange = ref.g[a, i, b, u], ref.g[a, u, b, i]
    else:
        j = ih[:, 1:]
        direct, exchange = ref.g[a, i, u, j], ref.g[a, j, u, i]
    if iv.shape[1] == 2:
        # Both virtual labels are retained. Swapping them interchanges D
        # and E at unchanged delta, so sum_r D^T (2D-E) gives the same bilinear.
        v = direct.reshape(len(delta), nf, ref.a)
        right = (2*direct-exchange).reshape(v.shape)
    else:
        v = np.concatenate((.5*(direct+exchange), (.5*sqrt(3.))*(direct-exchange)))
        v = v.reshape(2*len(delta), nf, ref.a)
        delta = np.tile(delta, 2)
        right = v
    pack_s, active_s = perf_counter()-tic, 0.
    combined = None
    for (target, ops), cases in groups.items():
        check(len(cases) == 3 and len(ops) == ref.a, 'unexpected active spin list')
        tic = perf_counter()
        op = ref.operator(target)
        img = dyall.apply_strings(ref.a, ref.occ, target, ops, ref.c)
        pack_s += perf_counter()-tic
        tic = perf_counter()
        active = _active_moments(img.transpose(1, 0, 2), op, ref.e, nt)
        if combined is None:
            combined = active
        else:
            for p, q in zip(combined, active):
                p += q
        active_s += perf_counter()-tic
    _separate(moments, v, delta, combined, ref.m, right_coeff=right)
    return pack_s, active_s


def _moments(ref, nh, nv, order, eta, s):
    """Compute the same projected problem without the tall Krylov matrix."""
    start = perf_counter()
    layout, rows, _, ih, iv, offset, delta, scale = ref.layout(nh, nv)
    if not layout:
        return None
    nf, nr, m, nt = len(offset), len(delta), ref.m, 2*order
    width = nf*m
    size = ref.c.dtype.itemsize
    _limit(size*(nt+12*order**2)*width**2, ref.cap, 'projected pencil')
    moments = np.zeros((nt, width, width), dtype=ref.c.dtype)
    # Operators and the determinant block depend only on the target counts here.
    groups = {}
    for hs, vs, ops, target in layout:
        groups.setdefault((target, ops), []).append((hs, vs))
    pack_s = active_s = 0.
    path = []
    if nh+nv == 3:
        size3 = size*(6*nr*nf*ref.a+2*nt*(ref.a*m)**2)
        if nf*ref.a > 2*m*m*(nf+ref.a):
            size3 += size*m*m*2*nr*nf*(ref.a+nf)
        else:
            size3 += size*3*(nf*ref.a)**2
        if size3 < ref.cap/2:
            path.append('spin_trace')
            pack_s, active_s = _spin_trace(ref, groups, ih, iv, delta, nf, nt, moments)
            groups = {}
    for (target, ops), cases in groups.items():
        d = dyall.dimension(ref.a, target)
        nop = len(ops)
        _limit(size*(5*nop*d*m+3*nr*nf*nop), ref.cap, 'active operator images')
        t0 = perf_counter()
        op = ref.operator(target)
        img = dyall.apply_strings(ref.a, ref.occ, target, ops, ref.c)
        # Both branches compute M_j=B^H L0^j B. Only the contraction order differs.
        temporary = size*(nt*(m*nop)**2+3*(nf*nop)**2)
        if nf*nop > 2*m*m*(nf+nop):
            temporary = size*m*m*(nt*nop*nop+nr*nf*(nop+nf))
        factor = nr > 1 and nop < nr*nf*len(cases) and temporary < ref.cap/2
        path.append('binomial' if factor else 'tiled')
        pack_s += perf_counter()-t0
        if factor:
            tic = perf_counter()
            active = _active_moments(img.transpose(1, 0, 2), op, ref.e, nt)
            active_s += perf_counter()-tic
        for hs, vs in cases:
            tic = perf_counter()
            plan = dyall.plans(ref.a, ref.p, hs, vs, ops, np)
            v = dyall.coefficients(ref.fc, ref.g, ih, iv, plan, nop, np).reshape(nr, nf, nop)/scale
            pack_s += perf_counter()-tic
            if factor:
                _separate(moments, v, delta, active, m)
            else:
                tile = int(min(64*2**20, ref.cap/2)//(5*size*d*width))
                check(tile >= 1, 'insufficient workspace for one moment tile')
                _direct(moments, v, delta, img, op, ref.e, tile)
        if factor:
            del active
    assembled = perf_counter()
    timing = {}
    matrix, stats, rcond = _pencil(moments, ref.e, offset, order, eta, s, timing=timing)
    elapsed = timing['spectrum_s']
    end = perf_counter()-elapsed
    k = order*width
    omitted = np.trace(moments[0]).real-stats[0]
    profile = dict(rows=rows, columns=k, backend='moments', path=path,
                   source_s=pack_s, moments_s=assembled-start-pack_s, active_moments_s=active_s,
                   project_s=end-assembled, spectrum_s=elapsed, rcond=float(rcond),
                   omitted_source2_Eh2=max(0., float(omitted)))
    return matrix, stats, profile


def _pencil(moments, e, offset, order, eta, s, *, timing=None):
    """Assemble an augmented pencil and solve, given M_j=B^H L0^j B for j<2*order."""
    nf, width = len(offset), len(e)*len(offset)
    check(moments.shape == (2*order, width, width), 'invalid moment dimensions')
    # G_{p,q+1}+(G_{pq} Abar - Abar G_{pq}) = G_{p+1,q}
    roots = np.tile(e, nf)
    diff = roots[None, :]-roots[:, None]
    k = order*width
    gram = np.empty((k, k), dtype=moments.dtype)
    h = np.empty_like(gram)
    row = moments
    for p in range(order):
        sel = slice(p*width, (p+1)*width)
        gram[sel] = row[:order].transpose(1, 0, 2).reshape(width, k)
        h[sel] = row[1:order+1].transpose(1, 0, 2).reshape(width, k)
        if p+1 < order:
            row = row[1:]+row[:-1]*diff
    drive = gram[:, :width].copy()
    gram.flat[::k+1] += eta**2
    # Center the pencil numerically. Restore the scalar before forming gaps.
    origin = e[0]
    h += gram*(np.tile(roots, order)-origin)
    # Diagonal equilibration changes no subspace. Cholesky is never rank-truncated.
    gram = (gram+gram.conj().T)*.5
    norm = np.sqrt(np.maximum(gram.diagonal().real, eta**2))
    inv = 1./norm
    scaled = (gram*inv)*inv[:, None]
    chol = np.linalg.cholesky(scaled)
    rcond, info = get_lapack_funcs('pocon', (chol,))(chol, np.linalg.norm(scaled, 1), uplo='L')
    if info or rcond < 1.e-13:
        raise np.linalg.LinAlgError('ill-conditioned moment projection')

    def solve_lower(y):
        return solve_triangular(chol, inv[:, None]*y, lower=True, check_finite=False)

    d = solve_lower(solve_lower(h).conj().T).conj().T
    drive = solve_lower(drive)
    end = perf_counter()
    matrix, stats = _finish(d, drive, e-origin, offset, s)
    if timing is not None:
        timing['spectrum_s'] = perf_counter()-end
    return matrix, stats, float(rcond)


def _finish(h, drive, e, offset, s):
    w, t = np.linalg.eigh(.5*(h+h.conj().T))
    v = (t.conj().T @ drive).reshape(-1, len(e))
    gap = (w[:, None, None]+offset[None, :, None]-e).reshape(-1, len(e))
    corr, stats = dyall.contract(gap, v, s, np, False, None)
    return -.5*(corr+corr.conj().T), stats


def _compact_project(src, e, order, eta, s):
    """Eliminate undriven columns exactly within each auxiliary energy block.

    In the model eigenbasis, Z_i contains all powers and labels of root i.
    If Z_i^H = Q_i R_i, an auxiliary rotation changes Z_i to [R_i^H, 0].
    The zero columns couple to neither the physical rows nor the source,
    since the auxiliary Hamiltonian is E_i I in this block. Retain *all*
    rows of R_i even for a rank-deficient source. The external offsets
    still act on the original columns of B, not on the compressed index.
    """
    b, chunks, delta, offset = src
    rows, cols = b.shape
    m = len(e)
    check(rows < order*len(offset) and cols == m*len(offset), 'expected wide Krylov block')
    z = np.empty((rows, order*cols), dtype=b.dtype)
    z[:, :cols] = b
    roots = np.tile(e, len(offset))
    for j in range(cols, order*cols, cols):
        prev = z[:, j-cols:j]
        z[:, j:j+cols] = _apply(chunks, delta, prev)-prev*roots
    k = rows*m
    pad = np.zeros((rows+k, k), dtype=b.dtype)
    for i in range(m):
        r = np.linalg.qr(z[:, i::m].conj().T, mode='r')
        pad[:rows, i*rows:(i+1)*rows] = r.conj().T
    np.fill_diagonal(pad[rows:], eta)
    q, _ = np.linalg.qr(pad, mode='reduced')
    y, f = q[:rows], q[rows:]
    h = y.conj().T @ _apply(chunks, delta, y)
    h += f.conj().T @ (np.repeat(e, rows)[:, None]*f)
    corr, stats = _finish(h, y.conj().T @ b, e, offset, s)
    return corr, stats, dict(rows=rows, columns=k, original_columns=order*cols, backend='compact_qr',
                             omitted_source2_Eh2=max(0., float(np.vdot(b, b).real-stats[0])))


def _project(src, e, order, eta, s):
    b, chunks, delta, offset = src
    timer = perf_counter()
    rows, cols = b.shape
    k = order*cols
    a = np.tile(e, len(offset))
    pad = np.empty((rows+k, k), dtype=b.dtype, order='F')
    pad[:rows, :cols] = b
    for j in range(cols, k, cols):
        prev = pad[:rows, j-cols:j]
        pad[:rows, j:j+cols] = _apply(chunks, delta, prev)-prev*a
    pad[rows:] = eta*np.eye(k)
    toc = perf_counter()
    q, _ = np.linalg.qr(pad, mode='reduced')
    del pad
    y, f = q[:rows], q[rows:]
    after_qr = perf_counter()
    h = y.conj().T @ _apply(chunks, delta, y)
    h += f.conj().T @ (np.tile(a, order)[:, None]*f)
    drive = y.conj().T @ b
    before_eig = perf_counter()
    corr, stats = _finish(h, drive, e, offset, s)
    physical = float(np.vdot(b, b).real)
    log = dict(rows=rows, columns=k, backend='qr', krylov_s=toc-timer, qr_s=after_qr-toc,
               project_s=before_eig-after_qr, spectrum_s=perf_counter()-before_eig,
               omitted_source2_Eh2=max(0., physical-float(stats[0])))
    return corr, stats, log


def solve(h, eri, nclosed, nact, nelec, enuc, ci, *, order=3, eta=1.e-5,
          s=100., max_dim=2500, max_mib=1024., backend='qr'):
    """PT2 in an augmented spatial block Krylov space, arrays in the input model gauge."""
    start = perf_counter()
    check(backend in ('qr', 'moments'), 'expected qr or moments')
    orders(order, 0, 1)
    check(0 < s < np.inf and 0 < eta < np.inf and 0 < max_mib < np.inf,
          'invalid damping, QR augmentation or workspace limit')
    ref = _Model(h, eri, nclosed, nact, nelec, enuc, ci, max_dim, max_mib)
    u, e = ref.u, ref.e
    prepare_s = perf_counter()-start
    sectors, diagnostics, profile = {}, {}, {}
    for nh, nv in ref.classes():
        begin = perf_counter()
        depth = orders(order, nh, nv)
        projected, recovery = None, None
        if backend == 'moments':
            try:
                projected = _moments(ref, nh, nv, depth, eta, s)
            except np.linalg.LinAlgError as err:
                recovery = str(err)
        if projected is None:
            src = ref.source(nh, nv, depth)
            if src is None:
                continue
            pack = perf_counter()
            matrix, trace, info = _project(src, e, depth, eta, s)
            info.update(source_s=pack-begin, recovery=recovery)
            del src
        else:
            matrix, trace, info = projected
        label = f'{nh}h{nv}p'
        sectors[label] = u @ matrix @ u.conj().T
        diagnostics[label] = trace
        profile[label] = dict(order=depth, total_s=perf_counter()-begin, **info)
    if len(ref.holes) and len(ref.particles):
        sectors['2h2p'], diagnostics['2h2p'] = ref.pair(s)
    h0 = (u*e) @ u.conj().T + ref.ecore*np.eye(ref.m)
    correction = sum(sectors.values(), np.zeros_like(h0))
    heff = h0+correction
    energies, vectors = np.linalg.eigh(heff)
    total = sum(diagnostics.values(), np.zeros(3))
    check(np.isfinite(heff).all() and np.isfinite(total).all(), 'nonfinite Krylov solution')
    return dict(heff=heff, h0=h0, delta=correction, energies=energies, vectors=vectors,
                sectors=sectors, diagnostics=diagnostics, profile=profile, s=s, eta=eta,
                order=order, residual=ref.residual, coupling_norm=float(np.sqrt(total[0])),
                damped_fraction=float(total[1]/total[0]) if total[0] else 0.,
                damped_weight=float(total[1]), amplitude_norm=float(np.sqrt(total[2])),
                prepare_s=prepare_s, seconds=perf_counter()-start)
