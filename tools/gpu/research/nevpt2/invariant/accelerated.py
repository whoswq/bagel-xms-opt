"""Two-sided moment contraction for spin-scalar Krylov Dyall PT2.

Only the contraction order depends on the size and workspace. The columns,
auxiliary model and number of moments are fixed by the caller. A conditioned
small generalized eigenproblem stays on the CPU. No GPU is required by default.
"""
from functools import lru_cache
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

import dyall
from dyall import check
from scalar import krylov as ref


def _images(xp, a, occ, target, ops, c):
    if xp is not np and len(ops) * len(c) > 80000 and np.isrealobj(c) and a <= 16:
        return dyall.device_images(a, occ, target, ops, c, xp)
    return xp.asarray(dyall.apply_strings(a, occ, target, ops, c, xp))


@lru_cache(maxsize=8)
def _structure(a, occ, target, ops):
    """CSR topology for applying external coefficients before expanding the source."""
    rows, i, ph = dyall.cached_action(a, occ, target, ops)
    d = dyall.dimension(a, target)
    perm = np.argsort(rows % d, kind='stable')
    ptr = np.zeros(d + 1, dtype=np.int32)
    ptr[1:] = np.cumsum(np.bincount(rows % d, minlength=d))
    return i[perm], ph[perm], (rows[perm] // d).astype(np.int32), ptr


def _sparse_image(a, occ, target, ops, c):
    from scipy.sparse import csr_matrix

    i, sign, col, ptr = _structure(a, occ, target, ops)
    return [csr_matrix((sign * root[i], col, ptr), shape=(len(ptr) - 1, len(ops))) for root in c.T]


@lru_cache(maxsize=1)
def _spin_kernel(xp):
    return xp.RawKernel(Path(__file__).with_name('spin_action.cu').read_text(), 'spin_action')


@lru_cache(maxsize=24)
def _same_spin_links(a, n):
    """The two-body Slater-Condon rule discards exactly the forbidden links."""
    bits = dyall.strings(a, (n, 0))
    size = len(bits)
    d = 1 + n * (a - n) + comb(n, 2) * comb(a - n, 2)
    if size < 128 or 4 * d > 3 * size or size > 2048:
        return None
    xor = np.bitwise_xor.outer(bits, bits)
    cnt = np.zeros_like(xor, dtype=np.int8)
    for _ in range(5):
        cnt += xor != 0
        xor &= xor - 1
    return np.nonzero(cnt <= 4)[1].astype(np.int32).reshape(size, d)


def _device_links(op):
    args = []
    xp = op.xp
    for mat, n in zip((op.left, op.right), op.counts):
        indices = _same_spin_links(op.nact, n)
        if indices is None:
            args.extend((xp.ascontiguousarray(mat), xp.empty(1, dtype=xp.int32), np.int32(len(mat))))
        else:
            j = xp.asarray(indices)
            args.extend((mat[xp.arange(len(mat))[:, None], j], j, np.int32(j.shape[1])))
    return tuple(args)


def _action(op, q, shift):
    """Matrix-free real CUDA path. The generic CSR/GEMM path also supports complex models."""
    if (
        isinstance(op, dyall.SpinHamiltonian)
        and op.xp is not np
        and q.dtype == np.float64
        and op.mixed.indices.dtype == np.int32
        and q.size < 2**31
        and op.mixed.nnz < 2**31
        and q.shape[1] <= 65535 * 32
    ):
        xp = op.xp
        lanes = min(32, max(4, 1 << (q.shape[1] - 1).bit_length()))
        y = xp.empty(q.shape, dtype=q.dtype)
        grid = ((len(op) * lanes + 127) // 128, (q.shape[1] + lanes - 1) // lanes)
        if not hasattr(op, 'links'):
            op.links = _device_links(op)
        args = (op.mixed.data, op.mixed.indices, *op.links, xp.ascontiguousarray(q), y)
        dims = map(np.int32, (op.n, op.m, q.shape[1], op.mixed.nnz // len(op), lanes))
        _spin_kernel(xp)(grid, (128,), (*args, *dims, np.float64(shift)))
        return y
    return op @ q + shift * q


def _moments(q, op, count, origin):
    """Q†(H-origin)^j Q from pairs of neighboring powers. Needs only count/2 H actions."""
    for _ in range(count // 2):
        yield q.conj().T @ q
        p = _action(op, q, -origin)
        yield q.conj().T @ p
        q = p


def _unshift(centered, delta, m):
    """Convert a common center back to the right action of A."""
    nt, n, _ = centered.shape
    result = centered.copy()
    shifts = np.tile(delta, n // m)
    powers = [shifts]
    for _ in range(1, nt):
        powers.append(shifts * powers[-1])
    for j in range(1, nt):
        for l in range(j):
            result[j] += centered[l] * (comb(j, l) * powers[j - l - 1])
    return result


def _project_external(xp, active, v, delta, m, nt):
    """Use a three-GEMM ordering when the operator axis exceeds the orbital axis.

    Keep the operator and free orbital on different contractions, avoiding
    a Gram of width nfree*nop. Small powers of delta are shared across t.
    """
    nr, nf, no = v.shape
    p = v.reshape(-1, no)
    flat = v.transpose(1, 0, 2).reshape(nf, -1)
    w = xp.empty((nt, nf, nr * no), dtype=v.dtype)
    w[0] = flat
    for k in range(1, nt):
        w[k] = (w[k - 1].reshape(nf, nr, no) * delta[None, :, None]).reshape(nf, -1)
    if xp is not np and nt * nr * nf * no * m * m < 2000000:
        # Fuse the operator-pair and external powers into two GEMMs.
        t = xp.stack(active).reshape(nt, no, m, no, m).transpose(1, 3, 0, 2, 4).reshape(no, -1)
        tmp = (p @ t).reshape(nr, nf, no, nt, m, m).transpose(0, 2, 3, 1, 5, 4)
        val = w.reshape(nt * nf, -1) @ tmp.reshape(nr * no, -1)
        z = val.reshape(nt, nf, nt, nf, m, m).transpose(0, 2, 1, 4, 3, 5).conj()
        return (xp.asarray(_binomial(nt)) @ z.reshape(nt * nt, -1)).reshape(nt, nf * m, nf * m)
    out = xp.zeros((nt, nf, nf, m, m), dtype=active[0].dtype)
    for k, a in enumerate(active):
        t = a.reshape(no, m, no, m).transpose(0, 2, 1, 3).reshape(no, -1)
        inter = (p @ t).reshape(nr, nf, no, m, m).transpose(0, 2, 1, 3, 4)
        tmp = (w[: nt - k].reshape(-1, nr * no) @ inter.reshape(nr * no, -1)).reshape(nt - k, nf, nf, m, m)
        # Interchange (operator,root) pairs in the Hermitian active Gram.
        tmp = tmp.transpose(0, 1, 2, 4, 3).conj()
        out[k:] += tmp * xp.asarray([comb(k + j, k) for j in range(nt - k)])[:, None, None, None, None]
    return out.transpose(0, 1, 3, 2, 4).reshape(nt, nf * m, nf * m)


@lru_cache(maxsize=16)
def _binomial(nt):
    table = np.zeros((nt, nt, nt))
    for j in range(nt):
        for u in range(j + 1):
            table[j, u, j - u] = comb(j, u)
    return table.reshape(nt, -1)


def _factor(xp, active, v, delta, m, nt):
    nr, nf, no = v.shape
    # Free labels on both sides, shift power on the contracted external row.
    left = v.reshape(nr, nf * no)
    right = left
    a = xp.stack(active).reshape(nt, no, m, no, m).transpose(1, 3, 0, 2, 4).reshape(no * no, -1)
    # Form all small shift Grams and reduce their anti-diagonals in one GEMM.
    work = nt * ((nf * no) ** 2 + nr * nf * no + nt * (nf * m) ** 2) * v.dtype.itemsize
    if work < 24 * 2**20:
        powtab = xp.arange(nt)
        weighted = (delta[:, None] ** powtab[None, :])[:, :, None] * left[:, None, :]
        gram = (left.T @ weighted.reshape(nr, -1)).reshape(nf, no, nt, nf, no)
        pairs = gram.transpose(2, 0, 3, 1, 4).reshape(nt * nf * nf, -1)
        z = (pairs @ a).reshape(nt, nf, nf, nt, m, m).transpose(0, 3, 1, 4, 2, 5)
        return (xp.asarray(_binomial(nt)) @ z.reshape(nt * nt, -1)).reshape(nt, nf * m, nf * m)
    result = xp.zeros((nt, nf, nf, m, m), dtype=a.dtype)
    for p in range(nt):
        if p:
            right = right * delta[:, None]
        w = (left.T @ right).reshape(nf, no, nf, no).transpose(0, 2, 1, 3).reshape(nf * nf, no * no)
        t = (w @ a[:, : (nt - p) * m * m]).reshape(nf, nf, nt - p, m, m).transpose(2, 0, 1, 3, 4)
        result[p:] += t * xp.asarray([comb(p + j, p) for j in range(nt - p)])[:, None, None, None, None]
    return result.transpose(0, 1, 3, 2, 4).reshape(nt, nf * m, nf * m)


def _source(xp, img, op, v, delta, m, nt, origin, cap):
    nr, nf, no = v.shape
    d = len(op)
    sparse = isinstance(img, list)
    dtype = img[0].dtype if sparse else img.dtype
    step = min(nr, int(min(256 * 2**20, cap // 2) // (6 * d * nf * m * dtype.itemsize)))
    check(step >= 1, 'insufficient space for one source tile')
    out = xp.zeros((nt, nf * m, nf * m), dtype=dtype)
    for i in range(0, nr, step):
        vs = v[i : i + step]
        if sparse:
            q = np.stack([x @ vs.reshape(-1, no).T for x in img], axis=2).reshape(d, -1)
        else:
            b = vs.reshape(-1, no) @ img
            q = xp.ascontiguousarray(b.reshape(len(vs), nf, d, m).transpose(2, 0, 1, 3)).reshape(d, -1)
        shift = delta[i : i + step] - origin
        for k in range(0, nt, 2):
            a = q.reshape(-1, nf * m)
            out[k] += a.conj().T @ a
            q = (
                _action(op, q, float(shift[0]))
                if len(vs) == 1
                else _action(op, q, 0.0) + (q.reshape(d, len(vs), -1) * shift[None, :, None]).reshape(q.shape)
            )
            out[k + 1] += a.conj().T @ q.reshape(-1, nf * m)
    return out


class _Problem(ref._Model):
    def __init__(self, data, max_dim, max_mib, xp):
        self.xp = xp
        self.limit = max_dim
        self.cap = max_mib * 2**20
        self.n = len(data['h'])
        o = int(data['nclosed'] + data['nact'])
        ref._limit(24 * (self.n * o) ** 2, self.cap, 'integrals')
        (
            self.p,
            self.a,
            self.occ,
            self.fc,
            self.g,
            self.eps,
            self.ecore,
            cas,
            self.ga,
            self.c,
            self.e,
            self.u,
            self.residual,
        ) = dyall.prepare(**data, max_dim=max_dim, xp=xp, contraction='shared')
        self.fc = xp.asarray(self.fc)
        self.ha = dyall._host(self.fc[self.p : o, self.p : o])
        self.holes, self.particles = np.arange(self.p), np.arange(o, self.n)
        self.m = len(self.e)
        self.ops = {self.occ: cas}
        self.paired = False
        self.singlet = False
        self.ladder = None
        if self.occ[0] == self.occ[1]:
            t = self.c.reshape(comb(self.a, self.occ[0]), -1, self.m)
            self.paired = np.array_equal(t, t.swapaxes(0, 1)) or np.array_equal(t, -t.swapaxes(0, 1))
            n = self.occ[0]
            if self.paired and np.array_equal(t, t.swapaxes(0, 1)) and 0 < n < self.a:
                raise_ops = tuple(((i,), (self.a + i,)) for i in range(self.a))
                up = dyall.apply_strings(self.a, self.occ, (n + 1, n - 1), raise_ops, self.c, xp)
                self.ladder = float(np.linalg.norm(dyall._host(up.sum(axis=0))))
                self.singlet = self.ladder < 1.0e-10

    def operator(self, target):
        xp = self.xp
        if target not in self.ops:
            self.ops[target] = dyall.SpinHamiltonian(self.ha, self.ga, target, self.limit, xp)
        op = self.ops[target]
        if not isinstance(op, xp.ndarray) and len(op) <= 512:
            self.ops[target] = op = self._form(op) if xp is np else op @ xp.eye(len(op))
        if isinstance(op, dyall.SpinHamiltonian):
            op.nact, op.counts = self.a, target
        return op

    def particle_hole(self, ih, iv, delta, nr, nf, nt, center):
        """Rank-zero and rank-one spin tensors for S=0, M=0.

        One sequence of Hamiltonian actions on E_alpha C supplies both Gram
        sequences. Transposing the string pair supplies E_beta C. The vector
        channel combines its three equivalent spherical components.
        """
        xp, m, a = self.xp, self.m, self.a
        op = self.operator(self.occ)
        ns = comb(a, self.occ[0])
        ops = (((), ()),) + tuple(((i,), (j,)) for i in range(a) for j in range(a))
        no = len(ops)
        img = _images(xp, a, self.occ, self.occ, ops, self.c)
        q = xp.ascontiguousarray(xp.asarray(img).transpose(1, 0, 2)).reshape(len(op), -1)

        def parity(x):
            y = x.reshape(ns, ns, -1).transpose(1, 0, 2).reshape(x.shape)
            return (x + y) * 0.5, (x - y) * 0.5

        scalar, vector = [], []
        for _ in range(nt // 2):
            even, odd = parity(q)
            p = _action(op, q, -center)
            for seq, x in ((scalar, even), (vector, odd)):
                seq.extend((x.conj().T @ x, x.conj().T @ p))
            q = p
        u = xp.arange(self.p, self.p + a)
        i, v = ih[:, :, None], iv[:, :, None]
        direct = self.g[v, i, u[None, :, None], u[None, None, :]]
        exchange = self.g[v, u[None, None, :], u[None, :, None], i]
        one = self.fc[iv, ih]

        def coeff(x, t):
            return xp.concatenate((x, t.reshape(nr * nf, -1)), axis=1).reshape(nr, nf, no)

        sc = coeff(one, 2 * direct - exchange)
        vec = coeff(xp.zeros_like(one), exchange)
        return 2 * _project_external(xp, scalar, sc, delta, m, nt) + 6 * _project_external(
            xp, vector, vec, delta, m, nt
        )

    def pair(self, s):
        xp = self.xp
        p, j = self.p, self.p + self.a
        f = self.g[j:, :p, j:, :p]
        ref._limit(64 * f.size, self.cap, 'pair tensor')
        t = self.eps[j:, None] - self.eps[None, :p]
        t = xp.asarray(t)
        d = t[:, :, None, None] + t[None, None, :, :]
        w = f * (2 * f - f.transpose(2, 1, 0, 3))
        y = -xp.expm1(-s * d * d) / xp.where(d == 0, 1.0, d)
        v = dyall._host(xp.stack([(w * y).sum(), w.sum(), (w * xp.exp(-s * d * d)).sum(), (w * y * y).sum()]))
        return -np.eye(self.m) * v[0], self.m * v[1:]

    def sector(self, nh, nv, order, eta, s, compact):
        xp = self.xp
        layout, rows, largest, ih, iv, offset, delta, scale = self.layout(nh, nv)
        if not layout:
            return None
        nf, nr, m, nt = len(offset), len(delta), self.m, 2 * order
        size = self.c.dtype.itemsize
        if compact and xp is np and rows < order * nf:
            needed = ref._workspace(rows, order * nf * m, m, largest, size, True)
            if needed <= self.cap:
                src = self.source(nh, nv, order, compact=True)
                return ref._compact_project(src, self.e, order, eta, s)
        ref._limit(size * (nt + 12 * order**2) * (nf * m) ** 2, self.cap, 'small eigenproblem')
        profile = dict(rows=rows, columns=order * nf * m, paths=[], images=0, applications=0)
        groups = {}
        reduce_spin = self.spin_reduce and self.singlet and nh + nv == 2
        for h, v, ops, target in layout:
            if self.paired and (h + v)[0] != 0:
                continue
            if reduce_spin and target[0] != target[1]:
                continue
            mult = 2 if self.paired else 1
            groups.setdefault((target, ops), []).append((h, v, mult))
        common = xp.zeros((nt, nf * m, nf * m), dtype=self.c.dtype)
        ih, iv, delta = map(xp.asarray, (ih, iv, delta))
        center = float(self.e.mean())
        no = self.a**2 + 1
        tmp = size * (8 * no * len(self.c) * m + 4 * nt * ((no * m) ** 2 + nr * nf * no))
        if nh == nv == 1 and self.singlet and no < nr * nf and tmp < self.cap:
            common = self.particle_hole(ih, iv, delta, nr, nf, nt, center)
            profile.update(paths=['singlet'], images=1, applications=order)
            groups = {}
        if nh + nv == 3:
            # Sum the three spin words analytically. For a parity eigenstate,
            # both one-fermion active Gram sequences are identical.
            u = xp.arange(self.p, self.p + self.a)
            a, i = iv[:, :1], ih[:, :1]
            if nv == 2:
                b = iv[:, 1:]
                direct, exchange = self.g[a, i, b, u], self.g[a, u, b, i]
            else:
                j = ih[:, 1:]
                direct, exchange = self.g[a, i, u, j], self.g[a, j, u, i]
            v = xp.concatenate((0.5 * (direct + exchange), (0.5 * 3.0**0.5) * (direct - exchange)))
            v = v.reshape(2 * nr, nf, self.a)
            merged = None
            for target, ops in groups:
                op = self.operator(target)
                img = _images(xp, self.a, self.occ, target, ops, self.c)
                q = xp.ascontiguousarray(img.transpose(1, 0, 2)).reshape(len(op), -1)
                parts = list(_moments(q, op, nt, center))
                profile['images'] += 1
                profile['applications'] += order
                if self.paired:
                    merged = [2 * p for p in parts]
                    break
                merged = parts if merged is None else [p + q for p, q in zip(merged, parts)]
            common = _factor(xp, merged, v, xp.tile(delta, 2), m, nt)
            profile['paths'].append('trace')
            groups = {}
        for (target, ops), cases in groups.items():
            no, d = len(ops), dyall.dimension(self.a, target)
            ref._limit(size * (4 * no * d * m + 3 * nr * nf * no), self.cap, 'images')
            op = self.operator(target)
            factor = no < nr * nf * len(cases) and size * nt * ((no * m) ** 2 + nr * nf * no) * 3 < self.cap
            sparse = xp is np and not factor and not reduce_spin and 500000 < no * len(self.c) <= 4000000
            if sparse:
                img = _sparse_image(self.a, self.occ, target, ops, self.c)
            else:
                img = _images(xp, self.a, self.occ, target, ops, self.c)
            if reduce_spin:
                # M_S=0 can contain only S=0,1 for two external spin-1/2
                # slots and singlet roots. H commutes with spin interchange.
                # Fold all three vector components into the antisymmetric part.
                ns = comb(self.a, target[0])
                x = img.reshape(no, ns, ns, m)
                img = (0.5 * (1 + 3.0**0.5) * x + 0.5 * (1 - 3.0**0.5) * x.swapaxes(1, 2)).reshape(
                    no, d, m
                )
                profile['spin_rank'] = [1, 3]
            profile['images'] += 1
            if factor:
                q = xp.ascontiguousarray(img.transpose(1, 0, 2)).reshape(d, -1)
                active = list(_moments(q, op, nt, center))
                profile['applications'] += order
                wide = no > nt * m * m or size * (nf * no) ** 2 * 4 > self.cap
            for hs, vs, mult in cases:
                plan = dyall.plans(self.a, self.p, hs, vs, ops, xp)
                v = dyall.coefficients(self.fc, self.g, ih, iv, plan, no, xp).reshape(nr, nf, no)
                if factor:
                    fun = _project_external if wide else _factor
                    values = fun(xp, active, v, delta, m, nt)
                    profile['paths'].append('late' if wide else 'early')
                else:
                    values = _source(
                        xp, img if sparse else img.reshape(no, -1), op, v, delta, m, nt, center, self.cap
                    )
                    profile['paths'].append('sparse' if sparse else 'source')
                    profile['applications'] += order
                common += (mult / (scale * scale)) * values
            if factor:
                del active, q
            del img
        moments = _unshift(dyall._host(common), center - self.e, m)
        k, diag, rcond = ref._pencil(moments, self.e, offset, order, eta, s)
        profile.update(rcond=rcond, omitted_source2_Eh2=max(0.0, float(np.trace(moments[0]).real - diag[0])))
        return k, diag, profile


def solve(
    h,
    eri,
    nclosed,
    nact,
    nelec,
    enuc,
    ci,
    *,
    order='balanced',
    eta=1.0e-6,
    s=100.0,
    max_dim=2500,
    max_mib=2048,
    device='cpu',
    spin_reduce=None,
    compact=True,
):
    """Moment energy with exact wide-block reduction on CPU and a full QR fallback."""
    started = perf_counter()
    check(0 < eta < np.inf and 0 < s < np.inf and 0 < max_mib < np.inf, 'invalid settings')
    data = dict(h=h, eri=eri, nclosed=nclosed, nact=nact, nelec=nelec, enuc=enuc, ci=ci)
    xp = dyall._array_module(device)
    if xp is not np:
        max_mib = min(max_mib, xp.cuda.runtime.memGetInfo()[0] * 0.6 / 2**20)
    problem = _Problem(data, max_dim, max_mib, xp)
    problem.spin_reduce = xp is not np if spin_reduce is None else bool(spin_reduce)
    preparation = perf_counter() - started
    cpu = None
    sectors, diagnostics, profile = {}, {}, {}
    e, u = problem.e, problem.u
    for h, v in problem.classes():
        t = perf_counter()
        k = ref.orders(order, h, v)
        try:
            row = problem.sector(h, v, k, eta, s, compact)
            if row is None:
                continue
            correction, info, times = row
        except np.linalg.LinAlgError as err:
            if cpu is None:
                cpu = ref._Model(**data, max_dim=max_dim, max_mib=max_mib)
            src = cpu.source(h, v, k)
            correction, info, times = ref._project(src, cpu.e, k, eta, s)
            change = cpu.u.conj().T @ u
            correction = change.conj().T @ correction @ change
            times['fallback'] = str(err)
        label = f'{h}h{v}p'
        sectors[label] = u @ correction @ u.conj().T
        diagnostics[label] = info
        profile[label] = dict(**times, seconds=perf_counter() - t)
    if len(problem.holes) and len(problem.particles):
        sectors['2h2p'], diagnostics['2h2p'] = problem.pair(s)
    h0 = (u * e) @ u.conj().T + np.eye(len(e)) * problem.ecore
    delta = sum(sectors.values(), np.zeros_like(h0))
    heff = h0 + delta
    vals, vec = np.linalg.eigh(heff)
    total = sum(diagnostics.values(), np.zeros(3))
    check(np.isfinite(heff).all() and np.isfinite(total).all(), 'invalid energy')
    return dict(
        h0=h0,
        heff=heff,
        delta=delta,
        energies=vals,
        vectors=vec,
        sectors=sectors,
        diagnostics=diagnostics,
        profile=profile,
        spin_pair=problem.paired,
        ladder_residual=problem.ladder,
        s=s,
        eta=eta,
        order=order,
        device=device,
        prepare_s=preparation,
        residual=problem.residual,
        amplitude_norm=float(np.sqrt(total[2])),
        damped_fraction=float(total[1] / total[0]) if total[0] else 0.0,
        seconds=perf_counter() - started,
    )
