# SPDX-License-Identifier: GPL-3.0-or-later
"""Direct spin-adapted CAS-MRCISD using zero, one or two external slots.

Only small GUGA matrices carry spin. The full orbital ranges enter through
ordinary dense matrices, including the packed particle-particle ladder.
The input and output vectors use one orthonormal coefficient per singlet CSF.
"""
from dataclasses import dataclass
from itertools import product
from math import prod, sqrt
from operator import index

import numpy as np
from scipy.sparse import csr_matrix

from .csf_graph import Coupling


# Raising operators precede spectator operators, which precede lowering
# operators. No intermediate created by a kept product can exceed the RAS.
ORDER = ("vc", "va", "ac", "vv", "cc", "aa", "ca", "av", "cv")
RAISE = {"vc": "hp", "va": "p", "ac": "h"}
CHANGE = {op: (op[1].count("c")-op[0].count("c"),
               op[0].count("v")-op[1].count("v")) for op in ORDER}


def _normal_order(h, b, enuc, closed, frozen, active):
    """Freeze doubly occupied cores and order the two spin-free generators."""
    def fock(n):
        occupied = b[:, :, :n]
        return (h + 2*np.einsum("Ppq,P->pq", b, occupied[:, :n].trace(axis1=1, axis2=2))
                - np.einsum("Ppi,Pqi->pq", occupied, occupied, optimize=True))

    n = len(h)
    c = closed-frozen
    f = fock(frozen)
    const = float(enuc+np.trace((f+h)[:frozen, :frozen]))
    idx = np.r_[closed:closed+active, frozen:closed, closed+active:n]
    b = np.ascontiguousarray(b[:, idx][:, :, idx]).reshape(len(b), -1)
    n = len(idx)
    g = (b.T @ b).reshape((n,)*4)
    a = slice(0, active)
    occ = slice(active, active+c)
    v = slice(active+c, n)
    part = dict(a=a, c=occ, v=v)
    # H = (h_pq - 1/2 sum_i (pi|iq)) E_pq + 1/2 (pq|rs) E_pq E_rs
    one = f[np.ix_(idx, idx)] - 0.5*np.einsum("piiq->pq", g)
    terms = {}
    for j, left in enumerate(ORDER):
        p, q = map(part.get, left)
        for right in ORDER[j:]:
            r, s = map(part.get, right)
            block = g[p, q, r, s]
            if left == right:
                terms[left, right] = (0.5, block)
                continue
            # {L,R}/2 = LR - [L,R]/2. Include the commutator BEFORE
            # replacing E_ij on closed shells by 2 delta_ij + X_ij.
            if q == r:
                one[p, s] -= 0.5*np.einsum("piis->ps", block)
            if p == s:
                one[r, q] += 0.5*np.einsum("iqri->rq", block)
            terms[left, right] = (1., block)
    const += 2*np.trace(one[occ, occ])+2*np.einsum("iijj->", g[occ, occ, occ, occ])
    one += 2*np.einsum("pqii->pq", g[:, :, occ, occ])
    # The two same-slot terms of X_ij X_kl are one-body operators. For
    # holes X_ij = -|j><i|, hence the reversed contraction and minus sign.
    one[v, v] += 0.5*np.einsum("piiq->pq", g[v, v, v, v])
    one[occ, occ] -= 0.5*np.einsum("iqri->rq", g[occ, occ, occ, occ])
    for op in ORDER:
        p, q = map(part.get, op)
        terms[op,] = (1., one[p, q])
    return const, terms


class Pair:
    """Isometric maps from exchange eigenfunctions to ordered orbital slots."""

    def __init__(self, n, count, sign, xp):
        self.count, self.sign = count, sign
        if count < 2:
            self.size = n**count
            return
        i, j = np.triu_indices(n, int(sign < 0))
        self.size = len(i)
        self.first, self.second = xp.asarray(i), xp.asarray(j)
        self.factor = xp.asarray(np.where(i == j, 0.5, 1/sqrt(2.)))
        address = np.zeros((n, n), dtype=np.int64)
        weight = np.zeros((n, n))
        address[i, j] = address[j, i] = np.arange(len(i))
        weight[j, i] = sign/sqrt(2.)
        weight[i, j] = np.where(i == j, 1., 1/sqrt(2.))
        self.address, self.weight = xp.asarray(address), xp.asarray(weight)

    def expand(self, x, axis):
        # A pair selected by both indices at once replaces one axis by two.
        val = x[(slice(None),)*axis + (self.address,)]
        shape = (1,)*axis + self.weight.shape + (1,)*(val.ndim-axis-2)
        return val*self.weight.reshape(shape)

    def fold(self, x, axis):
        """Replace two successive ordered axes by one orthonormal pair."""
        ii = (slice(None),)*axis
        v = x[ii+(self.first, self.second)] + self.sign*x[ii+(self.second, self.first)]
        return v*self.factor.reshape((1,)*axis + (self.size,) + (1,)*(v.ndim-axis-1))


@dataclass
class Channel:
    sector: tuple
    pairs: tuple
    csf: np.ndarray
    selection: slice

    @property
    def shape(self):
        return tuple(p.size for p in self.pairs)+(self.csf.shape[1],)

    def view(self, vector):
        return vector[self.selection].reshape(self.shape)


def _channels(coupling, sector):
    """Diagonalize commuting swaps within each active occupation pattern.

    A fixed occupation is important for the preconditioner. Keep the native
    CSF order when there is no pair, in particular for the CAS seed.
    """
    d = coupling.size(*sector)
    if 2 not in sector:
        yield (0, 0), np.eye(d)
        return
    occ = coupling.occupations(*sector)
    indices = {}
    for i, row in enumerate(occ):
        indices.setdefault(tuple(row), []).append(i)
    swaps = [coupling.swap(*sector, k) if n == 2 else None
             for n, k in zip(sector, "hp")]
    groups = {}
    for rows in indices.values():
        sub = [((), np.eye(len(rows)))]
        for s in swaps:
            if s is None:
                sub = [(key+(0,), q) for key, q in sub]
                continue
            new = []
            for key, q in sub:
                values, u = np.linalg.eigh(q.T @ s[np.ix_(rows, rows)] @ q)
                if np.max(abs(abs(values)-1.)) > 1.e-10:
                    raise ArithmeticError("Invalid exchange eigenvalues")
                for sign in (1, -1):
                    t = q @ u[:, values*sign > 0.]
                    if t.shape[1]:
                        new.append((key+(sign,), t))
            sub = new
        for key, q in sub:
            groups.setdefault(key, []).append((rows, q))
    for key, sub in groups.items():
        transform = np.zeros((d, sum(q.shape[1] for _, q in sub)))
        j = 0
        for rows, q in sub:
            transform[rows, j:j+q.shape[1]] = q
            j += q.shape[1]
        yield key, transform


def _transpose_blocks(matrix, count):
    """Transpose each of count vertically stacked sparse generators."""
    rows = matrix.shape[0]//count
    cols = matrix.shape[1]
    coo = matrix.tocoo()
    i = (coo.row//rows)*cols+coo.col
    return csr_matrix((coo.data, (i, coo.row % rows)), shape=(count*cols, rows))


def _coupling(graph, initial, ops, *, sparse=False, stack_all=False):
    """Return reduced spin matrices, spectator counts and orbital axis order.

    Each lowering operation removes the last slot of its kind. For a
    number-preserving operation, choose the last *untouched* slot. The
    projectors on both sides then account for all equivalent choices.
    """
    current = list(initial)
    common = list(initial)
    factor = 1.
    labels = []
    spin = []
    stacked = stack_all or (sparse and len(ops) == 2 and not any(op in ("cc", "vv") for op in ops))
    for op in reversed(ops):
        if op in ("cc", "vv"):
            t = int(op == "vv")
            if not common[t]:
                return None
            factor *= common[t]*(1 if t else -1)
            common[t] -= 1
            keys = [(side, t, common[t]) for side in (1, 0)]
            labels[0:0] = keys if t else keys[::-1]
            continue
        if op == "aa":
            if stacked:
                spin.insert(0, (graph.active_csr(*current), graph.a**2))
            else:
                s = graph.active(*current)
                spin.insert(0, s.reshape(-1, *s.shape[-2:]))
            labels[0:0] = [None, None]
            continue
        add = op in RAISE
        kind = RAISE[op if add else op[::-1]]
        counts = [a+b for a, b in zip(current, CHANGE[op])]
        lower = current if add else counts
        if min(counts) < 0 or max(counts) > 2 or not graph.size(*counts):
            return None
        if stacked:
            count = 1 if kind == "hp" else graph.a
            m = graph.create_csr(*lower, kind)
            spin.insert(0, (m if add else _transpose_blocks(m, count), count))
        else:
            m = graph.create(*lower, kind)
            m = m if add else m.swapaxes(-1, -2)
            spin.insert(0, m.reshape(-1, graph.size(*counts), graph.size(*current)))
        for t, k in enumerate("hp"):
            if k in kind:
                factor *= sqrt(lower[t]+1.)
                common[t] -= int(not add)
        labels[0:0] = [None if k == "a" else (int(add), int(k == "v"), lower[int(k == "v")])
                       for k in op]
        current = counts
    external = sorted((label, i) for i, label in enumerate(labels) if label is not None)
    perm = [i for _, i in external]+[i for i, label in enumerate(labels) if label is None]
    return tuple(current), tuple(common), factor, perm, spin


class Layout:
    """Unfold only pairs with exactly one spectator, and group untouched axes."""

    def __init__(self, channel, common):
        self.channel = channel
        self.common = common
        self.partial = []
        shape = []
        free, shared = [], []
        for pair, k in zip(channel.pairs, common):
            i = len(shape)
            if k == 1 and pair.count == 2:
                self.partial.append((i, pair))
                shape.extend(pair.address.shape)
                shared.append(i)
                free.append(i+1)
            else:
                (shared if k else free).append(i)
                shape.append(pair.size)
        self.spin = channel.shape[-1]
        self.width = prod(shape[i] for i in free)
        self.order = tuple(shared+free+[len(shape)])
        self.inverse = tuple(np.argsort(self.order))
        self.shape = tuple(shape[i] for i in shared+free)+(self.spin,)

    def read(self, x):
        z = self.channel.view(x)
        for axis, pair in self.partial:
            z = pair.expand(z, axis)
        return z.transpose(self.order).reshape(-1, self.width, self.spin)

    def accumulate(self, y, z):
        v = z.reshape(self.shape).transpose(self.inverse)
        for axis, pair in reversed(self.partial):
            v = pair.fold(v, axis)
        self.channel.view(y)[:] += v

    def diagonal(self, x):
        """Lift an operator diagonal from touched slots to packed pairs.

        For a partially acted-on pair the unchanged index fixes the
        permutation. The two possible orderings have equal probabilities.
        """
        free = [pair.count > k for pair, k in zip(self.channel.pairs, self.common)]
        shape = [pair.size if hit else 1 for pair, hit in zip(self.channel.pairs, free)]
        for i, (pair, k) in enumerate(zip(self.channel.pairs, self.common)):
            if pair.count == 2 and k == 1:
                shape[i] = len(pair.address)
        z = x.reshape(*shape, self.spin)
        for i, (pair, k) in enumerate(zip(self.channel.pairs, self.common)):
            if pair.count == 2 and k == 1:
                z = 0.5*(z.take(pair.first, axis=i)+z.take(pair.second, axis=i))
        return z


def _connected(spin):
    """Return (active, out, in) indices of connected generator paths only."""
    if len(spin) == 1:
        value, count = spin[0]
        m = value.shape[0]//count
        z = value.tocoo()
        return count, m, value.shape[1], z.row//m, z.row % m, z.col, z.data
    (left, a), (right, b) = spin
    m, n = left.shape[0]//a, right.shape[1]
    z = (left @ _transpose_blocks(right, b).T).tocoo()
    pair = (z.row//m)*b+z.col//n
    return a*b, m, n, pair, z.row % m, z.col % n, z.data


def _spin_rows(spin):
    """Keep the product sparse through both exchange-parity projections."""
    k, m, n, pair, row, col, values = _connected(spin)
    return csr_matrix((values, (row, pair.astype(np.int64)*n+col)), shape=(m, k*n))


def _project_rows(rows, src, dst, k):
    # Project all active labels with two sparse products. Row = out*k+label.
    # The executor chooses whether to act on spin or orbital indices first.
    m, n = dst.shape[-1], src.csf.shape[0]
    t = (csr_matrix(dst.csf.T) @ rows).reshape((m*k, n)).tocsr() @ csr_matrix(src.csf)
    t.eliminate_zeros()
    return t


def _sparse_product(spin, integral):
    """Contract only connected paths of a pair of GUGA generators.

    Multiply L[(a,out),mid] R[mid,(b,in)] once for every external block.
    Reindex the nonzeros by the two CSFs and the active pair (a,b). No
    integral-dependent dense (a,mid,in) intermediate is needed.
    """
    k, m, n, pair, row, col, values = _connected(spin)
    row = row.astype(np.int64)
    if k <= len(integral):
        # Keep the separate spin and integral factors. Put the output
        # CSF first in memory for the subsequent exchange projection.
        mat = csr_matrix((values, (row*k+pair, col)), shape=(m*k, n))
        return mat.toarray().reshape(m, k, n).transpose(1, 0, 2), integral
    mat = csr_matrix((values, (row*n+col, pair)), shape=(m*n, k))
    size = len(integral)
    panel = np.ascontiguousarray(integral.T)
    out = np.empty((m, size, n), dtype=np.result_type(values, panel))
    # Tile the last permutation instead of transposing a complete CSF panel.
    width = max(1, (16 << 20)//(size*n*out.itemsize))
    for start in range(0, m, width):
        end = min(m, start+width)
        tile = mat[start*n:end*n] @ panel
        out[start:end] = tile.reshape(end-start, n, size).transpose(0, 2, 1)
    return out.transpose(1, 0, 2), np.eye(size)


def _spin_product(spin, integral):
    """Collapse active indices before introducing external CSF multiplicities."""
    if not spin:
        return None, integral
    if len(spin) == 1:
        return spin[0], integral
    if isinstance(spin[0], tuple):
        return _sparse_product(spin, integral)
    left, right = spin
    if left.shape[0]*right.shape[0] <= integral.shape[0]:
        return (left[:, None] @ right).reshape(-1, left.shape[1], right.shape[2]), integral
    # At most one external index for the large active products. Sparse
    # generators avoid the a^4*d^2 intermediate of the internal block.
    core = integral.reshape(-1, len(left), len(right))
    ls = csr_matrix(left.transpose(1, 0, 2).reshape(left.shape[1], -1))
    rs = csr_matrix(right.reshape(len(right), -1))
    values = np.stack([ls @ (g @ rs).reshape(ls.shape[1], -1) for g in core])
    return values, np.eye(len(values))


def _reduce_spin(s, src, dst):
    """Rotate spin factors to definite exchange parity; retain exact zeros."""
    if s is None:
        return None
    m, n = src.csf.shape[0], dst.csf.shape[0]
    z = (csr_matrix(dst.csf.T) @ s.transpose(1, 0, 2).reshape(n, -1))
    z = z.reshape(-1, m) @ csr_matrix(src.csf)
    return z.reshape(dst.shape[-1], len(s), src.shape[-1]).transpose(1, 0, 2)


def _fold_integral(g, src, dst, common):
    """Axes at entry follow (incoming slots, outgoing slots, active factor)."""
    axis = 0
    for pair, k in zip(src.pairs+dst.pairs, common+common):
        if pair.count-k == 2:
            g = pair.fold(g, axis)
        axis += int(pair.count > k)
    return g


class Block:
    """One spectator pattern. A spatial ladder is independent of spin."""

    def __init__(self, src, dst, common):
        self.left = Layout(dst, common)
        self.right = Layout(src, common)
        self.terms = []

    def add_diagonal(self, g, s, xp, diag):
        r, l = self.right, self.left
        if r.channel is l.channel:
            d = g.diagonal(axis1=0, axis2=1).T
            if s is not None:
                d = d @ s.diagonal(axis1=1, axis2=2)
            else:
                d = np.broadcast_to(d, (r.width, r.spin))
            r.channel.view(diag)[:] += xp.asarray(r.diagonal(d))

    def add(self, g, s, xp, diag):
        r, l = self.right, self.left
        g = g.reshape(r.width, l.width, -1)
        self.add_diagonal(g, s, xp, diag)
        if s is None:
            self.terms.append(("space", xp.asarray(np.ascontiguousarray(g[:, :, 0])), None))
            return
        if not np.any(s):
            return
        # A single dense panel is cheap when the spin and orbital indices
        # are both small. Otherwise contract the two factors separately.
        work = l.spin*r.spin*r.width*l.width
        if work <= 6*1024**2:
            w = g.reshape(-1, len(s)) @ s.reshape(len(s), -1)
            w = w.reshape(r.width, l.width, l.spin, r.spin).transpose(0, 3, 1, 2)
            w = xp.asarray(np.ascontiguousarray(w.reshape(r.width*r.spin, -1)))
            for mode, matrix, _ in self.terms:
                if mode == "full":
                    matrix += w
                    return
            self.terms.append(("full", w, None))
        elif r.width*l.spin <= r.spin*l.width:
            self.terms.append(("spin_first", xp.asarray(g.transpose(0, 2, 1).copy()),
                               xp.asarray(s.transpose(2, 0, 1).copy())))
        else:
            self.terms.append(("space_first", xp.asarray(g.transpose(1, 2, 0).copy()),
                               xp.asarray(s.transpose(0, 2, 1).copy())))

    def apply(self, x, y):
        r, l = self.right, self.left
        a = r.read(x)
        count = len(a)
        for mode, g, s in self.terms:
            if mode == "space":
                w = (g.T @ a.transpose(1, 0, 2).reshape(r.width, -1))
                w = w.reshape(l.width, count, l.spin).transpose(1, 0, 2)
            elif mode == "full":
                w = a.reshape(count, -1) @ g
            elif mode == "spin_first":
                u = a.reshape(-1, r.spin) @ s.reshape(r.spin, -1)
                u = u.reshape(count, -1, l.spin).transpose(1, 0, 2)
                w = (g.reshape(-1, l.width).T @ u.reshape(len(u), -1))
                w = w.reshape(l.width, count, l.spin).transpose(1, 0, 2)
            else:
                u = g.reshape(-1, r.width) @ a.transpose(1, 0, 2).reshape(r.width, -1)
                u = u.reshape(l.width, len(s), count, r.spin).transpose(2, 0, 1, 3)
                w = u.reshape(count*l.width, -1) @ s.reshape(-1, l.spin)
            l.accumulate(y, w)


class Hamiltonian:
    """Variational singlet CAS singles and doubles in an orthonormal CSF basis."""

    def _prepare(self, h1, df, enuc, nclosed, nfrozen, nact, nelec_active, xp=np):
        self.xp = xp
        nclosed, nfrozen, nact, ne = map(index, (nclosed, nfrozen, nact, nelec_active))
        n = len(h1)
        ext = (nclosed-nfrozen, n-nclosed-nact)
        if min(ext) < 0 or nfrozen < 0 or not np.isfinite(enuc):
            raise ValueError("Invalid orbital partition or nuclear energy")
        if (h1.shape != (n, n) or df.ndim != 3 or df.shape[1:] != (n, n) or
                not len(df) or any(np.iscomplexobj(x) or not np.isfinite(x).all() or
                                   np.max(abs(x-x.swapaxes(-1, -2))) > 1.e-9 for x in (h1, df))):
            raise ValueError("Need real symmetric MO h1 and whitened DF factors")
        graph = Coupling(nact, ne)
        self.cas = graph.size(0, 0)
        self.dim = 0
        self.sectors = {}
        channels = {}
        for sector in product(range(3), repeat=2):
            start = self.dim
            if not graph.size(*sector):
                continue
            for signs, q in _channels(graph, sector):
                pairs = tuple(Pair(n, k, s, np) for n, k, s in zip(ext, sector, signs))
                size = q.shape[1]*prod(p.size for p in pairs)
                if not size:
                    continue
                stop = self.dim+size
                ch = Channel(sector, pairs, q, slice(self.dim, stop))
                channels.setdefault(sector, []).append(ch)
                self.dim = stop
            if start < self.dim:
                self.sectors[sector] = slice(start, self.dim)
        self.constant, terms = _normal_order(np.asarray(h1, float), np.asarray(df, float),
                                             enuc, nclosed, nfrozen, nact)
        return graph, channels, terms

    def _operators(self, graph, channels, terms, skip=None, *, reuse_ladders=False,
                   sparse_transitions=False):
        """Yield orbital and spin factors in spectator order for either executor."""
        ladders = {}
        for initial, sources in channels.items():
            # H within each fixed spin coupling before external interactions.
            internal = self.constant*np.eye(graph.size(*initial))
            for ops, (scale, g) in terms.items():
                if skip is not None and skip(initial, ops):
                    continue
                if ops == ("aa",):
                    # A single active operator has no external indices.
                    # Contract before materializing any dense spin matrices.
                    active = graph.active_csr(*initial).reshape(g.size, -1)
                    internal += scale*(g.ravel() @ active).reshape(internal.shape)
                    continue
                # Changing excitation sectors cannot contribute to the
                # diagonal. Their sparse GUGA factors need never be dense.
                cross = sparse_transitions and any(sum(CHANGE[op][i] for op in ops) for i in range(2))
                info = _coupling(graph, initial, ops, sparse=True, stack_all=cross)
                if info is None or info[0] not in channels:
                    continue
                final, common, factor, perm, spin = info
                if reuse_ladders and not spin and ops in (("vv", "vv"), ("cc", "cc")):
                    # The spectator pair is untouched. Reuse the folded
                    # integral across sectors as well as spin channels.
                    axis = int(ops[0] == "vv")
                    for src in sources:
                        key = ops, src.pairs[axis].sign
                        if key not in ladders:
                            val = _fold_integral(g.transpose(perm)[..., None], src, src, common)
                            ladders[key] = val*(scale*factor)
                        yield src, src, common, ops, ladders[key], None
                    continue
                t = g.transpose(perm)
                shape = t.shape[:sum(initial)+sum(final)-2*sum(common)]
                if cross:
                    s = _spin_rows(spin)
                else:
                    s, t = _spin_product(spin, t.reshape(prod(shape), -1))
                t = t.reshape(*shape, -1)
                if not shape:
                    internal += scale*factor*np.einsum("k,kij->ij", t, s)
                    continue
                for src, dst in product(sources, channels[final]):
                    if any((n == 2 or not spin) and p.sign != q.sign
                           for p, q, n in zip(src.pairs, dst.pairs, common)):
                        continue
                    orbital = _fold_integral(t, src, dst, common)
                    projected = (_project_rows(s, src, dst, t.shape[-1]) if cross
                                 else _reduce_spin(s, src, dst))
                    yield src, dst, common, ops, orbital*(scale*factor), projected
            for src in sources:
                w = src.csf.T @ internal @ src.csf
                yield src, src, initial, (), np.ones(1), w[None]

    def __init__(self, h1, df, enuc, nclosed, nfrozen, nact, nelec_active, xp=np):
        graph, channels, terms = self._prepare(h1, df, enuc, nclosed, nfrozen, nact, nelec_active, xp)
        self.diag = xp.zeros(self.dim, dtype=xp.float64)
        self.blocks = []
        self.internal = []
        # Preserve the resident executor's original order within each sector.
        ordered = {key: ([], {}) for key in channels}
        for src, dst, common, ops, g, s in self._operators(graph, channels, terms):
            internal, groups = ordered[src.sector]
            if not ops:
                self.internal.append((src, s[0]))
                block = Block(src, src, common)
                block.add(g, s, xp, self.diag)
                internal.append(block)
                continue
            key = src.selection.start, dst.selection.start, common
            if key not in groups:
                groups[key] = Block(src, dst, common)
            groups[key].add(g, s, xp, self.diag)
        for internal, groups in ordered.values():
            self.blocks.extend(internal)
            self.blocks.extend(block for block in groups.values() if block.terms)
        if xp is not np:
            for ch in (item for group in channels.values() for item in group):
                for pair in ch.pairs:
                    if pair.count == 2:
                        for key in ("first", "second", "factor", "address", "weight"):
                            setattr(pair, key, xp.asarray(getattr(pair, key)))

    def apply(self, x):
        if x.shape != (self.dim,) or x.dtype != np.float64:
            raise ValueError("Expected one double precision CSF vector")
        y = self.xp.zeros_like(x)
        for block in self.blocks:
            block.apply(x, y)
        return y
