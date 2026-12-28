# SPDX-License-Identifier: GPL-3.0-or-later
"""Active densities, in (creation,annihilation) pairs, then bra and ket."""

from copy import copy
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..nevpt2.invariant.csf import graph
from ..nevpt2.invariant.csf.sigma import Hamiltonian
from .codegen import fold_plan, lower_three


def rotate(xp, x, rotation, rank, *, optimize=True):
    """Change all orbital indices while preserving trailing state indices."""
    if optimize:
        # Contract the leading orbital into a contiguous trailing column.
        # After 2*rank GEMMs only the state axes need to be moved back.
        axes = 2*rank
        a = len(rotation)
        tail = x.shape[axes:]
        rotation = xp.ascontiguousarray(rotation)
        for _ in range(axes):
            x = x.reshape(a, -1).T @ rotation
        x = x.reshape(tail + (a,)*axes)
        if tail:
            x = x.reshape(-1, a**axes).T.reshape((a,)*axes + tail)
        return xp.ascontiguousarray(x)
    for axis in range(2*rank):
        y = xp.tensordot(rotation.T, x, axes=(1, axis))
        x = xp.moveaxis(y, 0, axis)
    return x


def average(xp, x):
    return xp.trace(x, axis1=-2, axis2=-1) / x.shape[-1]


def densities(xp, a, ne, c, cap, full, *, optimize=False):
    """Lift CSFs with GUGA. Only a single averaged 3-RDM is needed for NO2B."""
    if optimize and not full:
        return _ensemble(xp, a, ne, c, cap)
    space = graph.Space(a, ne)
    n, m = c.shape
    if len(space) != n:
        raise ValueError("wrong number of singlet CSFs")
    k = a*a
    live = 8 * (5*k*n*m + 4*k*k*m*m + 4*k**3*(m*m if full else 1))
    step = min(k, (cap-live)//(8*4*k*n*m))
    if step < 1:
        raise MemoryError("cannot fit active RDMs and one GUGA panel")
    op = Hamiltonian(space, xp, cap)
    # E[p,q]^T = E[q,p].
    images = op.op(c).reshape(k, n, m)
    left = images.reshape(a, a, n, m).swapaxes(0, 1).reshape(k, n, m)
    d = images.transpose(1, 0, 2).reshape(n, k*m)
    one = (c.T @ d).reshape(m, a, a, m).transpose(1, 2, 0, 3)
    bra = left.transpose(0, 2, 1).reshape(k*m, n)
    two = (bra @ d).reshape(a, a, m, a, a, m).transpose(0, 1, 3, 4, 2, 5)
    for q in range(a):
        two[:, q, q, :] -= one
    # <E_pq E_rs E_tu> = G3 + delta_qr G2(ps,tu) + delta_qt G2(pu,rs)
    #                     + delta_st G2(pq,ru) + delta_qr delta_st G1(pu).
    shape = (k, k, k) + ((m, m) if full else ())
    three = xp.empty(shape, dtype=xp.float64)
    if not full:
        bra = left.reshape(k, n*m) / m
    for first in range(0, k, step):
        width = min(k-first, step)
        y = op.op(xp.ascontiguousarray(d[:, first*m:(first+width)*m]))
        if full:
            b = y.reshape(k, n, width*m).transpose(1, 0, 2).reshape(n, -1)
            z = (bra @ b).reshape(k, m, k, width, m).transpose(0, 2, 3, 1, 4)
        else:
            b = y.reshape(k, n, width, m).transpose(1, 3, 0, 2).reshape(n*m, -1)
            z = (bra @ b).reshape(k, k, width)
        three[:, :, first:first+width] = z
        del b, y, z
    three = three.reshape((a,)*6 + shape[3:])
    g2 = two if full else average(xp, two)
    g1 = one if full else average(xp, one)
    for q in range(a):
        three[:, q, q, :, :, :] -= g2
        three[:, q, :, :, q, :] -= xp.moveaxis(g2, 1, 3)
        three[:, :, :, q, q, :] -= g2
        for s in range(a):
            three[:, q, q, s, s, :] -= g1
    return one, two, three, op, step



@lru_cache(maxsize=12)
def _order(a):
    """Sort E_pq by unordered pair, placing the denser E_pp last."""
    i, j = np.tril_indices(a, -1)
    diagonal = np.arange(a)*(a+1)
    pairs = np.column_stack((i*a+j, j*a+i)).ravel()
    mid = np.r_[i*a+j, diagonal]
    pos = np.argsort(np.r_[pairs, diagonal])
    start = np.r_[np.arange(0, len(pairs), 2), len(pairs)+np.arange(a)]
    rank = np.searchsorted(start, pos, side="right")-1
    return tuple(x.astype(np.int32) for x in (mid, pos, start, rank))


@lru_cache(maxsize=1)
def _operators(a, ne, xp, device, stream):
    """Cache one unbound graph, never CI vectors, energies or integrals."""
    space = graph.Space(a, ne)
    generators = graph.stack(space)
    op = Hamiltonian(space, xp, 0, generators=generators)
    n = len(space)
    # The same CSR supplies the reference test. Row lists contain only
    # nonempty rows of each canonical middle generator.
    ptr = generators.indptr
    mid, pos, _, rank = _order(a)
    rows = [np.flatnonzero(ptr[t*n:(t+1)*n] != ptr[t*n+1:(t+1)*n+1]).astype(np.int32)
            for t in mid]
    offsets = np.cumsum([0]+[len(r) for r in rows], dtype=np.int32)
    return (op, np.diff(offsets), xp.asarray(np.concatenate(rows)), xp.asarray(offsets),
            xp.asarray(mid), xp.asarray(pos), xp.asarray(rank))


def operator_plan(a, ne, xp):
    """Share an unbound graph with the response. Copy before binding H."""
    device, stream = ((None, None) if xp is np else
                      (xp.cuda.runtime.getDevice(), xp.cuda.get_current_stream().ptr))
    return _operators(a, ne, xp, device, stream)


@lru_cache(None)
def _kernel(name):
    import cupy as cp
    return cp.RawKernel(Path(__file__).with_suffix(".cu").read_text(), name)


def _cube_cpu(op, dst, d, rows, offsets, mid, start, sizes, room):
    """Compute X.T @ (E_rs X) on the rows present in E_rs."""
    n, m, k = d.shape
    for j, (pair, offset, count) in enumerate(zip(mid, start, sizes)):
        if not count:
            continue
        w = k-int(offset)
        panel = np.ascontiguousarray(d[:, :, offset:]).reshape(n, m*w)
        step = max(1, min(count, room//(2*m*w)))
        for first in range(0, count, step):
            left = offsets[j]+first
            idx = rows[left:left+min(step, count-first)]
            b = op.op.matrix[pair*n+idx] @ panel
            dst[j, offset:, offset:] += panel[idx].reshape(-1, w).T @ b.reshape(-1, w)
            del b
        del panel
    return 1


def _panel_budget(room, group, peak, m, k):
    """Reserve space for split-K partial products and their FP64 sum."""
    unit = group*k*k
    # Groups with long CSF*root reductions but few output tiles leave the
    # device underfilled. Bound both the reduction fanout and its storage.
    pieces = min(128, peak*m//1024, room//(8*unit), room//(4*group*m*k))
    if pieces < 4:
        return min(room//2, group*peak*m*k), 1
    size = min((room-(pieces+1)*unit)//2, group*peak*m*k)
    return size, pieces


def _cube_cuda(xp, op, dst, d, rows, offsets, mid, start, sizes, room):
    """Gather both dense operands for batched GEMM in a single pass."""
    n, m, k = d.shape
    total = len(mid)
    peak = int(max(sizes))
    # Fuse small products. For large products, shrinking the active pair
    # range often matters more than cutting the number of GEMM launches.
    batches = 1 if peak*m*k*k*total < 64*10**6 else 16
    group = min((total+batches-1)//batches, max(1, room//(2*m*k*max(1, peak))))
    kernel = _kernel("dsrg_gather")
    # Reuse a single flat allocation across all shrinking pair ranges.
    size, limit = _panel_budget(room, group, peak, m, k)
    buf = xp.empty((2, size), dtype=xp.float64)
    for j in range(0, total, group):
        count = min(group, total-j)
        last = j+count
        height = int(max(sizes[j:last]))
        if not height:
            continue
        off = int(start[j])
        width = k-off
        capacity = size//(count*m*width)
        pieces = max(1, min(limit, capacity, min(height, capacity)*m//1024))
        step = capacity//pieces*pieces
        for first in range(0, height, step):
            # Only the final panel is padded. dsrg_gather zeros any row
            # beyond the CSR list, including rows of shorter generators.
            h = min(step, (height-first+pieces-1)//pieces*pieces)
            length = count*h*m*width
            shape = count*pieces, h*m//pieces, width
            x, y = (buf[t, :length].reshape(shape) for t in range(2))
            params = tuple(map(np.int32, (n, m, k, j, first, h, off, count)))
            kernel(((length+255)//256,), (256,),
                   (*op.op.csr, d, rows, offsets, mid, x, y, *params))
            z = x.swapaxes(1, 2) @ y
            if pieces > 1:
                z = z.reshape(count, pieces, width, width).sum(axis=1)
            dst[j:last, off:, off:] += z
            del z
    return int(group)


@lru_cache(maxsize=1)
def _lookup(a):
    """Canonical representative of each ordered 3-RDM element on the CPU."""
    k = a*a
    mid, pos, _, rank = _order(a)
    rev = np.arange(k, dtype=np.int32).reshape(a, a).T.ravel()
    out = np.empty((k, k, k), dtype=np.int32)
    y, z = np.ogrid[:k, :k]
    for x in range(k):
        swap = rank[x] < rank[y]
        u, v = np.where(swap, y, x), np.where(swap, x, y)
        swap = rank[z] < rank[v]
        v, w = np.where(swap, z, v), np.where(swap, v, z)
        flip = mid[rank[v]] != v
        out[x] = ((np.where(flip, rev[u], u)*k + np.where(flip, rev[v], v))*k
                  + np.where(flip, rev[w], w))
    return out


def _complete_cpu(cube, a, g1, g2):
    # Convert canonical GUGA triple products to normal order *before*
    # permuting pairs. The uncorrected E_pq E_rs E_tu do not commute.
    k = a*a
    _, pos, _, rank = _order(a)
    left = pos.reshape(a, a).T.ravel()
    three = cube[rank[None, :, None], left[:, None, None], pos[None, None, :]].reshape((a,)*6)
    for q in range(a):
        three[:, q, q, :, :, :] -= g2
        three[:, q, :, :, q, :] -= np.moveaxis(g2, 1, 3)
        three[:, :, :, q, q, :] -= g2
        for s in range(a):
            three[:, q, q, s, s, :] -= g1
    return three.ravel()[_lookup(a)].reshape((a,)*6)


def _ensemble(xp, a, ne, c, cap):
    """Three interchangeable pairs and transpose symmetry of the real SA 3-RDM.

    Place the least unordered pair in the middle and transpose all three
    pairs, if necessary, to select its stored orientation. For middle pair j
    only the suffix starting at start[j] is needed on either end. The input
    to the Gram product has the CSF and root packed in a single row.
    """
    n, m = c.shape
    k = a*a
    _, _, start, _ = _order(a)
    # Graph and library workspace are separate. Reserve both source and
    # transposed images for the initial reordering and for CPU packing.
    live = 4*k*k*m*m + 5*k**3
    room = cap//8-live-(2 if xp is np else 1)*k*n*m
    if room < 2*m*k or cap//8 < 2*k*n*m:
        raise MemoryError("cannot fit active RDMs and one GUGA row")
    base, sizes, rows, offsets, mid, pos, rank = operator_plan(a, ne, xp)
    if base.d != n:
        raise ValueError("wrong number of singlet CSFs")
    op = copy(base)
    op.cap = cap
    d = xp.empty((n, m, k), dtype=xp.float64)
    d.reshape(n*m, k).T[pos] = op.op(c).reshape(k, n*m)
    lut = pos.reshape(a, a)
    one = (c.T @ d.reshape(n, m*k)).reshape(m, m, k).transpose(2, 0, 1)[lut]
    gram = d.reshape(n, m*k).T @ d.reshape(n, m*k)
    two = gram.reshape(m, k, m, k).transpose(1, 3, 0, 2)[lut.T[:, :, None, None], lut]
    del gram
    for q in range(a):
        two[:, q, q, :] -= one
    cube = xp.zeros((len(mid), k, k), dtype=xp.float64)
    if xp is np:
        step = _cube_cpu(op, cube, d, rows, offsets, mid, start, sizes, room)
    else:
        step = _cube_cuda(xp, op, cube, d, rows, offsets, mid, start, sizes, room)
    del d
    cube /= m
    g1 = xp.ascontiguousarray(average(xp, one))
    g2 = xp.ascontiguousarray(average(xp, two))
    if xp is np:
        three = _complete_cpu(cube, a, g1, g2)
    else:
        three = xp.empty((a,)*6, dtype=xp.float64)
        _kernel("dsrg_complete")(((k**3+255)//256,), (256,),
                                 (cube, g1, g2, pos, rank, mid, three, np.int32(a)))
    return one, two, three, op, step


def _flatten(x):
    return x.reshape(-1, x.shape[-1]**2)


@lru_cache(None)
def _cuda_fold():
    import cupy as cp
    args = ", ".join(f"float64 w{i}" for i in range(len(fold_plan())))
    expr = " + ".join(f"({scale})*w{i}" for i, (_, scale) in enumerate(fold_plan()))
    return cp.ElementwiseKernel(args, "float64 z", "z = "+expr, "dsrg_fold_w3")


def fold(xp, w):
    """Nine index permutations share one buffer and a single device pass."""
    if xp.__name__ == "cupy":
        return _cuda_fold()(*(w.transpose(axes) for axes, _ in fold_plan()))
    out = xp.zeros_like(w, order="C")
    for axes, scale in fold_plan():
        out += scale*w.transpose(axes)
    return out


class Project:
    """Map raw active operator tensors to the contracted CAS root space.

    Keep the exact ensemble scalar, discard only the residual *normal-ordered*
    three-body operator. The remaining delta-GNO2 subtracts both derivatives
    of the direct/exchange products of the averaged one-body density.
    """

    def __init__(self, xp, one, two, three, optimize=True):
        self.xp = xp
        self.optimize = optimize
        self.eye = xp.eye(one.shape[-1])
        self.one, self.two, self.three = one, two, three
        self.g = average(xp, one)
        self.G = average(xp, two)
        if three.ndim == 6:
            self.d1 = one - self.g[..., None, None]*self.eye
            delta = two - self.G[..., None, None]*self.eye
            prod = self.g[:, :, None, None, None, None]*self.d1[None, None, ...]
            both = prod + prod.transpose(2, 3, 0, 1, 4, 5)
            self.d2 = delta - both + 0.5*both.swapaxes(1, 3)

    def __call__(self, coefficients):
        xp = self.xp
        out = self.eye * coefficients.get(0, 0.)
        for r, density in enumerate((self.one, self.two, self.three), 1):
            if r not in coefficients:
                continue
            w = coefficients[r]
            if r < 3 or density.ndim == 8:
                out += (w.ravel() @ _flatten(density)).reshape(out.shape)
                continue
            out += self.eye * (w.ravel() @ density.ravel())
            if self.optimize:
                k = fold(xp, w).reshape(self.g.size, self.G.size)
                out += ((self.g.ravel() @ k) @ _flatten(self.d2)
                        + (k @ self.G.ravel()) @ _flatten(self.d1)).reshape(out.shape)
                continue
            # A contraction of one SA line with a normal ordered 2-body
            # string and of two SA lines with a normal ordered 1-body string.
            for pair, rest, scale in lower_three():
                a = xp.einsum("abcdef,"+pair+"->"+rest, w, self.g)
                b = xp.einsum("abcdef,"+rest+"->"+pair, w, self.G)
                out += scale * (a.ravel() @ _flatten(self.d2)
                                + b.ravel() @ _flatten(self.d1)).reshape(out.shape)
        return (out+out.T)*0.5
