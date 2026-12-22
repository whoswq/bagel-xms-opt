"""Action and integral pullback of H - H_D on physical external determinants.

Delete one electron or an ordered pair. Rows with identical spectator strings
can interact. The rectangular factors contain only physical source amplitudes.
"""
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np

import dyall
from dyall import check
from response import herm


def rotate(eri, r):
    for _ in range(4):
        eri = np.tensordot(eri, r, axes=(0, 0))
    return eri


def integrals(ref):
    """Semicanonical V, including its normal-ordering constant."""
    data, p, r, sl = ref.data, ref.p, ref.rot, ref.sl
    h = r.T @ data['h'] @ r
    constant = 2 * ref.eps[:p].sum() - np.trace((h + ref.fc)[:p, :p])
    h -= np.diag(ref.eps)
    h[sl, sl] -= ref.fc[sl, sl]
    g = rotate(data['eri'], r)
    g[(sl,) * 4] = 0.0
    return constant, h, g


def _plan(masks, occ, n, spin):
    """Map each allowed annihilation to a unique (spectators, orbital label) entry."""
    pairs = len(spin) == 2
    same = pairs and spin[0] == spin[1]
    if same:
        labels = np.triu_indices(n, 1)
        index = np.array(list(combinations(occ[spin[0]].T, 2))).transpose(1, 2, 0)
        i, j = index
        col = n * i - i * (i + 1) // 2 + j - i - 1
    elif pairs:
        labels = np.indices((n, n)).reshape(2, -1)
        index = np.array(list(product(occ[0].T, occ[1].T))).transpose(1, 2, 0)
        col = n * index[0] + index[1]
    else:
        col = occ[spin[0]]
        index, labels = [col], [np.arange(n)]

    # The phase common to all strings in a spin group cancels in both contractions.
    k = col.shape[1]
    left, right = (np.broadcast_to(x[:, None], col.shape).copy() for x in masks.T)
    for component, orbital in zip(spin, index):
        (left, right)[component][:] -= 1 << orbital
    # A row fixes the number of closed holes and virtual electrons still present.
    # A reconstructed determinant may have at most two of either kind.
    if n <= 31:
        keys = ((left << n) + right).ravel()
    else:
        _, a = np.unique(left.ravel(), return_inverse=True)
        _, b = np.unique(right.ravel(), return_inverse=True)
        keys = a * (int(b.max()) + 1) + b
    _, first, row = np.unique(keys, return_index=True, return_inverse=True)
    if same:
        phase = np.sum(np.triu_indices(occ[spin[0]].shape[1], 1), axis=0) - 1
    elif pairs:
        phase = np.indices(tuple(x.shape[1] for x in occ)).sum(axis=0).ravel()
    else:
        phase = np.arange(k)
    return np.asarray(labels), col.ravel(), row.ravel(), first, 1.0 - 2.0 * (phase % 2)


def _sectors(labels, col, row, first, ncore, nvirt, p, o, width):
    """Keep exactly the capacity restrictions on every recreated orbital tuple."""
    in_core = (labels < p).sum(axis=0)
    in_virt = (labels >= o).sum(axis=0)
    chosen = col[first]
    holes = 2 * p - ncore[first // width] + in_core[chosen]
    particles = nvirt[first // width] - in_virt[chosen]
    key = 3 * np.maximum(0, holes - 2) + np.minimum(len(labels), 2 - particles)
    channel = key[row].astype(np.int8)
    table = np.empty(len(first), dtype=np.int64)
    for tag in np.unique(key):
        active = (in_core >= tag // 3) & (in_virt <= tag % 3)
        # A large fraction of the rows can only be refilled from the core.
        length = int(active.sum())
        slot = np.cumsum(active) - 1
        entries = np.flatnonzero(channel == tag)
        rows = np.flatnonzero(key == tag)
        table[rows] = np.arange(len(rows))
        addr = length * table[row[entries]] + slot[col[entries]]
        yield labels[:, active], addr, entries, len(rows)


class Interaction:
    """Geometry-independent incidence tables. Reuse only for identical determinant order."""

    def __init__(self, ref, device='cpu', max_mib=1024, sparse_library=None):
        self.device = device
        self.xp = xp = dyall._array_module('cuda' if device == 'cuda-sparse' else device)
        self.partition = ref.p, ref.o, ref.n, ref.m
        self.sparse = None
        if sparse_library is not None:
            from .sparse import Sparse

            check(xp is np, 'the sparse library requires CPU')
            self.sparse = Sparse(sparse_library)
        if device == 'cuda-sparse':
            from .sparse import CudaRows

            self.sparse = CudaRows(xp)
        self.n = n = ref.n
        self.masks = masks = ref.masks[len(ref.c) :].copy()
        nocc = tuple(ref.p + i for i in ref.occ)
        cap = max_mib * 2**20
        check(0 < cap < np.inf, 'invalid memory limit')
        if xp is not np:
            cap = min(cap, xp.cuda.runtime.memGetInfo()[0] * 0.6)
            self.kernel = xp.RawKernel(Path(__file__).with_name('pack.cu').read_text(), 'incidence')
        count = len(masks) * (sum(nocc) + comb(sum(nocc), 2))
        self.workspace = max(160, 32 * ref.m) * count + 24 * n**4
        check(self.workspace < cap, 'annihilation index workspace exceeds max_mib')
        self.groups = []
        self.elements = self.dense_products = self.products = 0
        if not len(masks):
            return
        occ = [
            np.where(x[:, None] & (1 << np.arange(n)))[1].reshape(len(masks), ne)
            for x, ne in zip(masks.T, nocc)
        ]
        ncore = sum((x < ref.p).sum(axis=1) for x in occ)
        nvirt = sum((x >= ref.o).sum(axis=1) for x in occ)
        check(count < 2**31, 'incidence indices too wide')
        for spin in ((0,), (1,), (0, 0), (0, 1), (1, 1)):
            if any(ne < spin.count(i) for i, ne in enumerate(nocc)):
                continue
            labels, col, row, first, signs = _plan(masks, occ, n, spin)
            self.elements += len(row)
            self.dense_products += len(first) * len(labels[0]) ** 2
            same = len(spin) == 2 and spin[0] == spin[1]
            sectors = []
            for subset, addr, ids, rows in _sectors(
                labels, col, row, first, ncore, nvirt, ref.p, ref.o, len(signs)
            ):
                size = len(subset[0])
                self.products += rows * size**2
                if self.sparse:
                    self.sparse.add(subset, addr, ids, rows, signs, same, len(masks))
                    continue
                block = int(min(64 * 2**20, cap // 8) // (8 * size * ref.m))
                check(block > 0, 'annihilator panel exceeds max_mib')
                self.workspace = max(self.workspace, 8 * size * ref.m * min(rows, block) * 8)
                pieces = []
                if rows > block:
                    order = np.argsort(addr // (block * size), kind='stable')
                    addr, ids = addr[order], ids[order]
                    # Grouped by tile, not by address within a tile.
                    cuts = np.searchsorted(addr // (block * size), np.arange(1 + (rows + block - 1) // block))
                else:
                    cuts = [0, len(addr)]
                for start, lo, hi in zip(range(0, rows, block), cuts, cuts[1:]):
                    pieces.append(
                        (
                            min(block, rows - start),
                            xp.asarray(addr[lo:hi] - start * size, dtype=xp.int32),
                            xp.asarray(ids[lo:hi], dtype=xp.int32),
                        )
                    )
                sectors.append((subset, pieces))
            if device == 'cuda-sparse':
                self.sparse.groups.append(None)
            if sectors:
                self.groups.append((same, xp.asarray(signs), sectors))

    def check(self, ref):
        check(self.workspace <= ref.limit, 'cached interaction exceeds max_mib')
        check(
            self.partition == (ref.p, ref.o, ref.n, ref.m)
            and np.array_equal(self.masks, ref.masks[len(ref.c) :]),
            'external determinants changed, rebuild Interaction',
        )

    @staticmethod
    def _indices(labels):
        if len(labels) == 1:
            return np.ix_(labels[0], labels[0])
        p, q = labels
        return p[:, None], p[None, :], q[:, None], q[None, :]

    def apply(self, x, v):
        """Return V X restricted to the same external support, for all roots."""
        xp = self.xp
        c, h, g = v
        x = xp.ascontiguousarray(xp.asarray(x))
        check(x.dtype == np.float64, 'real FP64 amplitudes required')
        check(x.shape == (len(self.masks), self.partition[-1]), 'invalid external amplitudes')
        if self.sparse:
            check(h.shape == (self.n,) * 2 and g.shape == (self.n,) * 4, 'invalid dimensions')
            return self.sparse.apply(x, v, self._indices)
        out = c * x
        m = x.shape[1]
        for same, signs, sectors in self.groups:
            if xp is np:
                values = (x[:, None, :] * signs[None, :, None]).reshape(-1, m)
            else:
                values = xp.empty((len(x) * len(signs), m), dtype=x.dtype)
            for labels, pieces in sectors:
                ix = self._indices(labels)
                mat = (h if len(labels) == 1 else g)[ix]
                if same:
                    mat -= g.swapaxes(1, 3)[ix]
                mat = xp.asarray(mat)
                for rows, addr, ids in pieces:
                    if xp is not np:
                        grid, threads = ((len(ids) + 255) // 256,), (256,)
                        info = (signs, addr, ids, *map(np.int32, (len(ids), len(signs), len(mat), m)))
                        packed = xp.zeros((rows * m, len(mat)), dtype=x.dtype)
                        self.kernel(grid, threads, (x, packed, *info, np.int32(0)))
                        image = xp.ascontiguousarray(packed @ mat.T)
                        self.kernel(grid, threads, (image, values, *info, np.int32(1)))
                        continue
                    panel = xp.zeros((rows * len(mat), m), dtype=x.dtype)
                    panel[addr] = values[ids]
                    # Scatter and gather are transposes. Each incidence occurs once.
                    packed = panel.reshape(rows, len(mat), m).transpose(0, 2, 1).reshape(-1, len(mat))
                    image = (packed @ mat.T).reshape(rows, m, -1)
                    values[ids] = image[addr // len(mat), :, addr % len(mat)]
            values = values.reshape(len(x), -1, m)
            if xp is np:
                values *= signs[None, :, None]
            out += values.sum(axis=1)
        return dyall._host(out)

    def _panels(self, x, w):
        if self.sparse:
            yield from self.sparse.densities(x, w)
            return
        m = x.shape[1]
        for same, signs, sectors in self.groups:
            values = (x[:, None, :] * dyall._host(signs)[None, :, None]).reshape(-1, m)
            for labels, pieces in sectors:
                size = len(labels[0])
                density = np.zeros((size, size))
                for rows, addr, ids in pieces:
                    panel = np.zeros((rows * size, m))
                    panel[dyall._host(addr)] = values[dyall._host(ids)]
                    packed = panel.reshape(rows, size, m).transpose(0, 2, 1).reshape(-1, size)
                    left = (panel @ w).reshape(rows, size, m).transpose(0, 2, 1).reshape(-1, size)
                    density += left.T @ packed
                yield same, labels, density

    def densities(self, x, w):
        """Adjoint of Tr(w X^T V X) w.r.t. the scalar and MO integrals on CPU."""
        n, m = self.n, self.partition[-1]
        check(x.shape == (len(self.masks), m) and w.shape == (m, m), 'invalid density dimensions')
        h, g = np.zeros((n, n)), np.zeros((n,) * 4)
        for same, labels, density in self._panels(x, w):
            ix = self._indices(labels)
            (h if len(labels) == 1 else g)[ix] += density
            if same:
                g.swapaxes(1, 3)[ix] -= density
        return np.sum((x @ w) * x), herm(h), g
