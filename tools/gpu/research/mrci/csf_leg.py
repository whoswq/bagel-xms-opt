# SPDX-License-Identifier: GPL-3.0-or-later
"""One external slot acting on a complete, uncontracted singlet CSF vector.

Both exchange parities of the touched pair use the same intermediate. The
other pair, if present, is untouched. No molecular point group is assumed.
"""
from operator import index, matmul

import numpy as np
from scipy.sparse import csr_matrix, eye

from .csf import _channels
from .csf_graph import Coupling


def leg_kind(ops):
    """Identify exactly the normal-ordered terms replaced by a Leg."""
    if ops in (("vv",), ("vv", "aa"), ("va", "av")):
        return "p"
    if ops in (("cc",), ("cc", "aa"), ("ac", "ca")):
        return "h"
    return None


def _integrals(terms, kind, count):
    """Order as (incoming, outgoing, active creation, active annihilation).

    Include both the equivalent-slot multiplicity and the hole sign. The
    raising/lowering product has a positive multiplicity for both kinds.
    """
    def term(*ops):
        scale, values = terms[ops]
        return (count*scale)*values

    if kind == "p":
        direct = term("vv").T
        coulomb = term("vv", "aa").transpose(1, 0, 2, 3)
        exchange = term("va", "av").transpose(3, 0, 1, 2)
    else:
        direct = -term("cc")
        coulomb = -term("cc", "aa")
        exchange = term("ac", "ca").transpose(2, 1, 0, 3)
    # On the ordered singly occupied slot s, E_ss = 1. With C_i = E_si
    # from an empty s and D_i = E_is from a full s, the commutator gives
    # E_ij = delta_ij + D_i D_j.T - C_j C_i.T. The exchange terms use
    # C_i C_j.T for particles and D_i D_j.T for holes.
    direct = direct + coulomb.trace(axis1=2, axis2=3)
    empty, full = -coulomb.swapaxes(2, 3), coulomb
    if kind == "p":
        empty = empty + exchange
    else:
        full = full + exchange
    return direct, (empty, full)


def _transition(graph, channels, axis, value):
    """Return T[CSF,active,lower] with slot s empty (C) or full (D)."""
    first = channels[0]
    h, p = first.sector
    active = graph.a
    electrons = graph.ne+h-p
    previous = electrons+1-value
    if not 0 <= previous <= 2*active:
        return None
    # A closed or empty spectator contributes no spin step. In the lower
    # space its removal leaves the same row ordering and the other parity.
    lower = (h-int(axis == 0), p-int(axis == 1))
    ne = previous-lower[0]+lower[1]
    slot = h+p-1 if axis else h-1
    marker = active+slot
    dst = (1,)*(h+p)
    src = dst[:slot]+(value,)+dst[slot+1:]
    pairs = [(marker, i) if value == 0 else (i, marker) for i in range(active)]
    op = graph._matrix(electrons, dst, previous, src, pairs)
    left = csr_matrix(np.hstack([ch.csf for ch in channels]).T)
    if 0 <= ne <= 2*active:
        reduced = Coupling(active, ne)
        other = first.pairs[1-axis].sign
        q = next((v for signs, v in _channels(reduced, lower)
                  if signs[1-axis] == other), None)
        if q is None or not q.shape[1]:
            return None
        right = csr_matrix(q)
    else:
        # A full/empty reference can have a valid intermediate without
        # a matching reference electron count. Keep every lower path.
        right = eye(op.shape[1], format="csr")
    d = graph.size(h, p)
    t = np.empty((left.shape[0], active, right.shape[1]))
    for i in range(active):
        t[:, i, :] = (left @ op[i*d:(i+1)*d] @ right).toarray()
    return t


def _projection(spin, xp, dtype, sparse, warp_panels=False):
    """Return either the dense transform or both directions in CSR format."""
    if sparse == "auto":
        # Keep small matrices as GEMMs. A factor of 16 in arithmetic leaves
        # room for index traffic and the less regular loads in sparse SpMM.
        sparse = spin.size >= 65536 and 16*np.count_nonzero(spin) <= spin.size
    if not sparse:
        return xp.asarray(spin, dtype=dtype, order="C"), None
    # Construct on the host, preserving every nonzero of the GUGA matrix.
    # Store both CSR orientations so no factor is transposed during a tile.
    left = csr_matrix(spin).astype(dtype, copy=False)
    right = left.T.tocsr()
    if xp is np:
        return left, right
    if warp_panels and max(spin.shape) < (1 << 20) and min(spin.shape) >= 32:
        from .csf_cuda import SpinPanel
        # Pages are efficient for the very short irregular rows in spin couplings.
        if max(np.diff(t.indptr).max() for t in (left, right)) <= 128:
            return SpinPanel(left, xp), SpinPanel(right, xp)
    from cupyx.scipy.sparse import csr_matrix as device_csr
    return device_csr(left), device_csr(right)


class Leg:
    """Sum the three one-slot terms for channels with fixed spectator parity.

    Pass the terms returned by csf._normal_order. Both apply and add_diag add
    to the supplied full, one-dimensional vectors. add_diag always uses the
    host double precision operators, including for a float32 trial action.
    sparse=True stores both spin transforms in CSR. "auto" selects CSR by
    size and density per transform. The orbital action always uses GEMM.
    """

    def __init__(self, graph, channels, kind, terms, xp=np, *, workspace_bytes=256 << 20,
                 dtype=np.float64, sparse=False, warp_panels=False, fast_fp32=False):
        self.xp, self.dtype = xp, np.dtype(dtype)
        self.fast_fp32 = bool(fast_fp32 and xp is not np and self.dtype == np.float32)
        self.pair_tile = None
        if xp is not np and warp_panels:
            from .csf_cuda import PairTile
            self.pair_tile = PairTile(xp, self.dtype)
        if sparse not in (False, True, "auto"):
            raise ValueError("Expected sparse=False, True or 'auto'")
        if kind not in ("h", "p") or not channels or self.dtype not in (np.float64, np.float32):
            raise ValueError("Expected a nonempty h or p group and real floating point data")
        t = self.axis = int(kind == "p")
        first = channels[0]
        count = first.sector[t]
        if not count or any(ch.sector != first.sector or ch.pairs[1-t].sign != first.pairs[1-t].sign
                            or ch.shape[1-t] != first.shape[1-t] for ch in channels):
            raise ValueError("One-slot channels must share the untouched pair")
        if len({ch.pairs[t].sign for ch in channels}) != len(channels):
            raise ValueError("Duplicate pair parity")
        h, matrices = _integrals(terms, kind, count)
        n = self.n = len(h)
        d = self.d = sum(ch.shape[2] for ch in channels)
        if not n or not first.shape[1-t] or not d:
            raise ValueError("Empty orbital or spin space")
        self.rows = first.shape[1-t]
        self.spectators = n if count == 2 else 1
        self.h = xp.asarray(h.T, dtype=self.dtype, order="C")
        self.diag = np.broadcast_to(h.diagonal()[:, None], (n, d)).copy()
        self.factors = []
        scratch = 3*d
        for value, g in zip((0, 2), matrices):
            u = _transition(graph, channels, t, value)
            if u is None:
                continue
            # The diagonal of T_i T_j.T needs no dense spin matrix.
            diag = np.einsum("sid,sjd->sij", u, u, optimize=True)
            self.diag += g.diagonal(axis1=0, axis2=1).reshape(-1, n).T @ diag.reshape(d, -1).T
            spin = u.reshape(d, -1)
            spatial = g.transpose(1, 2, 0, 3).reshape(n*graph.a, n*graph.a)
            left, right = _projection(spin, xp, self.dtype, sparse, warp_panels)
            order = "F" if self.fast_fp32 and hasattr(right, "columns") and len(spatial) >= 64 else "C"
            self.factors.append((left, right, xp.asarray(spatial, dtype=self.dtype, order=order)))
            # Sparse multiplication may copy a transposed dense operand.
            scratch = max(scratch, 2*spin.shape[1]+(d if right is not None else 0))
        # Per spectator, keep the input and output and either the two
        # successive factored products or the partial-pair transfer scratch.
        self.row_bytes = self.dtype.itemsize*n*(2*d+scratch)
        self.tile = index(workspace_bytes)//self.row_bytes
        if self.tile < 1:
            raise MemoryError(f"One spectator requires {self.row_bytes} temporary bytes")
        self.orbital_tile = min(self.tile, self.spectators)
        self.row_tile = min(self.rows, self.tile//self.orbital_tile)
        self.channels = []
        k = 0
        for ch in channels:
            pair = ch.pairs[t]
            part = slice(k, k+ch.shape[2])
            k = part.stop
            maps = []
            if count == 2:
                for start in range(0, n, self.orbital_tile):
                    stop = min(n, start+self.orbital_tile)
                    address = xp.asarray(pair.address[start:stop])
                    weight = xp.asarray(pair.weight[start:stop], dtype=self.dtype)
                    # Each half triangle has unique destinations even when a
                    # tile ends inside a pair. Diagonals enter twice at 1/2.
                    folds = []
                    for i, j, sign in ((pair.first, pair.second, 1),
                                       (pair.second, pair.first, pair.sign)):
                        sel = np.flatnonzero((i >= start) & (i < stop))
                        loc = (i[sel]-start)*n+j[sel]
                        folds.append((xp.asarray(sel), xp.asarray(loc),
                                      xp.asarray(sign*pair.factor[sel], dtype=self.dtype)))
                    maps.append((address, weight, folds))
            self.channels.append((ch, part, maps))

    def _view(self, ch, x):
        a = ch.view(x)
        return a if self.axis else a.swapaxes(0, 1)

    def add_diag(self, diag):
        """Accumulate the projected diagonal on the CPU in FP64."""
        if diag.ndim != 1 or diag.dtype != np.float64:
            raise ValueError("Expected an FP64 diagonal")
        for ch, part, maps in self.channels:
            z = self.diag[:, part]
            if maps:
                pair = ch.pairs[self.axis]
                z = 0.5*(z[pair.first]+z[pair.second])
            self._view(ch, diag)[:] += z[None, :, :]

    def _action(self, a, gemm):
        nr, n, d = a.shape
        out = gemm(self.h, a)
        x = a.reshape(-1, d)
        for left, right, spatial in self.factors:
            if (self.fast_fp32 and nr >= 4 and len(spatial) >= 64 and
                    hasattr(right, "columns") and nr*n < 1 << 30):
                # Write [orbital, active, spectator, lower spin] directly
                # during the sparse transform. The reverse adds into out.
                lower = right.shape[0]//(len(spatial)//n)
                u = right.columns(a, lower=lower)
                v = gemm(spatial, u.reshape(len(spatial), -1)).reshape(u.shape)
                del u
                left.columns(v, orbitals=n, out=out)
                del v
                continue
            # CSR wants the sparse matrix on the left. Transposing the
            # dense input provides a column-major view for cuSPARSE.
            u = gemm(x, left) if right is None else (right @ x.T).T
            u = self.xp.ascontiguousarray(u)
            v = gemm(spatial, u.reshape(nr, len(spatial), -1)).reshape(nr*n, -1)
            del u
            z = gemm(v, left.T) if right is None else (left @ v.T).T
            del v
            out += z.reshape(nr, n, d)
            del z
        return out

    def _tile(self, x, y, rows, tile, length, gemm):
        m = rows.stop-rows.start
        a = self.xp.empty((m, length, self.n, self.d), dtype=self.dtype)
        for ch, part, maps in self.channels:
            source = self._view(ch, x)[rows]
            if maps:
                address, weight, _ = maps[tile]
                if self.pair_tile is None:
                    a[:, :, :, part] = source[:, address, :] * weight[None, :, :, None]
                else:
                    self.pair_tile(source, a, part, address, weight)
            else:
                a[:, 0, :, part] = source
        out = self._action(a.reshape(-1, self.n, self.d), gemm).reshape(m, -1, self.d)
        del a
        for ch, part, maps in self.channels:
            dest = self._view(ch, y)[rows]
            if maps:
                for sel, loc, factor in maps[tile][2]:
                    if self.pair_tile is None:
                        dest[:, sel, :] += out[:, loc, part] * factor[None, :, None]
                    else:
                        self.pair_tile(dest, out, part, sel, factor, loc)
            else:
                dest += out[:, :, part]

    def apply(self, x, y, gemm=matmul):
        if x.ndim != 1 or x.shape != y.shape or x.dtype != self.dtype or y.dtype != self.dtype:
            raise ValueError("Expected matching CSF vectors with the configured precision")
        for i in range(0, self.rows, self.row_tile):
            rows = slice(i, min(self.rows, i+self.row_tile))
            for tile, start in enumerate(range(0, self.spectators, self.orbital_tile)):
                length = min(self.orbital_tile, self.spectators-start)
                self._tile(x, y, rows, tile, length, gemm)
