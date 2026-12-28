# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-space CSF actions with resident operators and tiled orbital spectators."""
from contextlib import nullcontext
from math import prod, sqrt
from operator import index, matmul

import numpy as np
from scipy.sparse import issparse

from .csf import Block, Hamiltonian, Layout, RAISE
from .csf_solve import available, sync


def _kernel(xp, dtype, warp_panels=False):
    if xp is np:
        return None
    src = r"""
    typedef TYPE real;
    extern "C" __global__ void transfer(real* vector, real* panel, const int* slots,
                                         const double* weight, int d, long long total, int add) {
        long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
        if (j >= total) return;
        long long i = j / d;
        long long pos = (long long)slots[i]*d + j%d;
        real u = (real)weight[i];
        if (!add) panel[j] = vector[pos]*u;
        else if (u != 0) atomicAdd(vector + pos, panel[j]*u);
    }
    """
    if warp_panels:
        src = r"""
        typedef TYPE real;
        extern "C" __global__ void transfer(real* vector, real* panel, const int* slots,
                                             const double* weight, int d, long long total, int add,
                                             int width, int batch) {
            const long long i = (long long)blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
            if (i*d >= total) return;
            const int lane = threadIdx.x & 31;
            real u = (real)weight[i];
            const long long pos = (long long)slots[i]*d;
            const long long p = batch ? ((i%width)*batch+i/width) : i;
            for (int j=lane; j<d; j+=32) {
                if (!add) panel[p*d+j] = vector[pos+j]*u;
                else if (u != 0) atomicAdd(vector + pos+j, panel[p*d+j]*u);
            }
        }
        """
    name = "double" if dtype == np.float64 else "float"
    return xp.RawKernel(src.replace("TYPE", name), "transfer")


class _Panel:
    """One compact address table per orbital pair, shared by all spin functions."""

    def __init__(self, ch, common, xp, kernels, host=None, warp_panels=False):
        layout = Layout(ch, common)
        self.ch, self.xp = ch, xp
        self.width, self.spin = layout.width, layout.spin
        self.kernel, self.host = kernels, host
        self.warp_panels = warp_panels
        n = prod(ch.shape[:2])
        self.count = prod(layout.shape)//(self.spin*self.width)
        if n >= 2**31:
            raise OverflowError("External orbital pair table exceeds int32 indexing")
        self.direct = not layout.partial and (layout.order == (0, 1, 2) or 1 in ch.shape[:2])
        if self.direct:
            return
        # Spatial slots only. Never form a CSF-length index array.
        address = np.arange(n, dtype=np.int32).reshape(ch.shape[:2]+(1,))
        weight = np.ones_like(address, dtype=np.float64)
        for axis, pair in layout.partial:
            address = address.take(pair.address, axis=axis)
            weight = pair.expand(weight, axis)
        def table(a):
            a = a.transpose(layout.order).reshape(self.count, self.width)
            return xp.asarray(np.ascontiguousarray(a))
        self.addr, self.weight = table(address), table(weight)

    def transfer(self, x, buf, start, write, *, columns=False):
        view = self.ch.view(x)
        count = buf.shape[int(columns)]
        if self.direct:
            a = view.reshape(self.count, self.width, self.spin)[start:start+count]
            if columns:
                a = a.swapaxes(0, 1)
            if write:
                a += buf
            else:
                buf[:] = a
            return
        s = slice(start, start+count)
        if self.xp is np:
            v = view.reshape(-1, self.spin)
            if self.host is not None and v.flags.c_contiguous:
                self.host.transfer(v, buf, self.addr[s], self.weight[s], write)
                return
            w = self.weight[s, :, None].astype(buf.dtype, copy=False)
            if write:
                np.add.at(v, self.addr[s], w*buf)
            else:
                np.multiply(v[self.addr[s]], w, out=buf)
            return
        buf = self.xp.ascontiguousarray(buf)
        k = self.kernel[buf.dtype.type]
        threads = 32*(buf.size//self.spin) if self.warp_panels else buf.size
        args = (view, buf, self.addr[s], self.weight[s], np.int32(self.spin),
                np.int64(buf.size), np.int32(write))
        if self.warp_panels:
            args += (np.int32(self.width), np.int32(count if columns else 0))
        k(((threads+255)//256,), (256,), args)

    def read(self, x, start, count):
        if self.direct:
            return self.ch.view(x).reshape(self.count, self.width, self.spin)[start:start+count]
        a = self.xp.empty((count, self.width, self.spin), dtype=x.dtype)
        self.transfer(x, a, start, False)
        return a


def _tiles(count, words, workspace, dtype):
    unit = max(1, words)*np.dtype(dtype).itemsize
    width = workspace//unit
    if not width:
        raise MemoryError(f"One spectator needs {unit} bytes, workspace is {workspace}")
    for start in range(0, count, width):
        yield start, min(width, count-start)


def _cpu_panels(a, b, budget):
    """Turn repeated narrow products with a shared left factor into wide GEMMs."""
    if a.ndim != 2 or b.ndim != 3 or min(a.shape) < 128 or b.shape[2] >= 128:
        return a @ b
    m, k = a.shape
    n = b.shape[2]
    batch = min(len(b), budget//((k+m)*n*b.itemsize))
    if batch < 4:
        return a @ b
    out = np.empty((len(b), m, n), dtype=b.dtype)
    for i in range(0, len(b), batch):
        group = b[i:i+batch]
        panel = group.transpose(1, 0, 2).reshape(k, -1)
        out[i:i+batch] = (a @ panel).reshape(m, -1, n).transpose(1, 0, 2)
        del panel
    return out


class _Maps(dict):
    """FP32 proposals can borrow a temporary view of a large FP64 factor."""

    def __missing__(self, dtype):
        if dtype != np.float32:
            raise KeyError(dtype)
        return self[np.float64].astype(dtype)

    def columns(self):
        if np.float32 in self:
            return self[np.float32]
        return self[np.float64].astype(np.float32, order="F")


def _action(a, g, s, kind, size, gemm):
    n, r, d = a.shape
    if kind == "dense":
        return gemm(a.reshape(n, -1), g).reshape(n, -1, size)
    if kind == "space":
        return gemm(g, a)
    if kind == "csr_spin":
        z = (s @ a.reshape(-1, d).T).T.reshape(n, -1, size)
        return gemm(g, z)
    if kind == "csr_orbital":
        z = gemm(g, a).reshape(-1, s.shape[1])
        return (s @ z.T).T.reshape(n, -1, size)
    if kind == "spin":
        z = gemm(a.reshape(-1, d), s).reshape(n, -1, size)
        return gemm(g, z)
    z = gemm(g, a).reshape(-1, len(s))
    return gemm(z, s).reshape(n, -1, size)


class _Contraction:
    """Accumulate all terms connecting two fixed channels with identical spectators."""

    def __init__(self, src, dst, workspace, fast_fp32=False):
        self.src, self.dst, self.workspace = src, dst, workspace
        assert src.count == dst.count
        self.words = 0
        self.factors = []
        self.dense = None
        self.ops = []
        self.flops = 0
        self.fast_fp32 = fast_fp32
        self.spin_columns = None

    def add(self, ops, g, s, store, max_dense, spaces, mixed):
        r, d = self.src.width, self.src.spin
        l, e = self.dst.width, self.dst.spin
        self.ops.append(",".join(ops) if ops else "internal")
        g = g.reshape(r, l, -1)
        if s is None:
            self.flops += 2*r*l*e*self.src.count
            # Equal-slot ladders are identical for every spectator spin
            # and for every value of an untouched pair's exchange parity.
            t = self.src.ch
            sign = tuple(p.sign for p, n in zip(t.pairs, "cv") if n in "".join(ops))
            size = tuple(k for k, n in zip(t.sector, "cv") if n in "".join(ops))
            key = ops, size, sign
            if key not in spaces:
                spaces[key] = store(g[:, :, 0].T)
            self.factors.append(("space", spaces[key], None))
        elif issparse(s):
            # s initially groups rows by (output spin, active index).
            k = g.shape[-1]
            self.words = max(self.words, min(r*e, l*d)*k)
            if r*e <= l*d:
                mode = "csr_spin"
                matrix = s[np.arange(e*k).reshape(e, k).T.ravel()]
                orbital = g.transpose(1, 0, 2).reshape(l, -1)
                self.flops += 2*r*(matrix.nnz + k*e*l)*self.src.count
            else:
                mode = "csr_orbital"
                matrix = s.reshape((e, k*d)).tocsr()
                orbital = g.transpose(1, 2, 0).reshape(-1, r)
                self.flops += 2*l*(matrix.nnz + k*d*r)*self.src.count
            matrix.sort_indices()
            maps = store(orbital)
            xp = self.src.xp
            if xp is not np:
                from cupyx.scipy.sparse import csr_matrix as device_csr
                matrix = device_csr(matrix)
            spin = {np.float64: matrix}
            if mixed:
                # Both precisions share the same CSR graph. Only cast values.
                arrays = matrix.data.astype(np.float32), matrix.indices, matrix.indptr
                spin[np.float32] = type(matrix)(arrays, shape=matrix.shape)
            self.factors.append((mode, maps, spin))
        elif r == l == 1 or (r*l*d*e <= max_dense and (len(s) > 1 or r*l == 1)):
            val = g.reshape(r*l, -1) @ s.reshape(len(s), -1)
            val = val.reshape(r, l, e, d).transpose(0, 3, 1, 2).reshape(r*d, l*e)
            if self.dense is None:
                self.flops += 2*r*d*l*e*self.src.count
                self.dense = store(val)
                self.factors.append(("dense", self.dense, None))
            else:
                for dtype, mat in self.dense.items():
                    mat += store(val, (dtype,))[dtype]
        else:
            k = len(s)
            self.words = max(self.words, min(r*e, l*d)*k)
            if r*e <= l*d:
                self.flops += 2*r*k*e*(d+l)*self.src.count
                transform = s.transpose(2, 0, 1).reshape(d, -1)
                self.factors.append(("spin", store(g.transpose(1, 0, 2).reshape(l, -1)),
                                     store(transform)))
            else:
                self.flops += 2*l*k*d*(e+r)*self.src.count
                transform = s.transpose(0, 2, 1).reshape(-1, e)
                self.factors.append(("orbital", store(g.transpose(1, 2, 0).reshape(-1, r)),
                                     store(transform)))
            if (self.fast_fp32 and self.src.count >= 4 and len(self.factors) == 1
                    and transform.size >= 65536 and 16*np.count_nonzero(transform) <= transform.size):
                from scipy.sparse import csr_matrix
                from .csf_cuda import SpinPanel
                t = csr_matrix(transform.T).astype(np.float32)
                if max(t.shape) < 1 << 20 and np.diff(t.indptr).max() <= 128:
                    self.spin_columns = SpinPanel(t, self.src.xp)

    def scratch(self):
        src, dst = self.src, self.dst
        read = 0 if src.direct else src.width*src.spin
        write = dst.width*dst.spin*(1+int(len(self.factors) > 1))
        return read+write+self.words

    def can_strip(self):
        # A single spectator can still have a very wide direct output
        # (for example a CAS-to-double-excitation outer product).
        return (self.src.count == 1 and self.src.direct and self.dst.direct
                and len(self.factors) == 1 and self.factors[0][0] == "spin")

    def minimum(self):
        return self.words+self.dst.spin if self.can_strip() else self.scratch()

    def _strips(self, x, y, gemm):
        src, dst, dtype = self.src, self.dst, x.dtype.type
        _, g, s = self.factors[0]
        b = gemm(src.ch.view(x).reshape(-1, src.spin), s[dtype]).reshape(-1, dst.spin)
        out = dst.ch.view(y).reshape(-1, dst.spin)
        panel = g[dtype]
        for start, count in _tiles(dst.width, dst.spin, self.workspace-b.nbytes, dtype):
            sl = slice(start, start+count)
            out[sl] += gemm(panel[sl], b)

    def _columns(self, x, y, gemm):
        """Apply one orbital matrix to wide spin and spectator columns."""
        src, dst = self.src, self.dst
        mode, g, _ = self.factors[0]
        if mode != "space" and self.spin_columns is None:
            return False
        # A spin-first product can consume a direct input without a copy.
        words = self.scratch() + (src.width*src.spin if mode != "spin" and src.direct else 0)
        if (min(src.count, self.workspace//(words*x.itemsize)) < 4 or
                max(src.width, dst.width)*src.count >= 1 << 30):
            return False
        for start, count in _tiles(src.count, words, self.workspace, x.dtype):
            if mode == "spin":
                a = src.read(x, start, count)
                z = self.spin_columns.columns(a, lower=dst.spin)
                del a
            else:
                z = src.xp.empty((src.width, count, src.spin), dtype=x.dtype)
                src.transfer(x, z, start, False, columns=True)
            w = gemm(g.columns(), z.reshape(len(z), -1)).reshape(-1, count, z.shape[-1])
            del z
            if mode == "orbital":
                a = self.spin_columns.columns(w, orbitals=dst.width)
                dst.transfer(y, a, start, True)
                del a
            else:
                dst.transfer(y, w, start, True, columns=True)
            del w
        return True

    def apply(self, x, y, gemm=matmul):
        src, dst, dtype = self.src, self.dst, x.dtype.type
        if (self.fast_fp32 and dtype == np.float32 and len(self.factors) == 1
                and src.count >= 4 and max(src.width, dst.width) >= 128
                and self._columns(x, y, gemm)):
            return
        if self.scratch()*x.itemsize > self.workspace and self.can_strip():
            self._strips(x, y, gemm)
            return
        for start, count in _tiles(src.count, self.scratch(), self.workspace, dtype):
            a = src.read(x, start, count)
            w = None
            for mode, g, s in self.factors:
                z = _action(a, g[dtype], None if s is None else s[dtype], mode, dst.spin, gemm)
                if w is None:
                    w = z
                else:
                    w += z
                del z
            dst.transfer(y, w, start, True)
            del a, w

# Products with a common lower spin space. Keep the two single-leg squares
# separate: these are included in the one-slot commutator or dense action.
_EXCHANGE = {("vc", "cv"), ("vc", "av"), ("vc", "ca"), ("va", "cv"),
             ("ac", "cv"), ("va", "ca"), ("ac", "av")}


class _Exchange:
    """Accumulate T G T^t once across exchange parities and excitation classes.

    T creates hp, h or p slots over the same spectator CSFs. For each tile
    reduce every input into that smaller space, mix orbitals there, then
    scatter each output once. No point-group selection is used.
    """

    def __init__(self, graph, channels, common, terms, panel, store, xp, workspace, sparse=False, dtypes=(np.float64,),
                 warp_panels=False, fast_fp32=False):
        self.xp, self.workspace = xp, workspace
        self.parts = []
        self.projectors = {}
        self.fast_fp32 = fast_fp32
        self.column_spin = {}
        self.d = graph.size(*common)
        width = peak = self.flops = 0
        ranges = {}
        if not self.d:
            return
        for name, kind in RAISE.items():
            sector = tuple(n+int(k in kind) for n, k in zip(common, "hp"))
            if sector not in channels:
                continue
            u = graph.create(*common, kind)
            u = u.reshape(-1, graph.size(*sector), self.d)
            u = u.transpose(1, 0, 2).reshape(u.shape[1], -1)
            u = u*sqrt(prod(n for n, k in zip(sector, "hp") if k in kind))
            for ch in channels[sector]:
                v = panel(ch, common)
                m = v.width*(graph.a if "a" in name else 1)
                sl = slice(width, width+m)
                self.count = v.count
                spin = ch.csf.T @ u
                if sparse is True or (sparse == "auto" and spin.size >= 65536
                                      and 16*np.count_nonzero(spin) <= spin.size):
                    from .csf_leg import _projection
                    self.projectors[v] = {dt: _projection(spin, xp, dt, True, warp_panels)
                                          for dt in dtypes}
                    self.parts.append((v, sl, None))
                else:
                    self.parts.append((v, sl, store(spin)))
                if self.fast_fp32 and self.count >= 4:
                    from .csf_leg import _projection
                    pair = self.projectors.get(v, {}).get(np.float32)
                    if pair is None and 16*np.count_nonzero(spin) <= spin.size:
                        pair = _projection(spin, xp, np.float32, True, True)
                    if pair is not None and hasattr(pair[0], "columns"):
                        self.column_spin[v] = pair
                self.flops += 4*self.count*m*self.d*v.spin
                peak = max(peak, v.width*v.spin + m*self.d)
            width += m
            ranges[name] = sl
        if not self.parts:
            return
        self.width = width
        g = np.zeros((width, width))
        for left, right in _EXCHANGE:
            if left not in ranges or right[::-1] not in ranges:
                continue
            dst, src = ranges[left], ranges[right[::-1]]
            # Pair order is closed, virtual, active. The right operator
            # annihilates, so its two original indices are reversed.
            i, j = ((1, 0) if left[1] == "c" else (0, 1))
            k, l = ((2, 3) if right[0] == "c" else (3, 2))
            scale, eri = terms[left, right]
            g[dst, src] = scale*eri.transpose(i, j, k, l).reshape(g[dst, src].shape)
        self.g = store(g)
        self.flops += 2*self.count*width*width*self.d
        self.words = 2*width*self.d+peak
        self.fast_fp32 = (self.fast_fp32 and len(self.column_spin) == len(self.parts)
                          and self.count*width < 1 << 30 and width >= 128)

    def _columns(self, x, y, gemm):
        for start, count in _tiles(self.count, self.words, self.workspace, x.dtype):
            z = self.xp.zeros((self.width, count, self.d), dtype=x.dtype)
            for v, sl, _ in self.parts:
                a = v.read(x, start, count)
                self.column_spin[v][1].columns(a, lower=self.d, out=z[sl])
                del a
            w = gemm(self.g.columns(), z.reshape(self.width, -1)).reshape(z.shape)
            del z
            for v, sl, _ in self.parts:
                a = self.column_spin[v][0].columns(w[sl], orbitals=v.width)
                v.transfer(y, a, start, True)
                del a
            del w

    def apply(self, x, y, gemm=matmul):
        dtype = x.dtype.type
        if self.fast_fp32 and dtype == np.float32:
            self._columns(x, y, gemm)
            return
        for start, count in _tiles(self.count, self.words, self.workspace, dtype):
            z = self.xp.zeros((count, self.width, self.d), dtype=dtype)
            for v, sl, mats in self.parts:
                a = v.read(x, start, count)
                a = a.reshape(-1, v.spin)
                if mats is None:
                    u = (self.projectors[v][dtype][1] @ a.T).T
                else:
                    u = gemm(a, mats[dtype])
                z[:, sl] += u.reshape(count, -1, self.d)
                del a, u
            w = gemm(self.g[dtype], z)
            del z
            for v, sl, mats in self.parts:
                src = w[:, sl].reshape(count, v.width, -1)
                if mats is None:
                    t = self.xp.ascontiguousarray(src.reshape(count*v.width, -1))
                    a = (self.projectors[v][dtype][0] @ t.T).T.reshape(count, v.width, v.spin)
                    del t
                else:
                    a = gemm(src, mats[dtype].T)
                del src
                v.transfer(y, a, start, True)
                del a
            del w


class _Legs:
    def __init__(self, legs):
        self.legs = legs

    def apply(self, x, y, gemm=matmul):
        self.legs[x.dtype.type].apply(x, y, gemm)


class _ColumnGroup:
    """Combine terms that read or write one wide orbital panel.

    Stack spin-first inputs vertically and concatenate their orbital
    factors horizontally. Stack orbital-first factors vertically to reuse
    the gathered input. The two orientations use their own actual factors.
    """

    def __init__(self, center, incoming, outgoing):
        v = self.panel = center.src
        self.workspace = center.workspace
        self.incoming, self.outgoing = [], []
        extra_in = extra_out = 0
        self.rows_in, self.rows_out = 0, 0
        self.center = center.factors[0][1]
        for b in incoming:
            for _, g, s in b.factors:
                width = g[np.float64].shape[1]
                sl = slice(self.rows_in, self.rows_in+width)
                self.rows_in = sl.stop
                self.incoming.append((b.src, sl, b.spin_columns if len(b.factors) == 1 else None, s, g))
                extra_in = max(extra_in, b.src.width*b.src.spin + width*v.spin)
        # Put the square product last so it does not seed the summation
        # of the narrower terms in the same FP32 dot.
        self.rows_in += v.width
        for b in outgoing:
            for _, g, s in b.factors:
                width = g[np.float64].shape[0]
                sl = slice(self.rows_out, self.rows_out+width)
                self.rows_out = sl.stop
                self.outgoing.append((b.dst, sl, b.spin_columns if len(b.factors) == 1 else None, s, g))
                extra_out = max(extra_out, b.dst.width*b.dst.spin + width*v.spin)
        self.words = max(self.rows_in*v.spin+max(extra_in, max(v.width, self.rows_out)*v.spin),
                         self.rows_out*v.spin+extra_out)
        self.nbytes = 4*v.width*(self.rows_in+self.rows_out)

    def prepare(self):
        v, xp = self.panel, self.panel.xp
        self.left = xp.empty((v.width, self.rows_in), np.float32, order="F")
        self.left[:, -v.width:] = self.center[np.float64]
        for _, sl, _, _, g in self.incoming:
            self.left[:, sl] = g[np.float64]
        self.right = xp.empty((self.rows_out, v.width), np.float32, order="F")
        for _, sl, _, _, g in self.outgoing:
            self.right[sl] = g[np.float64]

    def apply(self, x, y, gemm=matmul):
        v, d = self.panel, self.panel.spin
        for start, count in _tiles(v.count, self.words, self.workspace, x.dtype):
            z = v.xp.empty((self.rows_in, count, d), dtype=x.dtype)
            v.transfer(x, z[-v.width:], start, False, columns=True)
            for src, sl, spin, s, _ in self.incoming:
                a = src.read(x, start, count)
                if spin is not None:
                    spin.columns(a, lower=d, out=z[sl], accumulate=False)
                else:
                    z[sl] = gemm(a.reshape(count, -1), s[np.float32]).reshape(count, -1, d).swapaxes(0, 1)
                del a
            w = gemm(self.left, z.reshape(self.rows_in, -1)).reshape(v.width, count, d)
            v.transfer(y, w, start, True, columns=True)
            del w
            t = gemm(self.right, z[-v.width:].reshape(v.width, -1)).reshape(self.rows_out, count, d)
            del z
            for dst, sl, spin, s, _ in self.outgoing:
                if spin is not None:
                    a = spin.columns(t[sl], orbitals=dst.width)
                else:
                    a = gemm(t[sl].swapaxes(0, 1).reshape(count, -1), s[np.float32]).reshape(count, 1, -1)
                dst.transfer(y, a, start, True)
                del a
            del t


def _group_columns(blocks, budget):
    """Fuse FP32 proposals under a separate cap on persistent factor storage."""
    maps = [b for b in blocks if isinstance(b, _Contraction)]
    replaced, groups = set(), {}
    # Prefer the largest panels if only some groups fit in memory.
    for b in sorted(maps, key=lambda b: b.src.width*b.src.spin*b.src.count, reverse=True):
        v = b.src
        if (v is not b.dst or v.direct or v.width < 128 or v.count < 4 or
                v.count*v.width >= 1 << 30 or len(b.factors) != 1 or b.factors[0][0] != "space"):
            continue

        def usable(q, side, mode):
            if q in replaced or side.width*side.count >= 1 << 30:
                return False
            if side.width != 1 and not (len(q.factors) == 1 and q.spin_columns is not None):
                return False
            return all(item[0] == mode for item in q.factors)

        incoming = [q for q in maps if q.dst is v and usable(q, q.src, "spin")]
        outgoing = [q for q in maps if q.src is v and usable(q, q.dst, "orbital")]
        if not incoming or not outgoing:
            continue
        group = _ColumnGroup(b, incoming, outgoing)
        if group.nbytes > budget or group.words*4*4 > b.workspace:
            continue
        group.prepare()
        budget -= group.nbytes
        replaced.update(incoming+outgoing)
        groups[b] = group
    return [groups.get(b, b) for b in blocks if b not in replaced]


class StreamHamiltonian(Hamiltonian):
    """Single-RHS H over every CSF. Only host Davidson vectors cross PCIe."""

    def __init__(self, data, xp=np, *, workspace_bytes=2 << 30, dense_bytes=None,
                 mixed=False, legs=True, exchange=True, sparse=False, verbose=False,
                 factorized=False, compact_maps=False, refresh_gemm=None, host=None, warp_panels=False,
                 fast_fp32=False, sparse_transitions=None):
        workspace = index(workspace_bytes)
        if workspace <= 0:
            raise ValueError("Expected a positive workspace budget")
        args = [int(data[k]) for k in ("nclosed", "nfrozen", "nact", "nelec_active")]
        graph, channels, terms = self._prepare(data["h1"], data["df"], float(data["enuc"]), *args, xp)
        if self.dim != graph.dimension(args[0]-args[1], len(data["h1"])-args[0]-args[2]):
            raise ArithmeticError("CSF channel and occupation counts differ")
        self.mixed = mixed
        self.fast_fp32 = bool(fast_fp32 and xp is not np and mixed and warp_panels)
        self.refresh_gemm = refresh_gemm
        self.check_gemm = None
        self.scratch_pool = None
        self.diag = np.zeros(self.dim)
        self.blocks, self.seeds, self.internal = [], [], []
        self.to_cas = []
        self.cache = {}
        self.dtypes = (np.float64, np.float32) if mixed else (np.float64,)
        kernels = {dtype: _kernel(xp, dtype, warp_panels) for dtype in self.dtypes}
        free = available(xp)
        self.workspace = min(workspace, free//5)
        self.cpu_pack = min(64 << 20, self.workspace//8) if xp is np and factorized else 0
        # Cap individual dense maps. The rest are exact split contractions.
        if dense_bytes is None:
            dense_bytes = min(256 << 20, free//64)
        if dense_bytes < 0:
            raise ValueError("Expected a nonnegative limit per dense map")
        max_dense = index(dense_bytes)//8
        if xp is not np and (16+8*int(mixed))*self.dim+self.workspace > free:
            raise MemoryError("Device cannot hold a CSF input, output and workspace")

        def store(a, dtypes=self.dtypes):
            # Recast locally on the device instead of keeping a second
            # copy. Construct merged maps in double precision in this case.
            if compact_maps and a.size >= 1 << 18 and np.float64 in dtypes:
                dtypes = (np.float64,)
            return _Maps({dt: xp.asarray(np.ascontiguousarray(a, dtype=dt)) for dt in dtypes})

        def panel(ch, common):
            key = ch.selection.start, common
            if key not in self.cache:
                self.cache[key] = _Panel(ch, common, xp, kernels, host, warp_panels)
            return self.cache[key]

        use_legs = set()
        if legs:
            from .csf_leg import Leg, leg_kind
            for sector, group in channels.items():
                for axis, kind in enumerate("hp"):
                    if not sector[axis] or (not axis and not factorized):
                        continue
                    # Switching the touched leg also swaps the parity
                    # that labels independent spectator groups.
                    n = len(terms["vv" if axis else "cc",][1])
                    limit = max_dense if axis else min(max_dense, 1 << 18)
                    if max((ch.shape[2]*n)**2 for ch in group) <= limit:
                        continue
                    use_legs.add((sector, kind))
                    for sign in sorted(set(ch.pairs[1-axis].sign for ch in group)):
                        subset = [ch for ch in group if ch.pairs[1-axis].sign == sign]
                        mats = {dt: Leg(graph, subset, kind, terms, xp, workspace_bytes=self.workspace,
                                        dtype=dt, sparse=sparse, warp_panels=warp_panels,
                                        fast_fp32=self.fast_fp32) for dt in self.dtypes}
                        mats[np.float64].add_diag(self.diag)
                        self.blocks.append(_Legs(mats))

        def skip(initial, ops):
            # The projected exchange action already contains these
            # off-diagonal blocks. Only vc,cv has a diagonal contribution.
            if factorized and exchange and ops in _EXCHANGE and ops != ("vc", "cv"):
                return True
            return bool(use_legs) and (initial, leg_kind(ops)) in use_legs

        if exchange:
            for common in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                term = _Exchange(graph, channels, common, terms, panel, store, xp, self.workspace,
                                 sparse=factorized and sparse, dtypes=self.dtypes, warp_panels=warp_panels,
                                 fast_fp32=self.fast_fp32)
                if term.parts:
                    self.blocks.append(term)
        groups, spaces = {}, {}
        if sparse_transitions is None:
            # Largest two-active-index spin tensor before exchange projection.
            # Leave space for the remaining blocks, CI vectors and panels.
            d = max(graph.size(*sector) for sector in channels)
            sparse_transitions = bool(sparse and factorized and
                                      8*(graph.a*d)**2 > max(self.workspace, free//8))
        self.sparse_transitions = sparse_transitions
        operators = self._operators(graph, channels, terms, skip, reuse_ladders=factorized,
                                    sparse_transitions=sparse_transitions)
        for src, dst, common, ops, g, s in operators:
            if ops and s is not None and (not s.nnz if issparse(s) else not np.any(s)):
                continue
            if src is dst:
                r = Layout(src, common)
                Block(src, dst, common).add_diagonal(g.reshape(r.width, r.width, -1), s, np, self.diag)
            if exchange and ops in _EXCHANGE and max(common) <= 1:
                continue
            if not ops:
                self.internal.append((src, s[0]))
                if src.sector == (0, 0):
                    self.hpp = s[0].copy()
                s = s-self.constant*np.eye(len(s[0]))[None]
            key = src.selection.start, dst.selection.start, common
            if key not in groups:
                b = _Contraction(panel(src, common), panel(dst, common), self.workspace, self.fast_fp32)
                groups[key] = b
                self.blocks.append(b)
                if src.sector == (0, 0):
                    self.seeds.append(b)
                elif dst.sector == (0, 0):
                    self.to_cas.append(b)
            # Reserve the largest dense maps for a single touched external
            # orbital. Higher-order couplings are cheaper in factored form.
            limit = max_dense if ops in (("ac", "ca"), ("cc", "aa"), ("va", "av"),
                                          ("vv", "aa")) else min(max_dense, 6 << 20)
            groups[key].add(ops, g, s, store, limit, spaces, mixed)
        for b in groups.values():
            if 8*b.minimum() > self.workspace:
                raise MemoryError(f"Need at least {8*b.minimum()} bytes of orbital workspace")
        self.proposals = self.blocks
        sync(xp)
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()
            xp.get_default_pinned_memory_pool().free_all_blocks()
            want = (16+8*int(mixed))*self.dim + self.workspace
            if available(xp) < want:
                raise MemoryError(f"Need {want} more bytes for CSF vectors and workspace")
            if compact_maps:
                # Isolate short-lived panels from input/output and factor
                # allocations. Splits coalesce at each contraction boundary.
                # Borrow the seed allocation from the caller's default pool
                # to respect its memory limit and include it in accounting.
                self.scratch_pool = xp.cuda.MemoryPool(xp.get_default_memory_pool().malloc)
                def peak(b):
                    if isinstance(b, _Legs):
                        leg = b.legs[np.float64]
                        return leg.row_bytes*leg.row_tile*leg.orbital_tile
                    if isinstance(b, _Exchange):
                        return 8*b.words*b.count
                    return 8*b.scratch()*b.src.count

                seed = min(self.workspace, max(map(peak, self.blocks)))
                self.scratch_pool.malloc(seed)
            if self.fast_fp32:
                budget = min(self.workspace//8, max(0, available(xp)-want)//8)
                try:
                    self.proposals = _group_columns(self.blocks, budget)
                except xp.cuda.memory.OutOfMemoryError:
                    self.proposals = self.blocks
        if verbose:
            print("Full CSFs", self.dim, "maps", len(self.blocks), "seeds", len(self.seeds),
                  "leg sectors", sorted(use_legs), "free", available(xp), flush=True)

    def _contract(self, x, blocks, gemm):
        y = self.xp.zeros_like(x)
        pool = self.scratch_pool
        if self.cpu_pack and gemm is matmul:
            from functools import partial
            gemm = partial(_cpu_panels, budget=self.cpu_pack)
        with nullcontext() if pool is None else self.xp.cuda.using_allocator(pool.malloc):
            for b in blocks:
                b.apply(x, y, gemm)
        return y

    def _apply(self, x, blocks, approx, gemm=matmul):
        if x.shape != (self.dim,) or x.dtype != np.float64 or not x.flags.c_contiguous:
            raise ValueError("Expected one contiguous FP64 CSF vector")
        a = x.astype(np.float32) if approx else x
        y = self._contract(a, blocks, gemm)
        del a
        # Reintroduce the closed-shell energy in FP64 even for proposals.
        out = y.astype(np.float64, copy=False)
        del y
        for start in range(0, self.dim, 1 << 23):
            s = slice(start, start+(1 << 23))
            out[s] += self.constant*x[s]
        return out

    def apply(self, x):
        return self._apply(x, self.blocks, False)

    def apply_refresh(self, x):
        """Optional checked high-precision GEMMs for the first Ritz refresh only."""
        return self._apply(x, self.blocks, False, self.refresh_gemm or matmul)

    def apply_check(self, x):
        """Optional independent 20-modulus check, otherwise physical FP64."""
        return self._apply(x, self.blocks, False, self.check_gemm or matmul)

    def project_cas(self, x):
        """Return P H Q x without a full-size destination or a scalar shift."""
        if x.shape != (self.dim,) or x.dtype != np.float64 or not x.flags.c_contiguous:
            raise ValueError("Expected a full contiguous FP64 CSF vector")
        y = self.xp.zeros(self.cas, dtype=x.dtype)
        pool = self.scratch_pool
        with nullcontext() if pool is None else self.xp.cuda.using_allocator(pool.malloc):
            for b in self.to_cas:
                b.apply(x, y)
        return y

    def apply_cas(self, x):
        """Exact action when the caller guarantees a vector supported on the CAS."""
        return self._apply(x, self.seeds, False)

    def apply_reduced(self, x):
        """FP32 proposal minus the scalar shift, restored by the caller in FP64."""
        if not self.mixed or x.shape != (self.dim,) or x.dtype != np.float32 or not x.flags.c_contiguous:
            raise ValueError("Reduced action requires mixed=True and a contiguous FP32 input")
        return self._contract(x, self.proposals, matmul)

    def apply_approx(self, x):
        if not self.mixed:
            raise ValueError("Build with mixed=True to enable approximate actions")
        return self._apply(x, self.proposals, True)
