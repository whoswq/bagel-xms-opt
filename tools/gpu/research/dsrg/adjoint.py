# SPDX-License-Identifier: GPL-3.0-or-later
"""Reverse sweep on the same GUGA, DF and generated Wick program as solve()."""
from functools import lru_cache
from math import prod
from operator import matmul
from time import perf_counter

import numpy as np

from .adjoint_blocks import AmplitudeAdjoint
from .adjoint_density import ci_pullback, contract_roots, project_pullback
from .codegen import gemm_plan, program, transpose_cuda, transpose_groups, transpose_program
from .cp_adjoint import dsrg_pullback
from .density import average, rotate
from .solver import _compute, _host, _sync
from ..common.df import workspace_bytes


def _sym(x):
    return (x+x.T)*.5


def _skew(x):
    return (x-x.T)*.5


@lru_cache(1)
def _cuda_transposes(xp):
    """Compile only the Wick programs, independent of geometry and size."""
    plans, code = {}, []
    for sector, terms in program().items():
        if sector == "2h2p":
            continue
        for left in (True, False):
            for key, rows in transpose_groups(terms, left):
                if rows not in plans:
                    name = "dsrg_vjp_"+str(len(code))
                    src, ranks, keys, width = transpose_cuda(name, rows)
                    plans[rows] = (name, ranks, keys, width)
                    code.append(src)
    module = xp.RawModule(code="\n".join(code))
    try:
        return {rows: (module.get_function(name), ranks, keys, width)
                for rows, (name, ranks, keys, width) in plans.items()}
    except xp.cuda.compiler.CompileException:
        return {}


def _small_transpose(xp, coeff, other, terms, left):
    groups = transpose_groups(terms, left)
    if 1 not in coeff or any(k not in other or not 0 < other[k].size <= 1 << 20
                             for k, rows in groups):
        return None
    nu = len(coeff[1])
    plans = _cuda_transposes(xp)
    schedule = []
    for key, rows in groups:
        if rows not in plans:
            return None
        kernel, ranks, keys, width = plans[rows]
        target = other[key]
        if nu**width > 128 or target.size*nu**width > 1 << 23:
            return None
        args = tuple(coeff[r] for r in ranks)+tuple(other[k] for k in keys)
        if any(not t.flags.c_contiguous or t.dtype != np.float64 for t in args):
            return None
        dims = dict(zip(key, target.shape))
        dims["u"] = nu
        if (any(coeff[r].shape != (nu,)*(2*r) for r in ranks) or
                any(other[k].shape != tuple(dims[i] for i in k) for k in keys)):
            return None
        dims = (target.size, dims.get("c", 1), nu, dims.get("v", 1))
        schedule.append((key, kernel, tuple(map(np.int32, dims))+args))
    out = {}
    for key, kernel, args in schedule:
        t = out[key] = xp.empty(other[key].shape)
        kernel(((t.size+127)//128,), (128,), args+(t,))
    return out


def _transpose(xp, coeff, other, terms, left):
    if xp is not np:
        result = _small_transpose(xp, coeff, other, terms, left)
        if result is not None:
            return result
    result = {}
    for rank, source, key, eq, factor in transpose_program(terms, left):
        if xp is np and rank:
            t = xp.einsum(eq, coeff[rank], other[source], optimize=True)
        else:
            # The transpose can be an outer product, including a scalar.
            # Reuse the Wick plan instead of invoking the einsum optimizer
            # once per term, sector and target.
            axes, perm = gemm_plan(eq)
            x, y = coeff[rank], other[source]
            if axes[0]:
                t = xp.tensordot(x, y, axes).transpose(perm)
            else:
                t = (x.reshape(x.shape+(1,)*y.ndim)*y).transpose(perm)
        if key in result:
            if factor == -1.:
                result[key] -= t
            else:
                result[key] += t if factor == 1. else factor*t
        else:
            result[key] = t if factor == 1. else factor*t
    return result


def _field(xp, b, dest, sl, density, weight, cap, variable):
    """Reverse J[D]-K[D]/2. Both input DF legs and D are symmetric."""
    n, cols, count = b.shape[1], dest.shape[-1], len(density)
    if not count:
        return None
    bar = xp.zeros_like(density)
    width = min(len(b), cap//(8*(3*n*n+6*n*count)))
    if not width:
        raise MemoryError("one DF Fock adjoint slab exceeds the workspace")
    for start in range(0, len(b), width):
        end = start+width
        x, y = b[start:end], dest[start:end]
        occ = x[:, :, sl]
        a = x.reshape(len(x), -1) @ weight.ravel()
        j = occ[:, sl].reshape(len(x), -1) @ density.ravel()
        y += j[:, None, None]*weight[:, :cols]
        if cols < n:
            # Store the missing OV transpose alongside VO. Exchange has
            # only occupied columns, so only J contributes an OV transpose.
            y[:, cols:] += j[:, None, None]*weight[:cols, cols:].T
        y[:, sl, sl] += a[:, None, None]*density
        z = weight @ occ
        y[:, :, sl] -= z @ density
        if variable:
            bar += (a @ x[:, sl, sl].reshape(len(x), -1)).reshape(bar.shape)
            bar -= .5*(occ.reshape(-1, count).T @ z.reshape(-1, count))
    return _sym(bar)


class Adjoint:
    """One model space and its energy intermediates, reused for all seeds.

    All quantities except the small projected energies and root rotations
    live on xp. An amplitude sector that cannot be cached is recomputed
    from stationary DF legs. No geometry-dependent cache survives the call.
    """

    def __init__(self, data, *, xp=np, resident=None, s=.5, max_mib=2048):
        if not 0. <= s < np.inf:
            raise ValueError("expected a finite nonnegative flow parameter")
        self.xp, self.s = xp, s
        self.c, self.a, self.k = (int(data[key]) for key in ("nclosed", "nact", "nfrozen"))
        self.p = self.c-self.k
        self.o = self.p+self.a
        self.active = slice(self.c, self.c+self.a)
        self.cap = workspace_bytes(xp, max_mib)
        if resident is None:
            resident = {key: xp.asarray(data[key], dtype=xp.float64) for key in ("h1", "df", "ci")}
        self.data = resident
        self.total = {}
        self.cache = {}
        self.ci_three = None
        self.cached_bytes = 0
        self.recomputed = 0
        self.energy = _compute(data, xp, s, "no2b", max_mib, True, matmul, response=self)
        self.amp = AmplitudeAdjoint(xp, self.leg, self.eps, self.f, self.P.g,
                                    self.p, self.a, s, self.cap//2, blocks=self.blocks)
        del self.leg
        self._sectors = []
        dims = dict(c=self.p, u=self.a, v=len(self.f)-self.o)
        for name, terms in program().items():
            if not s or name=="2h2p":
                continue
            keys = sorted({x.left for x in terms} | {x.right for x in terms})
            sizes = [prod(dims[i] for i in key) for key in keys]
            if min(sizes):
                if 8*(6*sum(sizes)+10*max(sizes)) > self.cap*3//4:
                    raise MemoryError("insufficient scratch for "+name+" amplitude adjoints")
                self._sectors.append((name, terms, keys))

    def reference(self, op, one, two, fc, u):
        self.op, self.one, self.two, self.fc, self.u = op, one, two, fc, u

    def frame(self, leg, eps, f, project, blocks):
        self.leg, self.eps, self.f, self.P, self.blocks = leg, eps, f, project, blocks

    def accumulate(self, coeff):
        # The projection is linear in the bare operators. Retain one set,
        # including one W3, rather than every sector's coefficient arrays.
        for rank, value in coeff.items():
            if rank in self.total:
                self.total[rank] += value
            else:
                self.total[rank] = value

    def retain(self, name, m, t):
        """Reuse complete forward sectors within this geometry's budget."""
        size = sum(x.nbytes for table in (m, t) for x in table.values())
        if self.cached_bytes+size+self.data["ci"].nbytes <= self.cap//6:
            self.cache[name] = (m, t)
            self.cached_bytes += size

    def _amplitudes(self, name, keys):
        if name in self.cache:
            return self.cache[name]
        self.recomputed += 1
        return self.blocks.amplitudes(keys)

    def _amplitude_pullback(self, coeff, trace):
        self.amp.zero()
        self.amp.closed_pair(trace)
        for name, terms, keys in self._sectors:
            m, t = self._amplitudes(name, keys)
            dm = _transpose(self.xp, coeff, t, terms, True)
            dt = _transpose(self.xp, coeff, m, terms, False)
            self.amp.add(m, t, dm, dt)
            del m, t, dm, dt
        return self.amp.result()

    def matrix(self, seed, trace, *, df_out=None):
        """Adjoint of trace(seed.T @ H_eff) for a symmetric model seed.

        With a zeroed df_out panel, write full or occupied DF columns
        directly to it and return only the other adjoints.
        """
        xp, u, a, k, c, o = self.xp, self.u, self.a, self.k, self.c, self.o
        b = self.data["df"]
        act, inside = self.active, slice(self.p, o)
        w, (a1, a2) = project_pullback(self.P, self.total, seed, trace)
        bl, bf, bg = self._amplitude_pullback(w, trace)
        a1 += bg[..., None, None]*(self.P.eye/len(seed))
        del w
        a1, a2 = (rotate(xp, x, u[inside, inside].T, rank)
                  for rank, x in enumerate((a1, a2), 1))
        # The nuclear VJP owns zero-initialized, possibly rectangular
        # storage. Independent matrix adjoints retain the full DF tensor.
        db = xp.zeros_like(b) if df_out is None else df_out
        # Constant central frame. The block-diagonal Fock response has
        # already been differentiated by the divided-difference kernels.
        bar = (u @ bl.reshape(len(u), -1)).reshape(bl.shape)
        db[:, k:, k:c+a] += (u[:o, :o] @ bar).transpose(2, 0, 1)
        del bar
        df = xp.zeros_like(self.fc)
        df[k:, k:] = u @ bf @ u.T
        dg = _field(xp, b, db, act, average(xp, self.one), df, self.cap, True)
        a1 += dg[..., None, None]*(self.P.eye/len(seed))
        # H_CAS contains the nuclear term, all closed orbitals (also
        # frozen), the active Fock due to closed orbitals and the bare ERI.
        core = trace*xp.eye(c)
        df[:c, :c] += core
        df[act, act] += _sym(contract_roots(self.one, seed))
        _field(xp, b, db, slice(c), 2*xp.eye(c), df, self.cap, False)
        df[:c, :c] += core
        z = b[:, act, act].reshape(len(b), -1)
        g = contract_roots(self.two, seed).reshape(a*a, a*a)
        db[:, act, act] += (z @ _sym(g)).reshape(len(b), a, a)
        a1 += self.fc[act, act, None, None]*seed
        a2 += .5*(z.T @ z).reshape((a,)*4+(1, 1))*seed
        ci = self.data["ci"]
        dc = ci_pullback(self.op, ci, a1, a2, None, self.cap)
        # Only the trace of the seed multiplies the ensemble three-RDM.
        # Pull it back once, including all contact terms, and keep just
        # one CI-shaped result. Off-diagonal targets never need EEE.
        if trace and 3 in self.total:
            if self.ci_three is None:
                a3 = rotate(xp, self.total[3], u[inside, inside].T, 3)
                self.ci_three = ci_pullback(self.op, ci, xp.zeros_like(a1),
                                            xp.zeros_like(a2), a3, self.cap)
            dc += trace*self.ci_three
        result = dict(h1=_sym(df), ci=dc, enuc=xp.asarray(trace))
        if df_out is None:
            result["df"] = .5*(db+db.swapaxes(1, 2))
        else:
            # VO already includes OV. Only the square block still needs
            # both permutations. Do not overlap reads and writes.
            square = db[:, :db.shape[-1]]
            square += square.swapaxes(1, 2).copy()
            db *= .5
        return result

    def connections(self, seed):
        """Model and linear external terms for a skew-symmetric root seed."""
        xp, u, k, p, o = self.xp, self.u, self.k, self.p, self.o
        mo = xp.zeros_like(self.fc)
        mo[self.active, self.active] = contract_roots(self.one, seed)
        model = dict(ci=self.data["ci"] @ seed, connection=_skew(mo))
        coeff = {0: xp.asarray(0.), 1: 2*contract_roots(self.P.one, seed),
                 2: 2*contract_roots(self.P.two, seed)}
        ext = xp.zeros_like(self.f)
        sl = dict(c=slice(p), u=slice(p, o), v=slice(o, None))
        for name, terms, keys in self._sectors:
            singles = tuple(t for t in terms if len(t.left) == 2)
            if singles:
                _, t = self._amplitudes(name, keys)
                for key, x in _transpose(xp, coeff, t, singles, True).items():
                    ext[sl[key[0]], sl[key[1]]] += x
        mo = xp.zeros_like(self.fc)
        mo[k:, k:] = u @ _skew(ext) @ u.T
        return model, dict(connection=mo)


def _objectives(roots, pairs, external):
    """One diagonal plus traceless differences, and independent pairs.

    The identity part of H_eff, including the closed pair and ensemble
    three-body contribution, cancels in each difference. The CSF model
    connection vanishes in the parallel frame of Response.
    """
    for i in roots:
        yield 0, i, i
    for i, j in pairs:
        yield 0, i, j
        if external:
            yield 2, i, j


def _seeds(frame, tasks, anchor, cols):
    xp, r = frame.xp, frame.vectors
    ci = frame.data["ci"]
    # Write each seed directly to its final batch slot. No list of dense
    # DF adjoints followed by a stack of the entire list.
    fields = dict(h1=frame.fc.shape, ci=ci.shape, connection=frame.fc.shape,
                  df=frame.data["df"].shape[:2]+(cols,), enuc=())
    panel = {name: xp.zeros((len(tasks),)+shape) for name, shape in fields.items()}
    for t, (kind, i, j) in enumerate(tasks):
        s = xp.outer(r[:, i], r[:, j])
        if kind == 0:
            difference = i == j and i != anchor
            if difference:
                s -= xp.outer(r[:, anchor], r[:, anchor])
            values = frame.matrix(_sym(s), float(i == j and not difference),
                                  df_out=panel["df"][t])
        else:
            _, values = frame.connections(_skew(s))
        for name, x in values.items():
            panel[name][t] = x
        del values
    return panel


def nuclear(cp, s, max_mib, roots, pairs, external):
    """Build only requested adjoints and return their Cartesian contractions."""
    xp, info = cp.xp, cp.info
    _sync(xp)
    start = perf_counter()
    # The work partition is chosen from the available memory independently
    # of the orbital labels or the type of accelerator.
    mib = min(max_mib, info["budget_bytes"] / 2**20)
    frame = Adjoint(cp.data, xp=xp, resident=cp.device_data, s=s, max_mib=mib)
    n = len(cp.h)
    tasks = list(_objectives(roots, pairs, external and s != 0))
    anchor = roots[0] if roots else None
    out = xp.empty((len(tasks), cp.natm, 3))
    cols = cp.o if xp is not np and 2*cp.o <= n else n
    size = len(cp.b)*n*cols*8+cp.c.nbytes+2*n*n*8+8
    width = min(cp.work.width(len(tasks)), max(1, frame.cap//(4*size)))
    info["df_seed_bytes"] = width*len(cp.b)*n*cols*8
    _sync(xp)
    built = perf_counter()
    reverse = cp_time = worst = 0.
    batches = 0
    for first in range(0, len(tasks), width):
        batch = tasks[first:first+width]
        tick = perf_counter()
        panel = _seeds(frame, batch, anchor, cols)
        _sync(xp)
        reverse += perf_counter()-tick
        tick = perf_counter()
        # _seeds owns the complete batch. The compact version has
        # already combined the two orientations of the VO block.
        xyz = dsrg_pullback(cp, panel)
        del panel
        batches += info["last_rhs_batches"]
        worst = max(worst, info["last_solve_residual"])
        out[first:first+len(batch)] = xyz
        del xyz
        _sync(xp)
        cp_time += perf_counter()-tick
    if len(roots) > 1:
        out[1:len(roots)] += out[0]
    arrays = _host(xp, out)
    stats = dict(info, method="adjoint", rhs=len(tasks), rhs_block=width,
                 batches=batches, worst_cp_residual=worst,
                 amplitude_cache_bytes=frame.cached_bytes,
                 uncached_sector_calls=frame.recomputed, pair_width=frame.amp.pair_width,
                 result_d2h_bytes=out.nbytes if xp is not np else 0,
                 energy_seconds=built-start, adjoint_seconds=reverse,
                 cp_seconds=cp_time, total_seconds=perf_counter()-start)
    return frame.energy, arrays, stats
