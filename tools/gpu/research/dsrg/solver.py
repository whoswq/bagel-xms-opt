# SPDX-License-Identifier: GPL-3.0-or-later
"""Spin-free SA-DSRG-MRPT2c energies and forward intermediates for the adjoint."""

from operator import index, matmul
from copy import copy
from time import perf_counter
import numpy as np

from ..common import df
from ..common.df import as_host as _host
from .ao import AOFactors
from .codegen import gemm_plan, program
from .density import Project, densities, average, rotate


def _sync(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def _count(data, key):
    return index(np.asarray(data[key]).item())


def _validate(data, xp=np):
    c, a, ne, k = (_count(data, key) for key in ("nclosed", "nact", "nelec_active", "nfrozen"))
    h, ci = np.asarray(data["h1"]), np.asarray(data["ci"])
    b = data["df"]
    if not isinstance(b, (AOFactors, xp.ndarray)):
        b = np.asarray(b)
    if any(x.dtype.kind not in "fiu" for x in (h, ci)):
        raise ValueError("expected real integrals and CSFs")
    if not isinstance(b, AOFactors) and b.dtype.kind not in "fiu":
        raise ValueError("expected real DF factors")
    if (h.ndim != 2 or h.shape != (len(h), len(h)) or not 0 <= k <= c or
            not 0 < a <= len(h)-c or len(b.shape) != 3 or b.shape[1:] != h.shape or not b.shape[0]):
        raise ValueError("invalid orbital dimensions or DF shape")
    if not np.isfinite(h).all() or not np.allclose(h, h.T, atol=1.e-10, rtol=0.):
        raise ValueError("non-Hermitian one-electron matrix")
    if (ci.ndim != 2 or not ci.shape[1] or not np.isfinite(ci).all()
            or np.linalg.norm(ci.T @ ci - np.eye(ci.shape[1])) > 1.e-9):
        raise ValueError("expected orthonormal real CSF columns")
    return c, a, ne, k, np.array(h, dtype=np.float64), b, ci


def _flow(xp, delta, s):
    x = -s*delta*delta
    return -xp.expm1(x)/xp.where(delta == 0., 1., delta), xp.exp(x)


class Blocks:
    """Semicanonical pair integrals. Axis order (i,a,j,b) for (ai|bj)."""

    def __init__(self, xp, leg, fock, eps, p, a, gamma, s, mm=matmul, fuse=False):
        self.mm, self.fuse = mm, fuse
        self.xp, self.s, self.gamma = xp, s, gamma
        sl = {"c": slice(0, p), "u": slice(p, p+a), "v": slice(p+a, None)}
        self.e = {k: eps[v] for k, v in sl.items()}
        self.b = {i+j: xp.ascontiguousarray(leg[sl[j], sl[i]].swapaxes(0, 1))
                  for i in "cu" for j in "uv"}
        self.f = {k: fock[sl[k[0]], sl[k[1]]] for k in ("cu", "cv", "uv")}
        self.gap = {i+j: self.e[i][:, None]-self.e[j] for i in "cu" for j in "uv"}

    def tiles(self, keys, cap):
        """Split one singly occurring external slot shared by all Wick terms."""
        sizes = [int(np.prod([len(self.e[l]) for l in k], dtype=int)) for k in keys]
        if not max(sizes):
            return
        needed = 8*(2*sum(sizes)+6*max(sizes))
        if needed <= cap:
            yield self
            return
        # If a slot occurs twice, an exchange term can connect distinct
        # tiles. The closed-pair specialization handles that case separately.
        unique = [l for l in "cv" if all(k.count(l) == 1 for k in keys)]
        if not unique:
            raise MemoryError(f"need {needed} amplitude bytes for {keys}")
        slot = max(unique, key=lambda l: len(self.e[l]))
        n = len(self.e[slot])
        step = cap*n//needed
        if not step:
            raise MemoryError(f"cannot fit one {slot} slice of {keys}")
        for start in range(0, n, step):
            def subset(arrays):
                return {key: t[tuple(slice(start, start+step) if l == slot else slice(None)
                                      for l in key)] for key, t in arrays.items()}
            sub = copy(self)
            sub.b, sub.gap, sub.f = map(subset, (self.b, self.gap, self.f))
            yield sub

    def doubles(self, key):
        left, right = key[:2], key[2:]
        b, d = self.b[left], self.b[right]
        q = b.shape[2]
        v = self.mm(b.reshape(-1, q), d.reshape(-1, q).T).reshape(b.shape[:2]+d.shape[:2])
        if self.fuse and self.xp is not np:
            from .external import damp
            return damp(self.xp, v, self.gap[left], self.gap[right], self.s)
        r, z = _flow(self.xp, self.gap[left][:, :, None, None]+self.gap[right], self.s)
        return v*(1.+z), v*r

    def amplitudes(self, keys):
        """Park (15)-(19),(22). Return bare M=H1+R1 and T coefficients."""
        xp, gamma = self.xp, self.gamma
        M, T = {}, {}
        for key in keys:
            if len(key) == 4:
                M[key], T[key] = self.doubles(key)

        def block(t, k):
            return t[k] if k in t else t[k[2:]+k[:2]].transpose(2, 3, 0, 1)

        def screen(t, ia):
            i, a = ia
            return (2*block(t, ia+"uu")-block(t, i+"uu"+a).swapaxes(1, 3))*0.5

        for key in keys:
            if len(key) != 2:
                continue
            f, delta = self.f[key], self.gap[key]
            u = screen(T, key)
            # [F0,T2] projected on a single excitation in the SA vacuum.
            fe = f - xp.einsum("iauv,uv->ia", u, gamma*self.gap["uu"])
            r, z = _flow(xp, delta, self.s)
            # Undo generalized normal ordering on the active spectator.
            T[key] = fe*r - xp.einsum("iauv,uv->ia", u, gamma)
            M[key] = f+fe*z - xp.einsum("iauv,uv->ia", screen(M, key), gamma)
        return M, T


def _contract(xp, left, right, terms, optimize):
    coefficients = {}
    for l, r, eq, factor in terms:
        rank = len(eq.split(">")[1])//2
        if optimize:
            axes, perm = gemm_plan(eq)
            x = xp.tensordot(left[l], right[r], axes=axes).transpose(perm)
        else:
            x = xp.einsum(eq, left[l], right[r], optimize=True)
        if rank not in coefficients:
            coefficients[rank] = factor*x
        else:
            coefficients[rank] += factor*x
    return coefficients


def _semicanonical(xp, f, p, o):
    """Block diagonalization shared by energy and both response directions."""
    if not bool(xp.isfinite(f).all()) or float(xp.max(xp.abs(f-f.T))) > 1.e-9:
        raise ValueError("invalid state-averaged Fock matrix")
    n = len(f)
    u, eps = xp.eye(n), xp.empty(n)
    for left, right in ((0, p), (p, o), (o, n)):
        if left != right:
            sl = slice(left, right)
            eps[sl], u[sl, sl] = xp.linalg.eigh(f[sl, sl])
    return u, eps


def _compute(data, xp, s, three_body, max_mib, optimize, mm=matmul, *, response=None):
    start = perf_counter()
    cap = df.workspace_bytes(xp, max_mib)
    c, a, ne, k, h, b, ci = _validate(data, xp)
    p, o, n = c-k, c-k+a, len(h)-k
    nuc = float(data["enuc"])
    if response is not None:
        h, b, ci = (response.data[key] for key in ("h1", "df", "ci"))
    x = xp.asarray(ci, dtype=xp.float64)
    m = x.shape[1]
    one, two, three, op, width = densities(xp, a, ne, x, cap, three_body == "full", optimize=optimize)
    dm = average(xp, one)
    if abs(float(xp.trace(dm))-ne) > 1.e-9:
        raise ArithmeticError("invalid active particle count")
    _sync(xp)
    times = {"GUGA_RDM": perf_counter()-start}
    tick = perf_counter()
    # Reuse closed-shell folding, including frozen contributions, before
    # diagonalizing all three blocks of the common Fock (also active).
    if isinstance(b, AOFactors):
        fc, f, leg = b.fold(h, c, a, k, _host(xp, dm), xp, cap, mm)
    else:
        # When memory allows, transfer the complete DF input just once. Test the
        # real pair symmetry used by the contraction generator before folding.
        if xp is not np and b.size*8 < cap//5:
            b = xp.asarray(b, dtype=xp.float64)
        array = np if isinstance(b, np.ndarray) else xp
        slab = max(1, cap//(64*len(h)**2))
        for first in range(0, len(b), slab):
            part = b[first:first+slab]
            if not float(array.max(array.abs(part-part.swapaxes(1, 2)))) <= 1.e-10:
                raise ValueError("non-symmetric or non-finite DF factors")
        del part
        density = _host(xp, dm) if array is np and b.flags.f_contiguous else dm
        fc, f, leg = df.fold_fock(h, b, c, a, k, density, xp, cap)
    del b
    core = nuc+xp.trace(xp.asarray(h[:c, :c])+fc[:c, :c])
    la = leg[p:o, p:o].reshape(a*a, -1)
    hc = op.bind(fc[c:c+a, c:c+a], (la @ la.T).reshape((a,)*4))(x)
    h0 = x.T @ hc
    residual = float(xp.linalg.norm(hc - x @ h0))
    if not residual < 1.e-7:
        raise ValueError(f"reference is not a CAS spectral subspace ({residual:.3g} Eh)")
    h0 = h0+core*xp.eye(m)
    if not float(xp.max(xp.abs(h0-h0.T))) <= 1.e-9:
        raise ValueError("invalid projected CAS Hamiltonian")
    h0 = (h0+h0.T)*0.5
    if "e_cas" in data:
        ref = xp.asarray(data["e_cas"])
        if ref.shape != (m,) or not bool(xp.allclose(xp.sort(ref), xp.linalg.eigvalsh(h0),
                                                     atol=1.e-8, rtol=0.)):
            raise ValueError("reconstructed CAS energies disagree with input")
    u, eps = _semicanonical(xp, f, p, o)
    if response is not None:
        response.reference(op, one, two, fc, u)
    f = u.T @ f @ u
    leg = mm(u.T, leg.reshape(n, -1)).reshape(leg.shape)
    leg = xp.ascontiguousarray(u[:o, :o].T @ leg)
    one, two, three = (rotate(xp, value, u[p:o, p:o], r, optimize=optimize)
                       for r, value in enumerate((one, two, three), 1))
    project = Project(xp, one, two, three, optimize)
    blocks = Blocks(xp, leg, f, xp.asarray(eps), p, a, project.g, s, mm, optimize)
    if response is not None:
        response.frame(leg, eps, f, project, blocks)
    _sync(xp)
    times["semicanonical"] = perf_counter()-tick
    corrections, profile, tiles = {}, {}, {}
    # Keep each sector on the same stream. Time GPU phases with events
    # and return one small packet after diagonalizing H_eff.
    events = {}
    def mark(label):
        if xp is np:
            times[label] = perf_counter()-tick
        else:
            end = xp.cuda.Event()
            end.record()
            events[label] = (begin, end)

    for label, terms in program().items():
        tick = perf_counter()
        if not s:
            corrections[label] = xp.zeros((m, m))
            continue
        if xp is not np:
            begin = xp.cuda.Event()
            begin.record()
        room = cap if response is None else cap-response.cached_bytes
        if optimize and label == "2h2p":
            # (1+exp)(1-exp) = 1-exp(-2s Delta^2). Reuse the tiled,
            # fused closed-pair kernel. No active Gram is needed here.
            factors = df.DFFactors(leg, p, xp, 0)
            # Limit redundant diagonal-tile products. When an adapter keeps
            # a verified snapshot, leave room for a full stationary factor.
            rows = 4096
            if mm is not matmul:
                rows = min(rows, max(1024, (getattr(mm, "cache_bytes", 128 << 20)-8)
                                      // (8*leg.shape[2])))
            pair_mib = max_mib if response is None else room/2**20
            corrections[label], _ = df.closed_pair(
                factors, eps, p, a, m, 2*s, xp, pair_mib, profile=profile, mm=mm,
                panel_rows=rows if xp is not np else None, on_device=True)
            mark(label)
            continue
        keys = sorted({t.left for t in terms} | {t.right for t in terms})
        tiles[label] = 0
        coeff = {}
        for tile in blocks.tiles(keys, room):
            left, right = tile.amplitudes(keys)
            if response is not None and tile is blocks:
                response.retain(label, left, right)
            add = None
            if optimize:
                from .external import compress
                add = compress(xp, label, left, right)
            if add is None:
                add = _contract(xp, left, right, terms, optimize)
            for r in add:
                if r in coeff:
                    coeff[r] += add[r]
                else:
                    coeff[r] = add[r]
            tiles[label] += 1
            del left, right, add
        corrections[label] = project(coeff) if coeff else xp.zeros((m, m))
        if response is not None:
            response.accumulate(coeff)
        del coeff
        mark(label)
    heff = h0 + sum(corrections.values())
    if not bool(xp.isfinite(heff).all()):
        raise ArithmeticError("nonfinite SA-DSRG effective Hamiltonian")
    e, v = xp.linalg.eigh(heff)
    # A reproducible sign convention for local Cartesian derivatives.
    v *= xp.sign(v[xp.argmax(xp.abs(v), axis=0), xp.arange(m)])
    if response is not None:
        response.vectors = v
    if xp is not np:
        packet = _host(xp, xp.vstack([e[None, :], v, h0, heff, *corrections.values()]))
        e, v = packet[0], packet[1:1+m]
        h0, heff, *sectors = packet[1+m:].reshape(-1, m, m)
        corrections = dict(zip(corrections, sectors))
        times.update({key: xp.cuda.get_elapsed_time(*span)*.001 for key, span in events.items()})
    if not np.isfinite(e).all() or not np.isfinite(v).all():
        raise ArithmeticError("invalid SA-DSRG eigensystem")
    return dict(method="SA-DSRG-MRPT2c" if three_body == "no2b" else "full-BCH2 diagnostic",
                three_body=three_body, s=s, backend="cpu" if xp is np else "cuda",
                residual=residual, h0=h0, heff=heff, sectors=corrections, energies=e,
                gap_eV=(e-e[0])*27.211386245988, vectors=v, rdm_panel=width,
                optimized=optimize, pair=profile, amplitude_tiles=tiles, times=times,
                total_seconds=perf_counter()-start)


def solve(data, *, s=0.5, backend="cpu", max_mib=2048, three_body="no2b", optimize=True, gemm=None):
    """Real, equal-weight, orthonormal singlet CSF columns in MR-CISD NPZ order."""
    if not 0. <= s < np.inf or three_body not in ("no2b", "full"):
        raise ValueError("expected finite nonnegative s and no2b or full")
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("unknown backend")
    reason = None
    if backend != "cpu":
        try:
            import cupy as cp
            if not cp.cuda.runtime.getDeviceCount():
                raise RuntimeError("no CUDA device")
        except (ImportError, RuntimeError, OSError) as err:
            if backend == "cuda":
                raise
            reason = str(err)
        else:
            try:
                mm = matmul if gemm is None else gemm
                return dict(_compute(data, cp, s, three_body, max_mib, optimize, mm), fallback=None)
            except (MemoryError, cp.cuda.memory.OutOfMemoryError) as err:
                if backend == "cuda":
                    raise
                reason = str(err)
            cp.get_default_memory_pool().free_all_blocks()
    return dict(_compute(data, np, s, three_body, max_mib, optimize), fallback=reason)
