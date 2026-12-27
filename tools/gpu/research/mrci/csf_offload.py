# SPDX-License-Identifier: GPL-3.0-or-later
"""Host-resident singlet CSF Davidson with a single-vector device action.

The Hamiltonian returns total energies. Its diagonal and hpp use the same
energy origin, with hpp the complete CAS block in the input CSF order.
Only the vector interface to H and a possible device diagonal are counted
as transfers. The operator's internal workspace and traffic are separate.
"""
from operator import index
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .csf_solve import available, decomposition, reference


def _tiles(n, width):
    for start in range(0, n, width):
        yield slice(start, min(start+width, n))


def _plan(n, nr, requested, free, chunk, device_diag, staging, cpu, source_policy,
          reduced=False, history="fp64"):
    """Reserve tiled scratch and allow a fresh source evaluation after restart."""
    if history not in ("fp64", "hv32"):
        raise ValueError("Expected fp64 or hv32 for history")
    split = history == "hv32"
    row = 8*n
    tile = min(n, max(1, chunk//(8*max(8, 2*nr))))
    extra = int(cpu)+int(device_diag)+(nr if n < 2*nr else 0)+(2 if n == nr else 0)
    reserve = row*extra + 8*tile*(6*nr+2) + (2*min(chunk, row) if staging else 0)
    if not staging and (reduced or split):
        reserve += min(chunk, row//2 if reduced else row)  # pageable conversion tile
    limit = int(0.9*free)
    minimum = min(n, 2*nr)
    # One contiguous allocation can be reinterpreted as paired FP64 panels
    # on a physical fallback, without allocating another history.
    fixed = nr*row//2 if split else 0
    per_column = 3*row//2 if split else 2*row
    cap = min(requested, n, (limit-reserve-fixed)//per_column)
    budget = max(fixed+cap*per_column, 2*minimum*row)
    save = source_policy == "keep" or (
        source_policy == "auto" and reserve+budget+nr*row <= limit)
    if save:
        reserve += nr*row
        cap = min(cap, (limit-reserve-fixed)//per_column)
    if reserve+2*minimum*row > limit:
        cap = min(cap, (limit-reserve)//(2*row))
    if cap < minimum:
        raise MemoryError(f"Host history for {n} CSFs needs {minimum} columns or more, "
                          f"requested {requested}, {max(0, cap)} fit in {free} free bytes")
    return int(cap), tile, int(reserve+max(fixed+cap*per_column, 2*minimum*row)), save


def _shift_pack(image, x, out, shift, constant=0.):
    """Store only a shifted correction image, with FP64 intermediate arithmetic."""
    for sl in _tiles(len(x), 65536):
        h = constant*x[sl]+image[sl] if image.dtype == np.float32 else image[sl]
        out[sl] = h-shift*x[sl]


class _Action:
    """Two pinned host tiles pipeline the CPU copy and each direction of DMA."""

    def __init__(self, op, chunk, pinned, compact=False, host=None):
        self.op, self.xp = op, op.xp
        self.host = host
        self.n, self.cas = index(op.dim), index(op.cas)
        self.compact = bool(compact and self.xp is not np)
        self.width = min(self.n, chunk//8)
        self.calls = self.h2d = self.d2h = self.diag_bytes = 0
        self.cas_calls = self.approx_calls = self.refresh_calls = self.check_calls = 0
        self.reduced_calls = self.short_sources = 0
        self.reduced_h2d = self.reduced_d2h = self.cas_h2d = 0
        self.seconds = self.up_time = self.down_time = 0.
        self.buffers = []
        self.pin_error = None
        self.inner = self.coarse_inner = None
        if self.xp is np:
            return
        cuda = self.xp.cuda
        self.stream = cuda.get_current_stream()
        self.input = self.xp.empty(self.n, dtype=np.float64)
        if pinned:
            try:
                self.buffers = [np.frombuffer(cuda.alloc_pinned_memory(8*self.width),
                                              dtype=np.float64, count=self.width)
                                for _ in range(2)]
                self.events = [cuda.Event(disable_timing=True) for _ in range(2)]
            except (MemoryError, RuntimeError) as exc:
                self.buffers = []
                self.pin_error = str(exc)

    def _copy(self, device, host, upload, original=None, shift=None):
        """Transfer a contiguous vector or CAS prefix, casting only in staging tiles."""
        reduced = device.dtype == np.float32
        raw = reduced and original is None and host.dtype == np.float32
        compress = not raw and not upload and host.dtype == np.float32
        if not self.buffers and not reduced and not compress:
            if upload:
                device.set(host, stream=self.stream)
            else:
                device.get(out=host, stream=self.stream)
            self.stream.synchronize()
            return
        width = 2*self.width if reduced else self.width

        def pack(sl, buf):
            if reduced and not raw and self.host is not None:
                self.host.stage(buf, host[sl])
            else:
                buf[:] = host[sl]

        def unpack(sl, buf):
            if raw:
                host[sl] = buf
            elif compress:
                store = _shift_pack if self.host is None else self.host.shift_pack
                store(buf, original[sl], host[sl], shift, self.op.constant if reduced else 0.)
            elif reduced and self.host is not None:
                self.host.stage(buf, original[sl], host[sl], self.op.constant)
            elif reduced:
                # Use the *original* FP64 vector for the closed-shell shift.
                np.multiply(self.op.constant, original[sl], out=host[sl])
                np.add(host[sl], buf, out=host[sl])
            else:
                host[sl] = buf

        if not self.buffers:
            scratch = np.empty(min(width, len(host)), dtype=device.dtype)
            for sl in _tiles(len(host), width):
                buf = scratch[:sl.stop-sl.start]
                if upload:
                    pack(sl, buf)
                    device[sl].set(buf, stream=self.stream)
                else:
                    device[sl].get(out=buf, stream=self.stream)
                self.stream.synchronize()
                if not upload:
                    unpack(sl, buf)
            return
        runtime = self.xp.cuda.runtime
        direction = runtime.memcpyHostToDevice if upload else runtime.memcpyDeviceToHost
        buffers = [b.view(device.dtype) for b in self.buffers]
        pending = [None, None]

        def finish(k):
            sl = pending[k]
            if sl is not None:
                self.events[k].synchronize()
                if not upload:
                    unpack(sl, buffers[k][:sl.stop-sl.start])

        for j, sl in enumerate(_tiles(len(host), width)):
            k = j % 2
            finish(k)
            buf = buffers[k][:sl.stop-sl.start]
            cpu, gpu = buf.ctypes.data, device.data.ptr+buf.itemsize*sl.start
            if upload:
                pack(sl, buf)
            dst, src = (gpu, cpu) if upload else (cpu, gpu)
            runtime.memcpyAsync(dst, src, buf.nbytes, direction, self.stream.ptr)
            self.events[k].record(self.stream)
            pending[k] = sl
        finish(0)
        finish(1)

    def diagonal(self):
        d = self.op.diag
        if d.shape != (self.n,) or d.dtype != np.float64:
            raise ValueError("Expected an FP64 diagonal over the entire CSF space")
        if not isinstance(d, np.ndarray):
            if self.xp is np or not d.flags.c_contiguous:
                raise ValueError("Expected a contiguous device diagonal")
            t = perf_counter()
            out = np.empty(self.n)
            self._copy(d, out, False)
            self.diag_bytes = out.nbytes
            self.d2h += out.nbytes
            self.down_time += perf_counter()-t
            d = out
        if not all(np.isfinite(d[sl]).all() for sl in _tiles(self.n, self.width)):
            raise ValueError("Nonfinite CSF diagonal")
        return d

    def apply(self, x, out, phase, approximate=False, shift=None, allow_refresh=False):
        device = self.xp is not np
        if out.dtype == np.float32 and (not approximate or shift is None):
            raise ValueError("Only shifted correction images may use compressed storage")
        source = phase in ("source", "recompute_source")
        reduced = self.compact and approximate
        function = self.op.apply
        if source and callable(getattr(self.op, "apply_cas", None)):
            function = self.op.apply_cas
            self.cas_calls += 1
        elif allow_refresh and phase == "refresh" and callable(getattr(self.op, "apply_refresh", None)):
            function = self.op.apply_refresh
            self.refresh_calls += 1
        elif allow_refresh and phase == "validation" and getattr(self.op, "check_gemm", None) is not None:
            function = self.op.apply_check
            self.check_calls += 1
        elif approximate:
            function = self.op.apply_reduced if reduced else self.op.apply_approx
            self.approx_calls += 1
        arg = x
        if device:
            t = perf_counter()
            arg = self.input
            sent = x.nbytes
            if reduced:
                # Reuse half the FP64 input allocation for a packed FP32 vector.
                arg = self.input.view(np.float32)[:self.n]
                self._copy(arg, x, True)
                sent //= 2
                self.reduced_calls += 1
                self.reduced_h2d += sent
            elif source and self.compact:
                k = self.cas
                arg[k:].fill(0.)
                self._copy(arg[:k], x[:k], True)
                sent = x[:k].nbytes
                self.short_sources += 1
            else:
                self._copy(arg, x, True)
            if source:
                self.cas_h2d += sent
            self.h2d += sent
            self.up_time += perf_counter()-t
        t = perf_counter()
        y = function(arg)
        if device:
            self.stream.synchronize()
        self.seconds += perf_counter()-t
        self.calls += 1
        if y.shape != x.shape or y.dtype != arg.dtype:
            raise ValueError("H must return one CSF vector with the input dtype")
        if device:
            if isinstance(y, np.ndarray) or not y.flags.c_contiguous:
                raise ValueError("H must return a contiguous device vector")
            t = perf_counter()
            self._copy(y, out, False, original=x, shift=shift)
            received = self.n*np.dtype(y.dtype).itemsize
            if reduced:
                self.reduced_d2h += received
            self.d2h += received
            self.down_time += perf_counter()-t
        elif out.dtype == np.float32:
            store = self.host.shift_pack if self.host is not None and y.flags.c_contiguous else _shift_pack
            for sl in _tiles(len(x), self.width):
                store(y[sl], x[sl], out[sl], shift)
        else:
            out[:] = y

    def report(self):
        saved = 8*self.n*self.reduced_calls + 8*(self.n-self.cas)*self.short_sources
        up, down = self.h2d, self.d2h
        up_time, down_time = self.up_time, self.down_time
        for part in (self.coarse_inner, self.inner):
            if part is not None and self.xp is not np:
                up += part["h2d_bytes"]
                down += part["d2h_bytes"]
                saved = 16*self.n*self.calls-(up+down-self.diag_bytes)
                up_time += part["h2d_seconds"]
                down_time += part["d2h_seconds"]
        return dict(h2d_bytes=up, d2h_bytes=down,
                    transfer_bytes=up+down, diagonal_d2h_bytes=self.diag_bytes,
                    compact=self.compact, transfer_saved_bytes=saved, cas_h2d_bytes=self.cas_h2d,
                    compact_sources=self.short_sources, reduced_vectors=self.reduced_calls,
                    reduced_h2d_bytes=self.reduced_h2d, reduced_d2h_bytes=self.reduced_d2h,
                    h2d_seconds=up_time, d2h_seconds=down_time,
                    transfer_seconds=up_time+down_time,
                    pinned_bytes=sum(b.nbytes for b in self.buffers),
                    pin_fallback=self.pin_error, sigma_vectors=self.calls,
                    cas_vectors=self.cas_calls, approximate_vectors=self.approx_calls,
                    refresh_vectors=self.refresh_calls, checked_gemm_vectors=self.check_calls)


def _residual(v, hv, rot, w, shift, diag, trial, restart, tile, *, tail=None):
    """Build preconditioned corrections and both history overlaps in one tiled pass.

    On restart, replace the first rows in place as soon as their tile has
    been consumed. No full-sized Ritz or residual panel is kept.
    """
    nr = len(w)
    width = len(rot) if restart else len(v)
    b = np.zeros((nr, width))
    c = np.zeros_like(b)
    norm = np.zeros(nr)
    if tail is not None:
        extra = np.zeros((len(rot)-nr, width))
        # Leave space for the unpacked image panel in the tiled scratch.
        tile = max(1, tile*nr//(len(v)+2*len(rot)))
    for sl in _tiles(len(diag), tile):
        a, h = v[:, sl], hv[:, sl]
        if tail is not None:
            h = np.concatenate((h, tail[:, sl]))
        x, y = rot@a, rot@h
        if restart:
            a[:width], hv[:nr, sl] = x, y[:nr]
            if width > nr:
                tail[:width-nr, sl] = y[nr:]
                y[nr:] = tail[:width-nr, sl]
                extra += y[nr:]@x.T
            a, h = x, y
            x, y = x[:nr], y[:nr]
        z = trial[:, sl]
        np.multiply(w[:, None], x, out=z)
        np.subtract(y, z, out=z)
        norm += np.einsum("ij,ij->i", z, z)
        den = (w+shift)[:, None]-diag[sl]
        np.minimum(den, -0.07, out=den)
        z /= den
        b += z@a.T
        c += z@h.T
    result = np.sqrt(norm), b, c
    return (*result, extra) if tail is not None else result


def _guard_expansion(v, proj, cross, gram, r, tile):
    """Repair finite-precision loss of orthogonality for ill-conditioned blocks.

    The eigenvalue rank cutoff is applied before this check. For a short
    residual direction, forming its norm from the unscaled Gram matrix can
    amplify roundoff. Check the actual normalized rows before accepting them.
    Apply the very same change of basis to <new|H old>.
    """
    eye = np.eye(len(r))
    if np.max(abs(r@gram@r.T-eye)) < 5.e-13 and np.linalg.norm(r)**2*np.max(abs(gram)) < 2.e4:
        return cross
    rows = len(proj)
    old, z = v[:rows], v[rows:rows+len(r)]
    coupling = z@old.T
    metric = z@z.T-coupling@coupling.T
    if max(np.max(abs(coupling)), np.max(abs(metric-eye))) < 5.e-13:
        return cross
    left = np.linalg.solve(np.linalg.cholesky((metric+metric.T)*0.5), eye)
    for sl in _tiles(v.shape[1], tile):
        z[:, sl] = left@(z[:, sl]-coupling@old[:, sl])
    return left@(cross-coupling@proj)


def _expand(v, trial, b, c, proj, active, tile):
    """Orthogonalize on the host and return the new rows against old images.

    For Z' = R (Z - B V), Z' (HV)^T = R (C - B P), where C = Z (HV)^T
    and P = V (HV)^T. This avoids scanning all old images a second time.
    """
    rows = len(proj)
    old = v[:rows]
    for i, j in enumerate(active):
        if i != j:
            trial[i] = trial[j]
    z = trial[:len(active)]
    b, c = b[active], c[active]
    b2 = np.zeros_like(b)
    gram = np.zeros((len(z), len(z)))
    for sl in _tiles(v.shape[1], tile):
        t, a = z[:, sl], old[:, sl]
        t -= b@a
        b2 += t@a.T
        gram += t@t.T
    gram -= b2@b2.T
    lam, u = np.linalg.eigh((gram+gram.T)*0.5)
    keep = lam > max(1.e-30, lam[-1]*1.e-13)
    r = (u[:, keep]/np.sqrt(lam[keep])).T
    if not len(r) or rows+len(r) > len(v):
        raise ArithmeticError("Invalid rank of the CSF Davidson expansion")
    # Tiny overlaps after the first projection already satisfy machine
    # orthogonality. Otherwise reproject before normalizing the directions.
    again = np.max(abs(r@b2)) > 8.e-15
    for sl in _tiles(v.shape[1], tile):
        t = z[:, sl]
        if again:
            t -= b2@old[:, sl]
        v[rows:rows+len(r), sl] = r@t
    cross = r@(c-(b+b2 if again else b)@proj)
    return _guard_expansion(v, proj, cross, gram, r, tile)


def _correction(hpp, cas, energies):
    """BAGEL +Q convention generalized to the entire CAS projector."""
    weight = np.einsum("ij,ij->i", cas, cas)
    if not np.all((weight > 1.e-12) & (weight <= 1.+1.e-9)):
        raise ArithmeticError(f"Cannot assign +Q with CAS weights {weight}")
    ref = np.einsum("ij,ij->i", cas@hpp, cas)/weight
    delta = (energies-ref)*(1.-weight)/weight
    corrected = energies+delta
    return dict(cas_weight=weight.tolist(), cas_reference_Eh=ref.tolist(),
                plus_q_correction_Eh=delta.tolist(), plus_q_Eh=corrected.tolist(),
                plus_q_low_weight=(weight < 0.5).tolist(),
                plus_q_gap_eV=((corrected-corrected[0])*27.211386245988).tolist())


def _matches(e, overlap, ids):
    groups = [np.flatnonzero(abs(e-energy) <= 1.e-9) for energy in e]
    score = np.column_stack([np.sum(overlap[:, g]**2, axis=1) for g in groups])
    rows, cols = linear_sum_assignment(-score)
    return [dict(reference=[ids[j] for j in groups[col]], weight=float(score[i, col]))
            for i, col in zip(rows, cols)]


def _retain(v, rot, tile, host=None):
    """Replace the first rows with Ritz vectors, using tiled work only."""
    if host is not None:
        return host.rotate(v, rot, tile)
    for sl in _tiles(v.shape[1], tile):
        v[:len(rot), sl] = rot@v[:rot.shape[1], sl]


def _verify(x, out, apply, emit, tile):
    """Evaluate fresh FP64 total energies and full, unshifted L2 residuals."""
    direct, energy = np.empty(len(x)), np.empty(len(x))
    for i in range(len(x)):
        apply(x[i], out, "validation", i)
        energy[i] = (x[i]@out)/(x[i]@x[i])
        norm = 0.
        for sl in _tiles(x.shape[1], tile):
            out[sl] -= energy[i]*x[i, sl]
            norm += out[sl]@out[sl]
        direct[i] = np.sqrt(norm)
        emit("validation", root=i, energy_Eh=float(energy[i]), residual=float(direct[i]))
    ortho = float(np.max(abs(x@x.T-np.eye(len(x)))))
    if not (np.isfinite(direct).all() and ortho < 1.e-9):
        raise ArithmeticError(f"Final physical residuals {direct}, orthogonality {ortho}")
    return energy, direct, ortho


def _ritz(matrix, basis, references, e, follow):
    """Select requested roots by overlaps with entire degenerate CAS groups."""
    w, vectors = np.linalg.eigh(matrix)
    nr = len(e)
    pick = np.arange(nr)
    if follow and len(w) > nr:
        overlap = (vectors.T @ basis[:, :references.shape[1]]) @ references.T
        groups = [np.flatnonzero(abs(e-energy) <= 1.e-9) for energy in e]
        score = np.column_stack([np.sum(overlap[:, g]**2, axis=1) for g in groups])
        pick, _ = linear_sum_assignment(-score)
    # Keep the variational energy order, even across a change of root identity.
    return w[pick], vectors[:, pick].T, pick


def _restart_space(rot, previous, cap):
    """Keep the preceding Ritz directions orthogonal to the current ones.

    Only small projected coefficients are needed. Reorthogonalize after SVD
    to avoid promoting projection roundoff as two iterates approach each other.
    """
    nr, end = rot.shape
    count = min(nr, cap//2-nr)
    if previous is None or count <= 0 or previous.shape[1] >= end:
        return rot
    old = np.zeros_like(rot)
    old[:, :previous.shape[1]] = previous
    old -= (old@rot.T)@rot
    _, sig, vh = np.linalg.svd(old, full_matrices=False)
    q = vh[:min(count, np.count_nonzero(sig > 1.e-12))]
    if not len(q):
        return rot
    q -= (q@rot.T)@rot
    return np.concatenate([rot, np.linalg.qr(q.T, mode="reduced")[0].T])


def davidson(op, e, ci, max_space=32, tol=1.e-9, maxiter=100, verbose=True, *,
             host_bytes=None, chunk_bytes=16 << 20, pinned=True, reference_ids=None,
             source_policy="auto", progress=None, mixed=False, compact=False, host_kernels="auto",
             keep_previous=False, follow=False, history="fp64", coarse_lock=False,
             preconditioner="diagonal", resident_refine=False, resident_coarse=False):
    """Host CSF iteration, optionally with device-resident projected refinement.

    ci has shape (op.cas, roots). Energies and reference IDs are given in
    input-column order. CI energies are returned in variational energy order,
    with the same row order for +Q energies even if two states cross.
    progress(record) receives one JSON-compatible dictionary per event.
    source_policy="auto" retains the initial source on restart if it fits at
    the chosen width. Otherwise H C is recomputed in released history rows.
    mixed=True permits op.apply_approx on correction directions only.
    history="hv32" stores only the shifted non-anchor images in FP32 during
    mixed search. All V rows, target Ritz images, rotations, accumulations,
    refreshed images and physical validation stay in FP64. A fallback to
    physical actions reuses the same allocation at the largest fitting width.
    coarse_lock stops adding corrections for individual coarse roots below
    the refresh threshold. All roots re-enter refinement at the original tol.
    resident_coarse bounds the initial Davidson history to three root blocks
    when possible, then tries one GPU-resident correction before the refresh.
    On GPU compact=True uploads just the CAS prefix of source vectors. With
    mixed=True it also transfers corrections in FP32 via op.apply_reduced,
    which excludes op.constant times the identity. The host restores that
    term in FP64 before the image enters the Davidson history.
    """
    start = perf_counter()
    n, k = index(op.dim), index(op.cas)
    chunk = index(chunk_bytes)
    if not (1 <= k <= n and 0 < tol < 1 and chunk >= 8 and maxiter > 0 and max_space > 0):
        raise ValueError("Invalid CSF dimension, solver or transfer parameters")
    if source_policy not in ("auto", "keep", "recompute"):
        raise ValueError("Expected auto, keep or recompute for source_policy")
    if (history == "hv32" or coarse_lock) and not mixed:
        raise ValueError("Compressed correction history and coarse locking require mixed=True")
    if resident_coarse and not resident_refine:
        raise ValueError("Resident coarse search requires resident refinement")
    if resident_refine and not (mixed and compact and callable(getattr(op, "apply_reduced", None))
                                and hasattr(op, "constant")):
        raise ValueError("Resident refinement requires mixed, compact and a reduced action")
    reduced = mixed and compact and op.xp is not np
    if reduced:
        constant = np.asarray(getattr(op, "constant", None))
        if (not callable(getattr(op, "apply_reduced", None)) or constant.shape != () or
                constant.dtype != np.float64 or not np.isfinite(constant)):
            raise ValueError("Compact mixed GPU actions require op.apply_reduced and FP64 op.constant")
    elif mixed and not callable(getattr(op, "apply_approx", None)):
        raise ValueError("mixed=True requires op.apply_approx")
    e, ci = np.asarray(e), np.asarray(ci)
    if e.ndim != 1 or ci.shape != (k, len(e)):
        raise ValueError("Expected one energy per CAS reference column")
    order = np.argsort(e, kind="stable")
    e_sorted, c_sorted = reference(e[order], ci[:, order], k)
    inverse = np.argsort(order)
    e, c = e_sorted[inverse], c_sorted[inverse]
    nr = len(e)
    ids = list(range(nr)) if reference_ids is None else [
        value.item() if isinstance(value, np.generic) else value for value in reference_ids]
    if len(ids) != nr or len(set(ids)) != nr:
        raise ValueError("Expected one distinct ID per CAS reference column")
    hpp = np.asarray(op.hpp)
    if (hpp.shape != (k, k) or not np.isrealobj(hpp) or not np.isfinite(hpp).all() or
            np.max(abs(hpp-hpp.T)) > 1.e-9):
        raise ValueError("Expected the full real symmetric CAS Hamiltonian in op.hpp")
    if np.max(np.linalg.norm(c@hpp-e[:, None]*c, axis=1)) >= 1.e-8:
        raise ValueError("CAS reference columns disagree with op.hpp")
    if preconditioner not in ("diagonal", "cas", "schur", "host-schur", "feedback"):
        raise ValueError("Unknown CSF preconditioner")
    free = available(np)
    if host_bytes is not None:
        free = min(free, index(host_bytes))
    # Only feedback needs another full-size host image (two on CPU).
    feedback_bytes = (8 if op.xp is not np else 16)*n if preconditioner == "feedback" else 0
    cap, tile, estimate, save = _plan(n, nr, index(max_space), free-feedback_bytes, chunk,
                                      not isinstance(op.diag, np.ndarray), pinned and op.xp is not np,
                                      op.xp is np, source_policy, reduced, history)
    estimate += feedback_bytes
    policy = "keep" if save else "recompute"
    if verbose:
        print("host Davidson", n, "CSFs", nr, "roots", cap, "columns", estimate,
              "planned bytes", free, "available", "sources", policy, flush=True)
    if host_kernels not in ("auto", "numpy", "openmp"):
        raise ValueError("Choose auto, numpy or openmp for the host reductions")
    host = None
    if host_kernels == "openmp" or (host_kernels == "auto" and n >= 1 << 20 and cap <= 16384):
        from .csf_host import load
        host = load()
        if host is None and host_kernels == "openmp":
            raise RuntimeError("Could not load the OpenMP host kernels")
    residual = _residual if host is None else host.residual
    expand = _expand if host is None else host.expand
    reduction = "numpy" if host is None else "openmp"
    action = _Action(op, chunk, pinned, compact, host)
    precond = None
    if preconditioner != "diagonal":
        from .csf_implicit import Schur
        precond = Schur(op, action, feedback=preconditioner == "feedback",
                        hpp_only=preconditioner == "cas",
                        boundary_bytes=(min(256 << 20, max(0, int(0.9*free)-estimate))
                                        if preconditioner == "host-schur" else 0))
        if precond.boundary is not None:
            estimate += precond.boundary.bytes+precond.boundary.peak
    stage = "coarse" if mixed else "fp64"

    def emit(event, **fields):
        if progress is not None:
            progress(dict(event=event, stage=stage, elapsed_seconds=perf_counter()-start,
                          action_seconds=action.seconds, **action.report(), **fields))

    def apply(x, out, phase, i, approximate=False):
        emit("apply_begin", phase=phase, iteration=step, column=i, approximate=approximate)
        action.apply(x, out, phase, approximate, shift, allow_refresh=stage == "refine")
        emit("apply_done", phase=phase, iteration=step, column=i, approximate=approximate)

    initial_cap = cap
    split = history == "hv32"
    units = max(3*cap+nr, 4*min(n, 2*nr)) if split else 4*cap
    history_bytes = units*n*4
    saved_bytes = 16*cap*n-history_bytes
    emit("plan", csfs=n, roots=nr, host_kernels=reduction, space=cap, planned_host_bytes=estimate,
         free_bytes=free, source_policy=policy, history=history, history_bytes=history_bytes,
         history_saved_bytes=saved_bytes, fallback_space=units//4)
    diag = action.diagonal()
    shift = min(e)
    tail = None
    if split:
        storage = np.empty(units*n, dtype=np.float32)
        v = storage[:2*cap*n].view(np.float64).reshape(cap, n)
        hv = storage[2*cap*n:2*(cap+nr)*n].view(np.float64).reshape(nr, n)
        tail = storage[2*(cap+nr)*n:(3*cap+nr)*n].reshape(cap-nr, n)
    else:
        v = np.empty((cap, n))
        hv = np.empty_like(v)
    proj = np.zeros((cap, cap))
    # For inexact actions V (HV)^T differs from the symmetric Ritz matrix.
    # Keep the actual products for the next correction's cross terms.
    raw = np.zeros_like(proj)
    v[:nr] = 0.
    v[:nr, :k] = c
    source = hv[:nr]
    rows, end, restarts = 0, nr, 0
    max_asym = 0.
    anchor_rows, refreshes, validations = nr, 0, 0
    best, stalled = np.inf, 0
    previous = None
    projection_time = residual_time = orthogonal_time = 0.
    compressed_images = rebuilds = lowest = 0
    for step in range(1, maxiter+1):
        if tail is not None and stage == "fp64":
            # On fallback only the first nr V rows are live. Recompute all
            # their images before any new projected or residual calculation.
            cap = units//4
            v = v[:cap]
            hv = storage[2*cap*n:4*cap*n].view(np.float64).reshape(cap, n)
            tail = None
            emit("history_fallback", iteration=step, space=cap, history="fp64")
        phase = "source" if step == 1 else "refresh" if not rows else "correction"
        approximate = phase == "correction" and stage != "fp64"
        packed = tail is not None and approximate
        for i in range(rows, end):
            apply(v[i], tail[i-nr] if packed else hv[i], phase, i, approximate)
        tick = perf_counter()
        if step == 1:
            source[:, :k] -= shift*c
            err_cas = np.linalg.norm(source[:, :k]-(e-shift)[:, None]*c, axis=1)
            if not np.all(err_cas < 1.e-8):
                raise ValueError(f"CAS residuals disagree with the physical action: {err_cas}")
            gram = (source[:, k:]@source[:, k:].T if host is None else
                    host.sector_overlap(source, source, slice(k, None)))
            block = source[:, :k]@c.T
        elif packed:
            compressed_images += end-rows
            images = tail[rows-nr:end-nr]
            if host is not None:
                block = host.projection32(v[:end], images, tile)
            else:
                block = np.zeros((end-rows, end))
                for sl in _tiles(n, tile):
                    block += images[:, sl].astype(np.float64)@v[:end, sl].T
        elif host is not None:
            block = host.projection(v[:end], hv[:end], rows, end, shift, tile)
        else:
            block = np.zeros((end-rows, end))
            for sl in _tiles(n, tile):
                panel = hv[rows:end, sl]
                panel -= shift*v[rows:end, sl]
                block += panel@v[:end, sl].T
        raw[:end, rows:end] = block.T
        mirror = block[:, rows:].T
        asym = np.max(abs(block[:, rows:]-mirror))
        if rows:
            if stage == "fp64" and np.max(abs(block[:, :rows]-cross)) > 1.e-9:
                # Form <Z|HV> directly if the recurrence amplified roundoff
                # when a nearly dependent residual direction was normalized.
                # Still test both products at the original FP64 tolerance.
                cross = np.zeros_like(cross)
                for sl in _tiles(n, tile):
                    cross += v[rows:end, sl]@hv[:rows, sl].T
                emit("cross_recomputed", iteration=step)
            raw[rows:end, :rows] = cross
            asym = max(asym, np.max(abs(block[:, :rows]-cross)))
            block[:, :rows] = (block[:, :rows]+cross)*0.5
            if approximate and anchor_rows:
                # Trust <H Q | z> from the FP64 refresh (or retained Ritz
                # images in refinement) over the approximate <Q | H z>.
                block[:, :anchor_rows] = cross[:, :anchor_rows]
        if not asym <= (1.e-4 if approximate else 1.e-9):
            if phase == "refresh" and stage == "refine" and callable(getattr(op, "apply_refresh", None)):
                # The retained Ritz vectors are intact. Retry the whole
                # refresh with the independent physical action.
                stage = "fp64"
                refreshes += 1
                restarts += 1
                emit("refresh", iteration=step, reason="refresh_asymmetry", restarts=restarts)
                continue
            if approximate:
                # Discard the suspect expansion. Refresh the previous
                # trusted Ritz space and finish with the physical action.
                _, vec, _ = _ritz(proj[:rows, :rows], v[:rows], c, e, follow)
                _retain(v, vec, tile, host)
                if not restarts:
                    source = source.copy() if save else None
                rows, end, anchor_rows = 0, nr, nr
                stage = "fp64"
                previous = None
                refreshes += 1
                restarts += 1
                emit("refresh", iteration=step, reason="asymmetry", restarts=restarts)
                continue
            raise ArithmeticError(f"Non-Hermitian projected Hamiltonian, asymmetry {asym}")
        max_asym = max(max_asym, float(asym))
        block[:, rows:] = (block[:, rows:]+mirror)*0.5
        proj[rows:end, :end] = block
        proj[:end, rows:end] = block.T
        w, rot, indices = _ritz(proj[:end, :end], v[:end], c, e, follow)
        projection_time += perf_counter()-tick
        tick = perf_counter()
        short = resident_coarse and stage == "coarse" and action.coarse_inner is None
        cas_projection = rot@v[:end, :k] if (progress is not None or precond is not None or short) else None
        if short:
            lowest = lowest+1 if np.array_equal(indices, np.arange(nr)) else 0
        # Retain the current block and at most one preceding Ritz block.
        # Do not touch the remaining host history unless Davidson needs it.
        restart = end+nr > cap or (short and end > 2*nr)
        if restart and not restarts:
            source = source.copy() if save else None
        keep = _restart_space(rot, previous, cap) if restart and keep_previous else rot
        rows = len(keep) if restart else end
        # Reuse discarded rows to rotate both sets of vectors in a single
        # sweep. Only the requested Ritz roots generate new directions.
        if tail is not None:
            trial = v[rows:rows+nr] if rows+nr <= cap else np.empty((nr, n))
            err, b, c_hv, retained_images = residual(v[:end], hv, keep, w, shift, diag, trial,
                                                      restart, tile, tail=tail[:end-nr])
        else:
            weights = w if rows == nr or not restart else np.pad(w, (0, rows-nr))
            r = len(weights)
            trial = v[rows:rows+r] if rows+r <= cap else np.empty((r, n))
            err, b, c_hv = residual(v[:end], hv[:end], keep, weights, shift, diag, trial, restart, tile)
            if r != nr:
                err, b, c_hv, trial = err[:nr], b[:nr], c_hv[:nr], trial[:nr]
        residual_time += perf_counter()-tick
        if not np.isfinite(err).all():
            raise ArithmeticError("Nonfinite CSF residuals")
        if verbose:
            print("ITER", step, "width", end, "seconds", round(perf_counter()-start, 3),
                  "E", (w+shift).tolist(), "norm", err.tolist(), flush=True)
        emit("iteration", iteration=step, width=end, ritz_indices=indices.tolist(), energy_Eh=(w+shift).tolist(),
             residual=err.tolist(), restarts=restarts, projection_seconds=projection_time,
             overlap=None if cas_projection is None else (cas_projection@c.T).tolist(),
             residual_seconds=residual_time, orthogonal_seconds=orthogonal_time)
        locking = coarse_lock and stage == "coarse"
        active = np.flatnonzero(err > (max(tol, 1.e-5) if locking else tol))
        reason = None
        if stage != "fp64":
            if max(err) < 0.8*best:
                best, stalled = max(err), 0
            else:
                stalled += 1
            if (stage == "coarse" and (approximate or (locking and max(err) > tol))
                    and max(err) <= max(tol, 1.e-5)):
                reason = "coarse_threshold"
            elif stalled >= 5:
                reason = "stalled"
        elif len(active) and max(err) <= 10*tol and rebuilds < 2:
            # At the FP64 floor, repeated rotation of a nearly dependent
            # subspace can stall. Rebuild physical images from the retained
            # vectors instead of relaxing the acceptance threshold.
            if max(err) < 0.8*best:
                best, stalled = max(err), 0
            else:
                stalled += 1
            if stalled >= 6:
                reason = "fp64_rebuild"
                rebuilds += 1
        if (short and restart and approximate and not reason and lowest >= 2
                and max(tol, 1.e-5) < max(err) <= 0.02 and step+1 < maxiter
                and np.linalg.svd(cas_projection@c.T, compute_uv=False)[-1] >= 0.6):
            # Restart already rotated X and HX in full precision. The
            # previous block (if present) is not part of the projector.
            from .csf_refine import refine
            accepted = refine(action, v[:nr], trial, np.eye(nr), w, shift, diag, 1.e-5,
                              min(48, maxiter-step-1), tile, emit, int(0.9*free)-estimate,
                              host=host, coarse=True)
            tick = perf_counter()
            if accepted:
                # The refresh uses an ordinary Ritz problem, so whiten the
                # actual updated block in FP64 before making fresh images.
                x = v[:nr]
                metric = x@x.T if host is None else host.sector_overlap(x, x, slice(None))
                _retain(x, np.linalg.solve(np.linalg.cholesky(metric), np.eye(nr)), tile, host)
                reason = "coarse_correction"
                orthogonal_time += perf_counter()-tick
            else:
                # The trial rows may now contain partial displacements.
                # Rebuild the diagonal proposal against the retained space.
                args = {} if tail is None else {"tail": tail[:rows-nr]}
                _, b, c_hv, *_ = residual(v[:rows], hv[:rows], np.eye(nr, rows), w, shift,
                                          diag, trial, False, tile, **args)
                residual_time += perf_counter()-tick
        corrected = False
        # The coarse linear defect alone is not an eigenvector residual.
        # A large refreshed defect must pass through ordinary expansion.
        ready = True
        if (phase == "refresh" and stage == "refine" and action.coarse_inner is not None
                and action.coarse_inner["rejected"] is None):
            action.coarse_inner["refresh_residual"] = err.tolist()
            ready = max(err) <= max(tol, 1.e-5)
        if (resident_refine and ready and phase == "refresh" and stage == "refine" and not restart
                and len(active) and not reason and step < maxiter and action.inner is None):
            from .csf_refine import InvalidProjection, refine, verify_block
            corrected = refine(action, v[:nr], trial, rot, w, shift, diag, tol,
                               min(48, maxiter-step), tile, emit, int(0.9*free)-estimate, host=host)
            if not corrected:
                # On rejection only trial may have been overwritten. Reuse
                # the intact FP64 Ritz vectors and their refreshed images.
                tick = perf_counter()
                args = {} if tail is None else {"tail": tail[:0]}
                residual(v[:nr], hv[:nr], rot, w, shift, diag, trial, False, tile, **args)
                residual_time += perf_counter()-tick
        if corrected or (not len(active) and not reason):
            if not restart and not corrected:
                _retain(v, rot, tile, host)
            elapsed, solve_action = perf_counter()-start, action.seconds
            x = v[:nr]
            # The correction panels are dead. A compressed run has no
            # spare FP64 image, so borrow the first discarded V row.
            out = (v if tail is not None else hv)[nr] if nr < cap else np.empty(n)
            validations += 1
            if corrected:
                try:
                    old = (w, err, action.inner["displacement"], action.inner["linear_residual"])
                    physical, direct, ortho = verify_block(x, hv[:nr], apply, emit, tile, shift, old, host=host)
                except InvalidProjection:
                    if not action.check_calls:
                        raise
                    # X can still be unrotated. Restore its metric before the
                    # original FP64 solver rebuilds the physical images.
                    gram_x = x@x.T
                    _retain(x, np.linalg.solve(np.linalg.cholesky(gram_x), np.eye(nr)), tile, host)
                    direct = np.full(nr, np.inf)
                    emit("invalid_block_check", iteration=step)
                action.inner["physical_accepted"] = bool(np.all(direct <= tol))
            else:
                physical, direct, ortho = _verify(x, out, apply, emit, tile)
            if np.all(direct <= tol):
                break
            if stage == "fp64":
                raise ArithmeticError(f"Final physical residuals {direct} exceed {tol}")
            reason = "true_residual"
        if step == maxiter:
            raise ArithmeticError(f"Unconverged after {step} iterations, last residuals {err}")
        if reason:
            if not restart and reason != "true_residual":
                _retain(v, rot, tile, host)
            if not restart and not restarts:
                source = source.copy() if save else None
            if reason == "fp64_rebuild":
                gram = v[:nr]@v[:nr].T
                if np.max(abs(gram-np.eye(nr))) >= 5.e-13:
                    _retain(v, np.linalg.solve(np.linalg.cholesky(gram), np.eye(nr)), tile, host)
            rows, end, anchor_rows = 0, nr, nr
            previous = None
            stage = "refine" if reason in ("coarse_threshold", "coarse_correction") else "fp64"
            best, stalled = np.inf, 0
            refreshes += 1
            restarts += 1
            emit("refresh", iteration=step, reason=reason, restarts=restarts)
            if verbose:
                print("FP64 Ritz refresh", reason, "next", stage, flush=True)
            continue
        previous = rot.copy() if keep_previous and not restart else None
        if restart:
            if short and keep_previous and action.coarse_inner is None:
                # The retained X is already the first nr rows. Track its
                # coordinates in the new basis even on consecutive restarts.
                previous = np.eye(nr, rows)
            proj[:rows, :rows] = keep@proj[:end, :end]@keep.T
            proj[:nr, :nr] = np.diag(w)
            raw[:rows, :rows] = keep@raw[:end, :end]@keep.T
            if tail is not None and rows > nr:
                # Auxiliary Ritz images were rounded after rotation. Use
                # their actual overlaps for Z (HV)^T - B [V (HV)^T].
                raw[:rows, nr:rows] = retained_images.T
            # Refinement rotates the refreshed images together with small
            # corrections. Keep their coupling convention across ordinary
            # restarts. Their accuracy is checked by fresh physical Hx.
            anchor_rows = nr if stage == "refine" else 0
            restarts += 1
            emit("restart", iteration=step, restarts=restarts, width=end, retained=rows)
        tick = perf_counter()
        if precond is not None and step > 1:
            precond.update(trial, b, c_hv, active, w+shift, cas_projection, diag, v[:rows], hv[:rows],
                           None if tail is None else tail[:rows-nr], tile)
        cross = expand(v, trial, b, c_hv, raw[:rows, :rows], active, tile)
        orthogonal_time += perf_counter()-tick
        end = rows+len(cross)
    else:
        raise ArithmeticError(f"Unconverged after {maxiter} iterations")
    cas = x[:, :k]
    overlap = cas@c.T
    recomputed = source is None
    if recomputed:
        source = hv[:nr]
        seed = v[nr] if nr < cap else np.empty(n)
        seed.fill(0.)
        for i in range(nr):
            seed[:k] = c[i]
            apply(seed, source[i], "recompute_source", i)
    parts = decomposition(op.sectors, source, x, overlap, e, physical, tol, host_kernels=host)
    correction = _correction(hpp, cas, physical)
    emit("done", energy_Eh=physical.tolist(), residual=direct.tolist(), restarts=restarts,
         plus_q_Eh=correction["plus_q_Eh"])
    return dict(csfs=n, spin_adapted=True, s2_norm=None, sector_pairs=len(op.sectors),
                host_history=True, follow=follow, host_kernels=reduction, keep_previous=keep_previous,
                space=initial_cap, final_space=cap, free_bytes=free, planned_host_bytes=estimate,
                history=history, history_bytes=history_bytes, history_saved_bytes=saved_bytes,
                compressed_images=compressed_images, final_history="fp64" if tail is None else history,
                solver_seconds=elapsed, action_seconds=solve_action,
                all_action_seconds=action.seconds, validation_seconds=perf_counter()-start-elapsed,
                iterations=step, restarts=restarts, max_asym=max_asym, orthogonality=ortho,
                mixed=bool(mixed), coarse_lock=bool(coarse_lock), final_stage=stage, refreshes=refreshes,
                source_policy=policy, source_recomputed=recomputed,
                projection_seconds=projection_time, residual_seconds=residual_time,
                orthogonal_seconds=orthogonal_time, validation_batches=validations, fp64_rebuilds=rebuilds,
                sigma_batches=step+validations+int(recomputed)+sum(
                    part["vectors"] for part in (action.coarse_inner, action.inner) if part is not None),
                cas_residual=err_cas.tolist(), source_gram=gram.tolist(),
                energy_Eh=physical.tolist(), gap_eV=((physical-physical[0])*27.211386245988).tolist(),
                residual=direct.tolist(), overlap=overlap.tolist(), cas_coefficients=cas.tolist(),
                reference_ids=ids, root_matches=_matches(e, overlap, ids), correlation=parts,
                preconditioner=preconditioner, preconditioner_stats=None if precond is None else precond.report(),
                resident_refine=bool(resident_refine), inner=action.inner,
                resident_coarse=bool(resident_coarse), coarse_inner=action.coarse_inner,
                **action.report(), **correction)
