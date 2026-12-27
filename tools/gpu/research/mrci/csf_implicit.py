# SPDX-License-Identifier: GPL-3.0-or-later
"""An implicit CAS Schur preconditioner for the host CSF Davidson search.

For a Ritz vector with CAS part c, use its CAS Rayleigh quotient as an
estimate of the external correlation shift in the small Schur complement.
This changes only the proposed correction, never the projected Hamiltonian,
physical residual, or reference energies.
"""
from time import perf_counter

import numpy as np

from .csf_offload import _tiles


class _Boundary:
    """Keep small PHQ factor tables by the trials, never copy the Q history.

    Only identity-layout, single-spectator-panel contractions are eligible.
    Bound all copies and the largest intermediate before the first transfer.
    Use the native operator if the complete boundary cannot use this layout.
    """

    def __init__(self, op, budget):
        self.k = int(op.cas)
        self.items = []
        self.bytes = self.peak = 0
        plan = []
        for b in getattr(op, "to_cas", ()):
            if not (b.src.direct and b.dst.direct and b.src.count == b.dst.count == 1 and
                    b.dst.spin == self.k and b.dst.width == 1 and b.src.ch.selection.start >= self.k):
                return
            for kind, g, s in b.factors:
                if kind not in ("orbital", "dense", "space", "spin"):
                    return
                g, s = g[np.float64], None if s is None else s[np.float64]
                if g.dtype != np.float64 or (s is not None and s.dtype != np.float64):
                    return
                self.bytes += g.nbytes + (s.nbytes if s is not None else 0)
                self.peak = max(self.peak, 8*(b.scratch()+2*self.k))
                if self.bytes + self.peak > budget:
                    return
                plan.append((b.src, kind, g, s))
        for src, kind, g, s in plan:
            self.items.append((src, kind, g.get(), None if s is None else s.get()))

    def apply(self, trial):
        from .csf_stream import _action
        out = np.zeros(self.k)
        for src, kind, g, s in self.items:
            a = src.ch.view(trial).reshape(1, src.width, src.spin)
            out += _action(a, g, s, kind, self.k, np.matmul).reshape(-1)
        return out


class Schur:
    """Correct the ordinary diagonal Davidson trial and its history overlaps.

    P denotes the complete CAS, Q its orthogonal complement, B = H_QP and
    D = (E - diag(H_QQ))^(-1). Starting from the original trial t = D r_Q,

        mu  = c^T H_PP c / (c^T c)
        z_P = (mu - H_PP)^(-1) (r_P + B^T t)
        z_Q = t + D B z_P                (optional feedback)

    Inverse denominators retain the Davidson upper bound of -0.07 Eh.
    hpp_only=True tests the unshifted CAS block alone, without any
    projection or transfer. Only feedback needs an additional host vector.
    """

    def __init__(self, op, action, feedback=False, *, hpp_only=False, boundary_bytes=0):
        self.op, self.action = op, action
        self.n, self.k = int(op.dim), int(op.cas)
        self.device = op.xp is not np
        self.feedback, self.coupling = bool(feedback), not hpp_only
        if self.coupling and not callable(getattr(op, "project_cas", None)):
            raise ValueError("CAS Schur correction requires op.project_cas")
        if feedback and (hpp_only or not callable(getattr(op, "apply_cas", None))):
            raise ValueError("External feedback requires CAS projection and op.apply_cas")
        h = np.asarray(op.hpp)
        if (h.shape != (self.k, self.k) or not np.isrealobj(h) or
                not np.isfinite(h).all() or np.max(abs(h-h.T)) > 1.e-9):
            raise ValueError("Expected the full real symmetric CAS Hamiltonian")
        self.hpp = np.asarray(h, dtype=np.float64)
        self.values, self.basis = np.linalg.eigh(self.hpp)
        self.scratch = None
        self.phq = self.qhp = self.updates = self.fallbacks = 0
        self.h2d = self.d2h = 0
        self.seconds = self.compute = self.transfer = self.overlap = 0.
        self.boundary = None
        if boundary_bytes and self.device and self.coupling:
            t = perf_counter()
            try:
                cache = _Boundary(op, boundary_bytes)
                if cache.items:
                    self.boundary = cache
                    self.d2h += cache.bytes
            except MemoryError:
                pass  # Optional cache only. Use the normal PHQ action.
            self.transfer += perf_counter()-t
            self.seconds += self.transfer

    def _move(self, device, host, upload):
        # Borrow the existing staging tiles and stream. Keep all traffic
        # separate from the physical Hx counters in _Action.
        tic = perf_counter()
        self.action._copy(device, host, upload)
        self.transfer += perf_counter()-tic
        if upload:
            self.h2d += host.nbytes
        else:
            self.d2h += host.nbytes

    def _apply(self, function, x, size):
        tic = perf_counter()
        y = function(x)
        if self.device:
            self.action.stream.synchronize()
        self.compute += perf_counter()-tic
        if (y.shape != (size,) or y.dtype != np.float64 or
                (self.device and (isinstance(y, np.ndarray) or not y.flags.c_contiguous))):
            raise ValueError("Expected a contiguous FP64 result of the requested dimension")
        return y

    def _project(self, trial):
        """Apply the cached boundary or use the existing full-width device input."""
        if self.boundary is not None:
            t = perf_counter()
            out = self.boundary.apply(trial)
            self.phq += 1
            self.compute += perf_counter()-t
            return out
        saved = trial[:self.k].copy()
        try:
            trial[:self.k] = 0.
            arg = trial
            if self.device:
                arg = self.action.input
                self._move(arg, trial, True)
            projected = self._apply(self.op.project_cas, arg, self.k)
            self.phq += 1
            if not self.device:
                return projected.copy()
            out = np.empty(self.k)
            self._move(projected, out, False)
            return out
        finally:
            trial[:self.k] = saved

    def _external(self, z):
        """One exact Q H P z. Never upload a full vector of CAS padding."""
        if self.device:
            if self.scratch is None:
                self.scratch = np.empty(self.n)
            arg = self.action.input
            arg[self.k:].fill(0.)
            self._move(arg[:self.k], z, True)
        else:
            arg = np.zeros(self.n)
            arg[:self.k] = z
        y = self._apply(self.op.apply_cas, arg, self.n)
        self.qhp += 1
        if self.device:
            self._move(y, self.scratch, False)
            y = self.scratch
        return y

    def _proposal(self, row, energy, c, diag):
        weight = c@c
        if not np.isfinite(weight) or weight <= np.sqrt(np.finfo(float).eps):
            return None
        mu = (c@self.hpp@c)/weight if self.coupling else energy
        den = np.minimum(mu-self.values, -0.07)
        if (not np.isfinite(den).all() or
                np.min(abs(den)) <= np.sqrt(np.finfo(float).eps)*np.max(abs(den))):
            return None
        # Recover the actual residual on P before the diagonal scaling.
        rp = row[:self.k]*np.minimum(energy-diag[:self.k], -0.07)
        if self.coupling:
            rp += self._project(row)
        z = ((rp@self.basis)/den)@self.basis.T
        return z if np.isfinite(z).all() else None

    def update(self, trial, b, c_hv, active, energy, cas_projection, diag,
               v, hv, tail, tile):
        """Update active rows in place after any history rotation, before expand.

        energy contains the total Ritz energies. cas_projection is computed
        before the history is overwritten. v and hv refer to retained rows.
        With compressed images, hv contains only the FP64 anchor rows and
        tail contains the remaining shifted images in FP32.
        """
        tic = perf_counter()
        nr, rows = len(energy), len(v)
        count = len(hv)
        if (trial.shape != (nr, self.n) or trial.dtype != np.float64 or
                not trial.flags.c_contiguous or cas_projection.shape != (nr, self.k) or
                v.shape != (rows, self.n) or hv.shape != (count, self.n) or
                (tail is None and count != rows) or
                (tail is not None and tail.shape != (rows-count, self.n)) or
                diag.shape != (self.n,) or b.shape != (nr, rows) or c_hv.shape != b.shape or
                tile <= 0 or np.shares_memory(v, trial) or np.shares_memory(hv, trial) or
                (tail is not None and np.shares_memory(tail, trial))):
            raise ValueError("Incompatible Schur preconditioner arrays")
        active = np.asarray(active)
        if (active.ndim != 1 or active.dtype.kind not in "iu" or
                (len(active) and (active[0] < 0 or active[-1] >= nr or
                                  np.any(active[1:] <= active[:-1])))):
            raise ValueError("Expected ordered active root indices")
        changed = []
        k = self.k
        for i in active:
            row = trial[i]
            z = self._proposal(row, energy[i], cas_projection[i], diag)
            if z is None:
                self.fallbacks += 1
                continue
            if self.feedback:
                y = self._external(z)
                if not all(np.isfinite(y[s]).all() for s in _tiles(self.n, tile)):
                    self.fallbacks += 1
                    continue
                for s in _tiles(self.n-k, tile):
                    t = slice(k+s.start, k+s.stop)
                    row[t] += y[t]/np.minimum(energy[i]-diag[t], -0.07)
                del y
                changed.append(i)
            else:
                # With no feedback, all differences are within the short CAS
                # prefix. No extra scan over either long history is necessary.
                delta = z-row[:k]
                b[i] += v[:, :k]@delta
                c_hv[i, :count] += hv[:, :k]@delta
                if tail is not None:
                    c_hv[i, count:] += tail[:, :k]@delta
            row[:k] = z
            self.updates += 1
        if changed:
            tic2 = perf_counter()
            b[changed] = c_hv[changed] = 0.
            # One common pass over both histories for all active roots.
            width = min(tile, max(1, (16 << 20)//(8*max(1, rows))))
            for sl in _tiles(self.n, width):
                z = trial[changed, sl]
                b[changed] += z@v[:, sl].T
                c_hv[changed, :count] += z@hv[:, sl].T
                if tail is not None:
                    c_hv[changed, count:] += z@tail[:, sl].astype(float).T
            self.overlap += perf_counter()-tic2
        self.seconds += perf_counter()-tic

    def report(self):
        return dict(schur_host_factor_bytes=0 if self.boundary is None else self.boundary.bytes,
                    schur_hpp_only=not self.coupling, schur_feedback=self.feedback,
                    schur_updates=self.updates, schur_fallbacks=self.fallbacks,
                    schur_phq_vectors=self.phq, schur_qhp_vectors=self.qhp,
                    schur_seconds=self.seconds, schur_action_seconds=self.compute,
                    schur_transfer_seconds=self.transfer, schur_overlap_seconds=self.overlap,
                    schur_h2d_bytes=self.h2d, schur_d2h_bytes=self.d2h,
                    schur_transfer_bytes=self.h2d+self.d2h)
