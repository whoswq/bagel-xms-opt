# SPDX-License-Identifier: GPL-3.0-or-later
"""Rectangular AO DF transformation for spin-free DSRG."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _charge_kernel():
    import cupy as cp
    return cp.RawKernel(Path(__file__).with_name("charge.cu").read_text(), "dsrg_charge")


def _coulomb(xp, w, density):
    """Apply W.T @ W to the two unwhitened charges without forming the metric."""
    q, r = w.shape
    if xp is np:
        t = w.astype(np.longdouble, copy=False)
        return (t.T @ (t @ density)).astype(np.float64)
    density = xp.ascontiguousarray(density)
    task = _charge_kernel()
    mid = xp.empty((q, 2), dtype=xp.float64)
    low = xp.empty_like(mid)
    out = xp.empty_like(density)
    task(((q+3)//4,), (128,), (w, density, low, mid, low, np.int32(q), np.int32(r), np.int32(0)))
    task(((r+3)//4,), (128,), (w, mid, low, out, low, np.int32(r), np.int32(q), np.int32(1)))
    return out


@dataclass(frozen=True)
class AOFactors:
    """Real inputs. B[Q,i,j] = W[Q,P] C[mu,i] C[nu,j] raw[mu,nu,P].

    The caller supplies the same whitening (including its orientation) as
    the CASSCF calculation. Neither an AO nor an MO three-index tensor with
    two virtual indices is whitened here.
    """
    mo: np.ndarray
    raw: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        if any(x.dtype.kind != "f" for x in (self.mo, self.raw, self.w)):
            raise ValueError("expected real floating point AO data")
        if self.mo.ndim != 2 or self.w.ndim != 2 or not self.w.size:
            raise ValueError("invalid MO or whitening dimensions")
        n, m = self.mo.shape
        if not 0 < m <= n or self.raw.shape != (n, n, self.w.shape[1]):
            raise ValueError("invalid AO dimensions")
        if not np.isfinite(self.mo).all() or not np.isfinite(self.w).all():
            raise ValueError("nonfinite MO coefficients or whitener")

    @property
    def shape(self):
        return (len(self.w), self.mo.shape[1], self.mo.shape[1])

    def fold(self, h, c, a, k, dm, xp, cap, mm):
        """Return the closed Fock, SA Fock and retained legs. Scratch is in bytes."""
        n, m = self.mo.shape
        o, (q, r) = c+a, self.w.shape
        # Keep the one-occupied-index MO factors, the rectangular AO
        # intermediate, and a panel at a time. Repeat the raw traversal for
        # J only if it cannot be kept resident with the working arrays.
        room = cap//8 - (q*r + 8*n*n + n*o*q + max(n*o*q, 2*n*r))
        unit = n*r*3 + o*(q+r)
        if room < unit:
            raise MemoryError("cannot fit one AO slab and occupied DF factors")
        raw = self.raw
        if xp is not np and self.raw.size+unit <= room:
            raw = xp.asarray(raw, dtype=xp.float64, order="C")
            room -= raw.size
        width = min(n, room//unit)
        coeff = xp.asarray(self.mo, dtype=xp.float64, order="C")
        w = xp.asarray(self.w, dtype=xp.float64, order="C")
        active = xp.asarray(dm, dtype=xp.float64)
        # Accumulate one unwhitened charge per AO row in native FP64.
        # Tracing the large transformed factors instead makes the closed
        # Coulomb energy sensitive to the slab-dependent GEMM selection.
        charge_rows = xp.zeros((n, 2, r), dtype=xp.float64)
        act_coeff = coeff[:, c:o] @ active
        half = xp.empty((n, o, q), dtype=xp.float64)
        ok = xp.asarray(True)
        for lo in range(0, n, width):
            sl = slice(lo, min(lo+width, n))
            block = xp.asarray(raw[sl], dtype=xp.float64, order="C")
            # Symmetry is needed for exchange and for reusing the occupied
            # index as a bra. A NaN in either orientation also fails.
            other = xp.asarray(raw[:, sl], dtype=xp.float64)
            ok &= (xp.max(xp.abs(block-other.swapaxes(0, 1))) <= 1.e-10)
            del other
            z = coeff[:, :o].T @ block
            if c:
                charge_rows[sl, :1] = 2*(coeff[sl, None, :c] @ z[:, :c])
            charge_rows[sl, 1:] = act_coeff[sl, None] @ z[:, c:]
            half[sl] = mm(z.reshape(-1, r), w.T).reshape(-1, o, q)
            del z, block
        if not bool(ok):
            raise ValueError("invalid AO DF pair symmetry or nonfinite factors")
        raw_charge = _coulomb(xp, w, charge_rows.sum(axis=0).T)
        del charge_rows
        b = mm(coeff.T, half.reshape(n, -1)).reshape(m, o, q)
        del half
        del w
        j = xp.empty((n, n, 2), dtype=xp.float64)
        for lo in range(0, n, width):
            sl = slice(lo, min(lo+width, n))
            block = xp.asarray(raw[sl], dtype=xp.float64, order="C")
            j[sl] = (block.reshape(-1, r) @ raw_charge).reshape(-1, n, 2)
            del block
        del raw
        charge = coeff.T @ j.transpose(2, 0, 1) @ coeff
        # Raw pair symmetry was checked above. Preserve that symmetry after
        # the diffuse-orbital congruence, just as for the bare Hamiltonian.
        charge = (charge + charge.swapaxes(1, 2))*0.5
        fc = xp.asarray(h) + charge[0]
        if c:
            core = xp.ascontiguousarray(b[:, :c]).reshape(m, -1)
            fc -= core @ core.T
            del core
        act = xp.ascontiguousarray(b[k:, c:o])
        f = fc[k:, k:] + charge[1, k:, k:]
        f -= 0.5 * ((active @ act).reshape(m-k, -1) @ act.reshape(m-k, -1).T)
        return fc, f, xp.ascontiguousarray(b[k:, k:])
