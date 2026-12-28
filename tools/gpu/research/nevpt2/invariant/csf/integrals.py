"""Closed-core folding, common Dyall semicanonical frame and 2h2p in FP64.

Indices are spatial. The DF input contains whitened (Q, n, n) factors in
the full MO basis. Returned indices start after the frozen core.
"""
import warnings

import numpy as np

# test_integrals.py also runs as a script, with integrals imported either
# directly or under the short csf package. Use one canonical module name
# so all entry points recognize the same factor objects.
if not __package__ or __package__ == "csf":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

from tools.gpu.research.common.df import (
    DFFactors as _Factors,
    as_host as _host,
    closed_pair as pair,
    fold_fock as _df_fock,
    require_finite as _finite,
    workspace_bytes as _budget,
)


def _dense_fock(h, g, c, a, k, dm):
    _finite(np, g)
    sl = slice(c, c + a)
    fc = h + 2 * np.einsum("pqii->pq", g[:, :, :c, :c]) - np.einsum("piiq->pq", g[:, :c, :c, :])
    f = fc + np.einsum("pquv,vu->pq", g[:, :, sl, sl], dm)
    f -= 0.5 * np.einsum("puvq,vu->pq", g[:, sl, sl, :], dm)
    return fc, f[k:, k:]


def active(g, p, a):
    """Active four-index tensor in spatial order."""
    if isinstance(g, _Factors):
        return g.active()
    return g[(slice(p, p + a),) * 4]


def prepare(h, eri, nclosed, nact, enuc, frozen, dm, xp, max_mib, *, profile=None):
    """Return fc, g on xp and eps, Ecore, rotation on the host.

    A streamed provider must expose shape and dtype and yield the requested
    whitened (Q-slice, n, n) slabs through ordinary slice indexing.
    """
    if (
        not all(np.isrealobj(x) for x in (h, dm, enuc))
        or not np.isfinite(enuc)
        or np.dtype(eri.dtype).kind not in "fiu"
    ):
        raise ValueError("real integrals, spin-free density and finite nuclear energy required")
    h, dm = (np.asarray(_host(xp, x), dtype=np.float64) for x in (h, dm))
    c, a, k = map(int, (nclosed, nact, frozen))
    if (
        (c, a, k) != (nclosed, nact, frozen)
        or h.ndim != 2
        or h.shape[0] != h.shape[1]
        or not (0 <= k <= c and 0 < a <= len(h) - c)
        or dm.shape != (a, a)
    ):
        raise ValueError("invalid core, active or frozen dimensions")
    for x in (h, dm):
        _finite(np, x)
        if not np.allclose(x, x.T, rtol=0, atol=1.0e-10):
            raise ValueError("non-Hermitian one-body operator or density")
    n, p, o = len(h) - k, c - k, c + a - k
    cap = _budget(xp, max_mib)
    df = len(eri.shape) == 3 and eri.shape[0] > 0 and eri.shape[1:] == h.shape
    if df:
        fc, f, leg = _df_fock(h, eri, c, a, k, dm, xp, cap)
        fc, f = _host(xp, fc), _host(xp, f)
    elif eri.shape == (len(h),) * 4:
        if 24 * (n * o) ** 2 > cap:
            raise MemoryError("dense MO transformation exceeds workspace")
        eri = np.asarray(_host(xp, eri), dtype=np.float64)
        fc, f = _dense_fock(h, eri, c, a, k, dm)
    else:
        raise ValueError("expected full MO DF or four-index integrals")
    _finite(np, fc)
    _finite(np, f)
    # Both frozen and correlated closed shells contribute to this scalar.
    ecore = float(enuc + np.trace(h[:c, :c] + fc[:c, :c]))
    _finite(np, ecore)
    rot, eps = np.eye(n), np.zeros(n)
    for block in (slice(p), slice(o, n)):
        eps[block], rot[block, block] = np.linalg.eigh(f[block, block])
    r = xp.asarray(rot)
    fc = r.T @ xp.asarray(fc[k:, k:]) @ r
    if df:
        q = eri.shape[0]
        leg = (r.T @ leg.reshape(n, -1)).reshape(n, o, q)
        leg = xp.ascontiguousarray(r[:o, :o].T @ leg)
        g = None
        if 8 * (n * o) ** 2 <= cap // 3:
            flat = leg.reshape(n * o, q)
            try:
                g = (flat @ flat.T).reshape(n, o, n, o)
            except MemoryError:
                warnings.warn("Full Gram unavailable, keeping DF factors", RuntimeWarning)
        if g is None:
            g = _Factors(leg, p, xp, cap)
    else:
        g = xp.asarray(eri[k:, k : c + a, k:, k : c + a])
        for mat in [r, r[:o, :o]] * 2:
            g = xp.tensordot(g, mat, axes=(0, 0))
    if not isinstance(g, _Factors):
        _finite(xp, g)
    if profile is not None:
        path = "full_gram" if df else "four_index"
        if isinstance(g, _Factors):
            path = "active_gram" if g.rect is not None else "df_gather"
        profile.update(
            gram=path,
            gram_bytes=int(g.nbytes),
            gram_device="cpu" if xp is np else "cuda",
            fock_device="cpu" if xp is np or not df else "cuda",
            frozen=k,
        )
    return fc, g, eps, ecore, rot
