# SPDX-License-Identifier: GPL-3.0-or-later
"""Transpose of the projected equal-weight CSF response and frozen boundary."""
from math import prod

import numpy as np


def _rotation(h, b, dh, db, symmetric):
    """Coefficient of K from <dh,K^T h+h K> and its DF counterpart."""
    n = len(h)
    if not symmetric:
        dh = dh + dh.swapaxes(1, 2)
        db = db + db.swapaxes(2, 3)
    out = h @ dh + b.reshape(-1, n).T @ db.reshape(len(db), -1, n)
    return 2*out if symmetric else out


def _occupied_rotation(h, b, dh, db, charge):
    """Rotate the symmetric seed without forming its VV block."""
    batch, _, n, o = db.shape
    out = h @ dh
    out[:, :, :o] += b.reshape(-1, n).T @ db.reshape(batch, -1, o)
    bo = b[:, :o].reshape(-1, n)
    vo = db[:, :, o:].swapaxes(2, 3)
    out[:, :, o:] += bo.T @ vo.reshape(batch, -1, n-o)
    out[:, :, o:] += charge.field[:, o:] @ dh[:, o:, o:]
    # dB is symmetric. Fold OV onto VO before adding the (unsymmetrized)
    # response contributions, whose second index is always occupied.
    db[:, :, o:] *= 2
    return 2*out


def _pair(b, g):
    """Both DF legs of the adjoint of (pi|jk), i,j,k occupied."""
    batch, n, o, _, _ = g.shape
    q = len(b)
    g = g.reshape(batch, n*o, o*o)
    out = (b[:, :o, :o].reshape(q, -1) @ g.swapaxes(1, 2)).reshape(batch, q, n, o)
    out[:, :, :o, :o] += (b[:, :n, :o].reshape(q, -1) @ g).reshape(batch, q, o, o)
    return out


def _frozen(cp, pulay, connection, x, dh, db):
    """Fold the frozen/inactive Fock eigenvector response into the CP seed."""
    xp, k, p, o = cp.xp, cp.k, cp.p, cp.o
    batch, q = len(dh), len(cp.b)
    omega = pulay+connection
    f = (omega[:, :k, k:p]-omega[:, k:p, :k].swapaxes(1, 2))/cp.gap
    d1 = f.reshape(batch, -1) @ cp.frozen.reshape(k*(p-k), -1)
    x += (2/cp.m)*d1 @ cp.tr1.reshape(d1.shape[1], -1)
    dh[:, :k, k:p] += f
    g = xp.zeros((batch, o, o, o, o))
    w = f[:, :, :, None, None]*cp.dm[0]
    g[:, :k, k:p] += w
    g[:, :k, :, :, k:p] -= .5*w.transpose(0, 1, 3, 4, 2)
    dbf = _pair(cp.b, g)
    db[:, :, :o, :o] += dbf
    # Only occupied columns of the rotation acquire a contribution.
    pulay[:, :, :k] += cp.h[:, k:p] @ f.swapaxes(1, 2)
    pulay[:, :, k:p] += cp.h[:, :k] @ f
    bo = cp.b[:, :o, :].reshape(q*o, -1)
    pulay[:, :, :o] += bo.T @ (dbf+dbf.swapaxes(2, 3)).reshape(batch, q*o, o)


def _relax(cp, z, dh, db, pulay):
    """Add the adjoint of the CP source after the transposed Z-vector solve."""
    xp, n, o, p, a = cp.xp, len(cp.h), cp.o, cp.p, cp.a
    batch = len(dh)
    gamma = xp.zeros((batch, n, n))
    gamma[:, cp.rows, cp.cols] = z[:, :cp.no]
    gamma = (gamma-gamma.swapaxes(1, 2))[:, :, :o]
    one, two = cp.dm
    h = 2*gamma @ one.T
    g = (2*gamma @ two.reshape(o, o**3)).reshape(batch, n, o, o, o)
    if z.shape[1] > cp.no:
        v = (2/cp.m)*z[:, cp.no:]
        d = (v @ cp.tr1.reshape(-1, v.shape[1]).T).reshape((batch,)+(o-p,)*2)
        t = cp.rdm2(v)
        h[:, a, a] += d
        g[:, a, a, a, a] += .5*t
        if p:
            core = d[:, :, :, None, None]*xp.eye(p)
            g[:, a, a, :p, :p] += 2*core
            g[:, a, :p, :p, a] -= core.transpose(0, 1, 3, 4, 2)
    b = _pair(cp.b, g)
    dh[:, :, :o] += h
    db[:, :, :, :o] += b
    # Only o columns changed. Form their two Pulay contributions directly
    # instead of symmetrizing another batch of full q x n x n adjoints.
    pulay[:, :, :o] += cp.h @ h + cp.b.reshape(-1, n).T @ b.reshape(batch, -1, o)
    bo = cp.b[:, :o, :].reshape(-1, n)
    pulay += cp.h[:, :o] @ h.swapaxes(1, 2) + bo.T @ b.swapaxes(2, 3).reshape(batch, -1, n)


def _panel(cp, seed, symmetric, diagnostic, charge):
    xp = cp.xp
    dh, db = seed['h1'], seed['df']
    x = cp.project(seed['ci']).reshape(len(dh), -1)
    pulay = (_rotation(cp.h, cp.b, dh, db, symmetric) if charge is None else
             _occupied_rotation(cp.h, cp.b, dh, db, charge))
    if 0 < cp.k < cp.p:
        _frozen(cp, pulay, seed['connection'], x, dh, db)
    omega = seed['connection'] + pulay
    u = omega[:, cp.rows, cp.cols]-omega[:, cp.cols, cp.rows]
    z = cp._solve(xp.concatenate((u, x), axis=1).T, transpose=True, diagnostic=diagnostic)
    _relax(cp, z.T, dh, db, pulay)
    return cp.integrals.contract(dh, db, pulay, seed['enuc'], cp.b, charge)


def dsrg_pullback(cp, panel):
    """Consume DSRG seeds, including the external connection.

    Only the Coulomb terms in Adjoint.matrix() touch two virtual indices
    of the DF adjoint. Both terms have the same one-electron weight there.
    The external seed starts at zero, and frozen and CP response updates
    add only occupied columns. This structure need not hold for arbitrary
    callers of Response.pullback(), even with symmetric=True.
    """
    compact = panel["df"].shape[-1] < len(cp.h)
    charge = cp.integrals.coulomb(cp.b, cp.dm[0]) if compact else None
    return pullback(cp, panel, overwrite=True, symmetric=True, charge=charge)


def pullback(cp, adjoint, *, overwrite=False, symmetric=False, charge=None):
    """Batch objective seeds. Never stack the derivative DF factors by atom."""
    xp = cp.xp
    shapes = dict(h1=cp.h.shape, df=cp.b.shape, ci=cp.c.shape,
                  connection=cp.h.shape, enuc=())
    if charge is not None:
        shapes['df'] = cp.b.shape[:2]+(cp.o,)
    if not adjoint or not set(adjoint) <= set(shapes):
        raise ValueError("expected h1, df, ci, connection or enuc adjoints")
    batch, inputs = None, {}
    for key, x in adjoint.items():
        if not hasattr(x, "dtype"):
            x = np.asarray(x)
        tail = shapes[key]
        prefix = x.shape[:x.ndim-len(tail)]
        if (x.dtype.kind not in "fiu" or x.shape != prefix+tail or
                (batch is not None and prefix != batch) or not prod(prefix)):
            raise ValueError("inconsistent shape or type of CP adjoints")
        batch = prefix
        inputs[key] = x.reshape((prod(batch),)+tail)
    count = prod(batch)
    width = cp.work.width(count)
    out = xp.empty((count, cp.natm, 3))
    cp.info.update(last_rhs=count, last_rhs_block=width, last_rhs_batches=(count+width-1)//width)
    checks = xp.empty((cp.info['last_rhs_batches'], 4))
    for i, start in enumerate(range(0, count, width)):
        stop = min(start+width, count)
        seed = {}
        finite = None
        for key, shape in shapes.items():
            if key in inputs:
                x = cp.work.load(inputs[key][start:stop], 'seed')
                ok = xp.isfinite(x).all()
                finite = ok if finite is None else finite & ok
                seed[key] = x.astype(xp.float64, copy=not overwrite and key in ('h1', 'df'))
            else:
                seed[key] = xp.zeros((stop-start,)+shape)
        if xp is np and not finite:
            raise ValueError("nonfinite CP adjoint")
        checks[i, 2] = ~finite
        out[start:stop] = _panel(cp, seed, symmetric, checks[i, :2], charge)
        checks[i, 3] = ~xp.isfinite(out[start:stop]).all()
        del seed
    summary = checks.max(axis=0)
    if xp is not np:
        summary = xp.asnumpy(summary)
        cp.info['d2h_bytes'] += summary.nbytes
    if summary[2]:
        raise ValueError("nonfinite CP adjoint")
    if not summary[1] < 1.e-10:
        raise ValueError("CP residual exceeds tolerance")
    cp.info['last_solve_residual'] = float(summary[0])
    if summary[3]:
        raise ArithmeticError("nonfinite Cartesian derivative")
    return out.reshape(batch+(cp.natm, 3))
