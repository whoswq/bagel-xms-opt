# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower exchange-related external diagrams to a common panel product."""
from functools import lru_cache


@lru_cache(maxsize=1)
def _damping(xp):
    return xp.ElementwiseKernel(
        "float64 v, float64 l, float64 r, float64 s", "float64 m, float64 t",
        """
        double d = l + r;
        double x = -s*d*d;
        double e = exp(x);
        m = v * (1. + e);
        t = d == 0. ? 0. : v * ((x > -0.25 ? -expm1(x) : 1. - e) / d);
        """, "dsrg_damped_pair")


def damp(xp, v, l, r, s):
    """Compute M and T in one pass without a full-denominator array."""
    return _damping(xp)(v, l[:, :, None, None], r, s)


def compress(xp, sector, left, right):
    """Specialize the generated W1 and W2 sums over a shared external axis."""
    if sector == "1h2p":
        # [iaub] -> [u,iab]. Exchange acts only on virtuals.
        m, t = left["cvuv"], right["cvuv"]
        count = m.shape[2]
        a = m.transpose(2, 0, 1, 3).reshape(count, -1)
        b = (2*t-t.swapaxes(1, 3)).transpose(2, 0, 1, 3).reshape(count, -1)
        return {1: a @ b.T}
    if sector == "2h1p":
        # [iujb] -> [u,ijb]. The zero-body term is -2 Tr(W1).
        m, t = left["cucv"], right["cucv"]
        count = m.shape[1]
        a = m.swapaxes(0, 1).reshape(count, -1)
        b = (t.swapaxes(0, 2)-2*t).swapaxes(0, 1).reshape(count, -1)
        w = b @ a.T
        return {0: -2*xp.trace(w), 1: w}
    if sector == "0h2p":
        # T[ev,gw] = T[gw,ev] because both axes use the same DF block.
        m, t = left["uvuv"], right["uvuv"]
        count = m.shape[0]
        a = m.swapaxes(1, 2).reshape(count*count, -1)
        b = t.swapaxes(1, 2).reshape(count*count, -1)
        return {2: (0.5*(a @ b.T)).reshape((count,)*4).swapaxes(1, 2)}
    return None
