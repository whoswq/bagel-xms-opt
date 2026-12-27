# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolve a CI correlation energy relative to the common Dyall diagonal.

r is the normalized reference projection, q the external CI vector in
intermediate normalization, and p the remaining CAS component. With
b=QHr, t=(e-D)^(-1)b, P=CAS and Q=1-P within the RAS,

 b.T(q-t) = t.T[(e-E)q + (H_QQ-D)q + H_QP p].

The same-sector and cross-sector parts of H_QQ are measured separately.
This identity involves the converged CI wavefunction, not a PT3 estimate.
"""
from math import sqrt

import numpy as np

from tools.gpu.research.nevpt2.invariant.csf.solver import Problem


def _external(data):
    """Rebuild the SA Fock matrix and verify the external MO convention."""
    problem = Problem(data["h1"], data["df"], int(data["nclosed"]), int(data["nact"]),
                      int(data["nelec_active"]), float(data["enuc"]), data["ci"],
                      int(data["nfrozen"]), np, 1024)
    f = (problem.rotation*problem.eps)@problem.rotation.T
    diag = f.diagonal()
    off = float(np.max(abs(f-np.diag(diag))))
    if off > 1.e-9:
        raise ValueError(f"Need semicanonical SA closed and virtual orbitals, off-diagonal {off} Eh")
    return (-diag[:problem.p], diag[problem.o:]), off


def _propagate(op, orbitals, source, reference):
    """Apply the undamped inverse separately for every external label."""
    xp = op.xp
    first = xp.zeros_like(source)
    for channel, internal in op.internal:
        if not sum(channel.sector):
            continue
        mu, u = np.linalg.eigh(internal)
        u = xp.asarray(u)
        delta = xp.asarray(reference-mu)[None, None, :]
        for i, (pair, energies) in enumerate(zip(channel.pairs, orbitals)):
            if pair.count:
                v = xp.asarray(energies)
                if pair.count == 2:
                    v = v[pair.first]+v[pair.second]
                delta = delta-v.reshape((1, -1, 1) if i else (-1, 1, 1))
        if float(xp.min(abs(delta))) < 1.e-10:
            raise ArithmeticError("Singular undamped Dyall denominator")
        z = channel.view(source).reshape(-1, len(u)) @ u
        z /= delta.reshape(-1, len(u))
        channel.view(first)[:] = (z @ u.T).reshape(channel.shape)
    return first


def resolve(op, data, cas, source, x, result, tol):
    """Return one decomposition per CI root in final energy order, in Eh."""
    xp = op.xp
    orbitals, off = _external(data)
    roots = []
    for i, match in enumerate(result["correlation"]):
        if match is None:
            roots.append(None)
            continue
        norm = sqrt(match["weight"])
        indices = match["reference"]
        weights = np.asarray(result["overlap"][i])[indices]/norm
        e, energy = match["reference_Eh"], result["energy_Eh"][i]
        b = xp.asarray(weights) @ source[xp.asarray(indices)]
        b[:op.cas] = 0.
        t = _propagate(op, orbitals, b, e)
        q = x[i]/norm
        p = xp.zeros_like(b)
        p[:op.cas] = q[:op.cas]-xp.asarray(weights @ cas[indices])
        q[:op.cas] = 0.
        same, cross, rest = (xp.zeros_like(b) for _ in range(3))
        for block in op.blocks:
            left, right = block.left.channel.sector, block.right.channel.sector
            if sum(left):
                if not sum(right):
                    block.apply(p, rest)
                else:
                    block.apply(q, same if left == right else cross)
        sectors = {}
        for (h, v), sel in op.sectors.items():
            if h+v == 0:
                continue

            def project(z):
                return float(t[sel] @ z[sel])

            ci = float(b[sel] @ q[sel])
            # t^T D q = (e t - b)^T q avoids another Hamiltonian product.
            corrections = dict(energy_feedback=(e-energy)*project(q),
                               intra=project(same)-e*project(q)+ci,
                               inter=project(cross), cas_relax=project(rest))
            pt2 = project(b)
            error = ci-pt2-sum(corrections.values())
            if not abs(error) <= 4*tol+2.e-9:
                raise ArithmeticError(f"Dyall identity failed for root {i}, ({h},{v}): {error} Eh")
            sectors[f"{h}h{v}p"] = dict(pt2=pt2, mrci=ci, **corrections, error=error)
        totals = {k: sum(row[k] for row in sectors.values()) for k in next(iter(sectors.values()), {})}
        roots.append(dict(reference=e, energy=energy, weight=match["weight"], sectors=sectors,
                          totals=totals, first_order_norm_sq=float(t@t)))
    return dict(fock_offdiag_Eh=off, roots=roots)
