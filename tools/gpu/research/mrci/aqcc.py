# SPDX-License-Identifier: GPL-3.0-or-later
"""State-specific, full-CAS MR-ACPF and MR-AQCC in the singlet MR-CISD space.

COLUMBUS (2025), doi:10.1021/acs.jpca.5c02047, Eqs. 10–12. The stationary
equations on each reference i are (H-e_i)x = delta_i (P+g Q)x. A shared
orthonormal trial space can be used for every i, but the reduced problems
and the final physical residuals have to be solved separately.
"""
import argparse
import json
from operator import index
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from . import aqcc_equations as eq
from .csf_graph import Coupling
from .csf_offload import _restart_space
from .csf_solve import available, capacity, host, orthogonal, reference, sync
from .csf_stream import StreamHamiltonian
from .offload import _augment, _backend


def _groups(e):
    i = 0
    while i < len(e):
        k = i+1
        while k < len(e) and abs(e[k]-e[i]) <= 1.e-9:
            k += 1
        yield np.arange(i, k)
        i = k


def _ritz(projected, cas, c, refs, g):
    """Follow the CAS projection of each target or near-degenerate manifold."""
    eye = np.eye(len(projected))
    metric = eq.metric(eye, cas@cas.T, g)
    delta = np.empty(len(refs))
    rot = np.empty((len(refs), len(projected)))
    for group in _groups(refs):
        first = group[0]
        w, u = eigh(projected-refs[first]*eye, metric)
        # The W-normalized generalized vectors need Euclidean normalization
        # for physical CAS weights. Use the whole group as an overlap target.
        u /= np.linalg.norm(u, axis=0)
        overlap = c[group]@cas.T@u
        score = np.sum(overlap**2, axis=0)
        choices = np.sort(np.argsort(-score, kind="stable")[:len(group)])
        for i, j in zip(group, choices):
            if refs[i] == refs[first]:
                delta[i], rot[i] = w[j], u[:, j]
            else:
                # Do not round away a small reference splitting. Follow the
                # aligned Ritz vector in the actual state-specific problem.
                vals, vecs = eigh(projected-refs[i]*eye, metric)
                k = np.argmax(abs(u[:, j]@metric@vecs))
                delta[i], rot[i] = vals[k], vecs[:, k]/np.linalg.norm(vecs[:, k])
    return delta, rot


def _verify(op, x, e, c, g, tol):
    """Reapply unshifted H. Check the residual, (p + g q)/2 times the gradient."""
    xp, k = op.xp, op.cas
    nr = len(e)
    gram = host(x@x.T)
    coeff = host(x[:, :k])
    overlap = coeff@c.T
    p = np.einsum("ij,ij->i", coeff, coeff)
    delta, errors = np.empty(nr), np.empty(nr)
    for i in range(nr):
        hx = op.apply(x[i])
        h, q = host(xp.stack((x[i]@hx, x[i, k:]@x[i, k:])))
        delta[i] = eq.correlation(h, p[i], q, e[i], g)
        a, b = eq.offsets(e[i], delta[i], g)
        hx[:k] -= a*x[i, :k]
        hx[k:] -= b*x[i, k:]
        errors[i] = float(xp.linalg.norm(hx))
        del hx
    if (not np.all(errors <= tol) or not np.isfinite(delta).all() or
            np.max(abs(np.diag(gram)-1)) > 1.e-9):
        raise ArithmeticError(f"Invalid state-specific normalization or residuals {errors}")
    # Different references mean different operators. Test linear independence,
    # not Euclidean orthogonality between separate stationary states.
    smallest = float(np.linalg.eigvalsh(gram)[0])
    if smallest < 1.e-10:
        raise ArithmeticError("Selected state-specific roots are linearly dependent")
    matches = []
    for group in _groups(e):
        block = overlap[np.ix_(group, group)]
        sv = np.linalg.svd(block, compute_uv=False)
        for i in group:
            matches.append(dict(reference=group.tolist(),
                                weight=float(overlap[i, group]@overlap[i, group]),
                                projection_singular_values=sv.tolist()))
    energy = e+delta
    return dict(energy_Eh=energy.tolist(), gap_eV=((energy-energy[0])*27.211386245988).tolist(),
                correlation_Eh=delta.tolist(), shift_Eh=((1-g)*delta).tolist(),
                residual=errors.tolist(), cas_weight=p.tolist(), cas_coefficients=coeff.tolist(),
                overlap=overlap.tolist(), root_matches=matches, state_gram=gram.tolist(),
                min_state_gram=smallest, low_overlap=[m["weight"] < .5 for m in matches])


class _Schur:
    """Approximate inverse on the full CAS, with the state-specific Q diagonal."""

    def __init__(self, op, mixed, feedback):
        self.op = op
        self.mixed, self.feedback = mixed, feedback
        self.e, self.u = np.linalg.eigh(op.hpp)
        self.calls = self.skipped = 0

    def update(self, trial, cas, diag, energies):
        # Q has already been scaled by D_i = 1/(e_i+g*delta_i - H_QQ,diag).
        # Solve S z = r_P + P H Q D_i r_Q, S ~ mu I - H_PP. Optionally
        # include D_i Q H P z in the external direction too.
        op, k, xp = self.op, self.op.cas, self.op.xp
        for row, p, energy in zip(trial, cas, energies):
            weight = p@p
            if not weight > 1.e-7:
                self.skipped += 1
                continue
            mu = (p@op.hpp@p)/weight
            den = np.minimum(mu-self.e, -.07)
            if self.mixed:
                t = xp.zeros(k, dtype=np.float32)
                dq = row.astype(np.float32)
                for block in op.to_cas:
                    block.apply(dq, t)
                del dq
            else:
                t = op.project_cas(row)
            rp = host(row[:k]+t)
            z = ((rp@self.u)/den)@self.u.T
            if not np.isfinite(z).all():
                self.skipped += 1
                continue
            if self.feedback:
                if self.mixed:
                    y = xp.zeros(op.dim, dtype=np.float32)
                    zp = xp.asarray(z, dtype=np.float32)
                    for block in op.seeds:
                        block.apply(zp, y)
                else:
                    zp = xp.zeros(op.dim)
                    zp[:k] = xp.asarray(z)
                    y = op.apply_cas(zp)
                row[k:] += y[k:]/xp.minimum(energy-diag[k:], -.07)
                del y
            row[:k] = xp.asarray(z)
            self.calls += 1


def _iterate(op, e, ci, nelec, method, max_space, tol, maxiter, verbose, return_vectors,
             preconditioner, mixed):
    g = eq.weight(index(nelec), method)
    if not 0 < tol < 1 or maxiter < 1 or max_space < 1:
        raise ValueError("Invalid Davidson parameters")
    xp, n, k = op.xp, op.dim, op.cas
    e, c = reference(e, ci, k)
    nr = len(e)
    if (not 1 <= k <= n or op.diag.shape != (n,) or op.diag.dtype != np.float64 or
            not np.isfinite(host(op.diag)).all()):
        raise ValueError("Expected a finite FP64 diagonal on the whole CSF space")
    diag = xp.asarray(op.diag)
    start = perf_counter()
    schur = None
    if preconditioner != "diagonal":
        schur = _Schur(op, mixed, preconditioner == "feedback")
    base = e[0]
    refs = e-base
    # Initial CAS actions warm up the device before capacity is finalized.
    seed = xp.zeros(n, dtype=np.float64)
    source = xp.empty((nr, n), dtype=np.float64)
    apply_cas = getattr(op, "apply_cas", op.apply)
    for i in range(nr):
        seed[:k] = xp.asarray(c[i])
        source[i] = apply_cas(seed)
        source[i, :k] -= base*seed[:k]
    del seed
    cas_error = np.linalg.norm(host(source[:, :k])-refs[:, None]*c, axis=1)
    if not np.all(cas_error < 1.e-8):
        raise ValueError(f"CAS reference disagrees with H_PP, residuals {cas_error}")
    action_seconds = perf_counter()-start
    cap = capacity(n, nr, available(xp), max_space)
    if verbose:
        print(method, "correlated electrons", nelec, "weight", g,
              "CSFs", n, "columns", cap, flush=True)
    v = xp.empty((cap, n), dtype=np.float64)
    hv = xp.empty_like(v)
    v[:nr] = 0
    v[:nr, :k] = xp.asarray(c)
    hv[:nr] = source
    del source
    projected = np.zeros((cap, cap))
    rows, end = 0, nr
    restarts, columns = 0, nr
    stage = "coarse" if mixed else "fp64"
    anchors, proposals, refreshes = nr, 0, 0
    best, stalled, asymmetry = np.inf, 0, 0.
    fp64_finish = False
    previous = None
    for step in range(1, maxiter+1):
        approximate = stage != "fp64"
        left = host(hv[rows:end]@v[:end].T)
        right = host(v[rows:end]@hv[:end].T)
        asym = np.max(abs(left-right))
        if not asym < (1.e-4 if approximate and rows else 1.e-9):
            raise ArithmeticError(f"Non-Hermitian projected H, asymmetry {asym}")
        asymmetry = max(asymmetry, float(asym))
        projected[rows:end, :end] = 0.5*(left+right)
        # Protect the exact Ritz images after a refresh. Each new FP32
        # proposal is then multiplied by the small displacement only.
        if approximate and rows:
            projected[rows:end, :anchors] = right[:, :anchors]
        projected[:end, rows:end] = projected[rows:end, :end].T
        cas = host(v[:end, :k])
        delta, rot = _ritz(projected[:end, :end], cas, c, refs, g)
        a, b = eq.offsets(refs, delta, g)
        coeff = xp.asarray(rot)
        x = coeff@v[:end]
        res = coeff@hv[:end]
        res[:, :k] -= xp.asarray(a[:, None])*x[:, :k]
        res[:, k:] -= xp.asarray(b[:, None])*x[:, k:]
        errors = host(xp.linalg.norm(res, axis=1))
        if not np.isfinite(errors).all():
            raise ArithmeticError("Nonfinite state-specific residual")
        if verbose:
            print("ITER", step, stage, "columns", end, "E", (e+delta).tolist(),
                  "residual", errors.tolist(), flush=True)
        active = np.flatnonzero(errors > (max(1.e-5, tol) if stage == "coarse" else tol))
        if not len(active) and (stage != "coarse" or not proposals and max(errors) <= tol):
            break
        if step == maxiter:
            raise ArithmeticError(f"Unconverged after {maxiter} steps, residuals {errors}")
        if max(errors) < .8*best:
            best, stalled = max(errors), 0
        else:
            stalled += 1
        # Do not keep iterating against an accumulated FP32 image error.
        # Retain the converged displacements and switch to exact H actions.
        finish = stage == "refine" and stalled >= 6
        refresh = (stage == "coarse" and (not len(active) or stalled >= 5)) or finish
        if refresh or end+len(active) > cap:
            # Ritz directions for different references are nonorthogonal.
            # Restart with an orthonormal basis of their span and rotate HV
            # by exactly the same small matrix. Drop only dependent rows.
            _, sig, vt = np.linalg.svd(rot, full_matrices=False)
            rows = int(np.sum(sig > 1.e-12))
            anchors = rows if stage == "refine" else 0
            retain = vt[:rows]
            if not refresh and schur is not None and rows == nr:
                retain = _restart_space(retain, previous, cap)
                rows = len(retain)
            keep = xp.asarray(retain)
            previous = None
            v[:rows] = keep@v[:end]
            if refresh:
                # Coarse convergence alone cannot certify a stationary point.
                # Restore physically accurate images before the final search.
                gram = host(v[:rows]@v[:rows].T)
                whitener = np.linalg.solve(np.linalg.cholesky(gram), np.eye(rows))
                v[:rows] = xp.asarray(whitener)@v[:rows]
                sync(xp)
                tic = perf_counter()
                for i in range(rows):
                    hv[i] = op.apply(v[i])
                    hv[i] -= base*v[i]
                sync(xp)
                action_seconds += perf_counter()-tic
                anchors, end, rows = rows, rows, 0
                columns += end
                if finish:
                    fp64_finish = True
                    stage = "fp64"
                    if schur is not None:
                        schur.mixed = False
                else:
                    stage = "refine"
                restarts += 1
                refreshes += 1
                best, stalled = np.inf, 0
                del x, res
                continue
            hv[:rows] = keep@hv[:end]
            # The first Ritz block is a rotation of the accurate anchors
            # plus small corrections. Retain that accuracy across restarts.
            projected[:rows, :rows] = retain@projected[:end, :end]@retain.T
            restarts += 1
        else:
            rows = end
            previous = rot
        del x
        trial = res[xp.asarray(active)]
        del res
        trial[:, k:] /= xp.minimum(xp.asarray((b[active]+base)[:, None])-diag[k:], -.07)
        if schur is None:
            trial[:, :k] /= xp.minimum(xp.asarray((a[active]+base)[:, None])-diag[:k], -.07)
        else:
            schur.update(trial, rot[active]@cas, diag, b[active]+base)
        trial = orthogonal(xp, trial, v[:rows])
        end = rows+len(trial)
        v[rows:end] = trial
        del trial
        sync(xp)
        tic = perf_counter()
        for i in range(rows, end):
            hv[i] = op.apply_approx(v[i]) if approximate else op.apply(v[i])
            hv[i] -= base*v[i]
        sync(xp)
        action_seconds += perf_counter()-tic
        columns += end-rows
        proposals += (end-rows) if approximate else 0
    del v, hv, res
    verify_start = perf_counter()
    result = _verify(op, x, e, c, g, tol)
    if return_vectors:
        result["vectors"] = host(x)
    return dict(method=method, weight=g, correlated_electrons=nelec, csfs=n, cas_dimension=k,
                spin_adapted=True, state_specific=True, point_group=False,
                cas_energy_Eh=e.tolist(), cas_residual=cas_error.tolist(),
                max_asym=asymmetry, tolerance=tol, space=cap, iterations=step,
                restarts=restarts, sigma_vectors=columns+nr, action_seconds=action_seconds,
                precision="mixed" if mixed else "fp64", approximate_vectors=proposals,
                preconditioner=preconditioner, schur_updates=schur.calls if schur else 0,
                schur_skipped=schur.skipped if schur else 0,
                refreshes=refreshes, fp64_finish=fp64_finish,
                solver_seconds=verify_start-start, validation_seconds=perf_counter()-verify_start,
                **result)


def davidson(op, e, ci, nelec, method="aqcc", *, max_space=20, tol=1.e-9, maxiter=160,
             verbose=True, return_vectors=False, mixed=False, preconditioner="diagonal"):
    """Shared trial space, one generalized Ritz problem per fixed CAS energy."""
    if preconditioner not in ("diagonal", "schur", "feedback"):
        raise ValueError("Unknown preconditioner")
    args = op, e, ci, nelec, method, max_space, tol, maxiter, verbose, return_vectors, preconditioner
    failure = None
    if mixed:
        if not callable(getattr(op, "apply_approx", None)):
            raise ValueError("Mixed precision requires an approximate action")
        try:
            return dict(precision_fallback=None, **_iterate(*args, True))
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            failure = str(exc)
            if verbose:
                print("Retrying with physical FP64 actions after", failure, flush=True)
    return dict(precision_fallback=failure, **_iterate(*args, False))


def solve(data, method="aqcc", backend="auto", *, extra_roots=0, workspace_bytes=512 << 20,
          max_space=20, verbose=True, mixed=False, preconditioner="feedback", **kwargs):
    """Use the MR-CISD NPZ reference and its exact, tiled CSF Hamiltonian."""
    start = perf_counter()
    closed, frozen, active, ne = (index(np.asarray(data[key]).item()) for key in
                                  ("nclosed", "nfrozen", "nact", "nelec_active"))
    if not 0 <= frozen <= closed or closed+active > len(data["h1"]) or workspace_bytes <= 0:
        raise ValueError("Invalid orbital partition or workspace")
    nelec = 2*(closed-frozen)+ne
    eq.weight(nelec, method)
    graph = Coupling(active, ne)
    n = graph.dimension(closed-frozen, len(data["h1"])-closed-active)
    k = graph.size(0, 0)
    e, ci = data["e_cas"], data["ci"]
    reference(e, ci, k)
    nr = len(e)+extra_roots
    if extra_roots < 0 or nr > k:
        raise ValueError("Additional roots exceed the CAS space")
    xp, reason = _backend(backend, (12*nr+2)*8*n)

    def run(array):
        capacity(n, nr, available(array), max_space)
        op = StreamHamiltonian(data, array, factorized=True, sparse="auto",
                               mixed=mixed, warp_panels=mixed, fast_fp32=mixed, compact_maps=mixed,
                               workspace_bytes=workspace_bytes, verbose=verbose)
        energies, references = _augment(op.hpp, e, ci, extra_roots)
        sync(array)
        setup = perf_counter()-start
        result = davidson(op, energies, references, nelec, method, preconditioner=preconditioner,
                          max_space=max_space, verbose=verbose, mixed=mixed, **kwargs)
        return dict(backend="cpu" if array is np else "cuda", fallback=reason,
                    input_roots=len(e), extra_roots=extra_roots, setup_seconds=setup,
                    total_seconds=perf_counter()-start, **result)

    if xp is not np:
        try:
            return run(xp)
        except MemoryError as exc:
            if backend != "auto":
                raise
            reason = str(exc)
    return run(np)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("aqcc", "acpf"), default="aqcc")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("mixed", "fp64"), default="fp64")
    parser.add_argument("--preconditioner", choices=("diagonal", "schur", "feedback"),
                        default="feedback")
    parser.add_argument("--max-space", type=int, default=20)
    parser.add_argument("--maxiter", type=int, default=160)
    parser.add_argument("--tol", type=float, default=1.e-9)
    parser.add_argument("--extra-roots", type=int, default=0)
    parser.add_argument("--workspace-mib", type=int, default=512)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    with np.load(args.input, allow_pickle=False) as data:
        result = solve(data, args.method, args.backend, extra_roots=args.extra_roots,
                       mixed=args.precision == "mixed",
                       preconditioner=args.preconditioner,
                       workspace_bytes=args.workspace_mib << 20, max_space=args.max_space,
                       maxiter=args.maxiter, tol=args.tol)
    encoded = json.dumps(result, allow_nan=False, indent=2)
    with args.output.open("x") as stream:
        print(encoded, file=stream)
    print("E / Eh", result["energy_Eh"])
    print("Residuals / Eh", result["residual"])


if __name__ == "__main__":
    main()
