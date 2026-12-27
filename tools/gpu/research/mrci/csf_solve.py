# SPDX-License-Identifier: GPL-3.0-or-later
"""Multiroot block Davidson for spin-adapted, uncontracted singlet MR-CISD."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from .csf_graph import Coupling


def host(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def sync(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def available(xp):
    """Available bytes after the reference actions have exercised H's scratch."""
    if xp is not np:
        # Deliberately leave cached device allocations reserved for subsequent
        # calls to H. Also honor an explicit CuPy pool limit.
        free = xp.cuda.runtime.memGetInfo()[0]
        pool = xp.get_default_memory_pool()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.total_bytes())
        return max(0, free)
    free = os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1])*1024
        root = Path("/sys/fs/cgroup")
        name = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                    if line.startswith("0::"))
        group = (root/name.lstrip("/")).resolve()
        for path in (group, *group.parents):
            if path != root and root not in path.parents:
                break
            limit = (path/"memory.max").read_text().strip()
            if limit != "max":
                free = min(free, int(limit)-int((path/"memory.current").read_text()))
    except (OSError, StopIteration, ValueError):
        pass
    return max(0, free)


def capacity(n, roots, free, requested):
    """Budget V and HV plus Ritz vectors, corrections and QR workspace."""
    limit = int(0.8*free)
    width = min(requested, n, (limit//(8*n)-8*roots-2)//2)
    needed = min(n, 2*roots)
    if width < needed:
        raise MemoryError(f"Need at least {needed} Davidson columns for {n} CSFs, "
                          f"requested {requested}, {max(0, width)} fit in {free} free bytes")
    return int(width)


def reference(e, ci, cas):
    e, ci = np.asarray(e), np.asarray(ci)
    if (e.ndim != 1 or not 1 <= len(e) <= cas or ci.shape != (cas, len(e)) or
            not np.isrealobj(e) or not np.isrealobj(ci) or
            not np.isfinite(e).all() or not np.isfinite(ci).all()):
        raise ValueError("Expected finite real e_cas and ci with shape (number of CAS CSFs, roots)")
    e = np.asarray(e, dtype=np.float64)
    c = np.ascontiguousarray(ci.T, dtype=np.float64)
    if np.any(np.diff(e) < -1.e-9) or np.max(abs(c@c.T-np.eye(len(e)))) > 1.e-9:
        raise ValueError("Expected orthonormal CAS CSF columns in energy order")
    return e, c


def orthogonal(xp, trial, basis):
    """Twice project and normalize, dropping dependent correction columns."""
    for _ in range(2):
        trial -= (trial@basis.T)@basis
        gram = host(trial@trial.T)
        lam, u = np.linalg.eigh((gram+gram.T)*0.5)
        keep = lam > max(1.e-30, lam[-1]*1.e-13)
        if not np.any(keep):
            raise ArithmeticError("No independent Davidson correction directions remain")
        trial = xp.asarray((u[:, keep]/np.sqrt(lam[keep])).T)@trial
    return trial


def decomposition(sectors, source, x, overlap, reference_e, energy, tol, host_kernels=None):
    """Project the physical Schrödinger equation onto each matched CAS group.

    Source rows index the CAS bras, overlap rows index the final CI kets.
    A degenerate group is contracted as a whole, invariant to its CAS frame.
    """
    parts = {f"{h}h{p}p": (host(source[:, part]@x[:, part].T) if host_kernels is None
                             else host_kernels.sector_overlap(source, x, part))
             for (h, p), part in sectors.items() if h+p}
    result = []
    for i, row in enumerate(overlap):
        target = reference_e[np.argmax(abs(row))]
        group = np.flatnonzero(abs(reference_e-target) <= 1.e-9)
        w = row[group]
        den = float(w@w)
        if den < 0.5:
            result.append(None)
            continue
        ref = float((w*w)@reference_e[group]/den)
        values = {key: float(w@block[group, i]/den) for key, block in parts.items()}
        error = float(abs(ref+sum(values.values())-energy[i]))
        if not error <= 2*tol+1.e-10:
            raise ArithmeticError(f"Root {i} sector sum differs from the physical energy by {error} Eh")
        result.append(dict(reference=group.tolist(), weight=den, reference_Eh=ref,
                           sectors_Eh=values, closure_Eh=error))
    return result


def davidson(op, e, ci, max_space=72, tol=1.e-9, maxiter=100, verbose=True, dyall=None):
    """Solve in the CSF space. The Hamiltonian and reference use total energies."""
    if not 0 < tol < 1 or max_space < 1 or maxiter < 1:
        raise ValueError("Invalid solver parameters")
    xp, n, k = op.xp, op.dim, op.cas
    e, c = reference(e, ci, k)
    nr = len(e)
    if (op.diag.shape != (n,) or op.diag.dtype != np.float64 or
            not bool(xp.isfinite(op.diag).all())):
        raise ValueError("Expected a finite FP64 diagonal over the CSF space")
    start = time.perf_counter()
    # Subtract a common energy only inside the projected eigenproblem. The
    # true residual below uses a fresh, unshifted application of H.
    shift = e[0]
    source = xp.empty((nr, n), dtype=np.float64)
    seed = xp.zeros(n, dtype=np.float64)
    sync(xp)
    t = time.perf_counter()
    for i in range(nr):
        seed[:k] = xp.asarray(c[i])
        source[i] = op.apply(seed)
        source[i, :k] -= shift*seed[:k]
    del seed
    sync(xp)
    action_seconds = time.perf_counter()-t
    cas_error = np.linalg.norm(host(source[:, :k])-(e-shift)[:, None]*c, axis=1)
    if not np.all(cas_error < 1.e-8):
        raise ValueError(f"CAS residuals {cas_error} disagree with the supplied CSF reference")
    gram = host(source[:, k:]@source[:, k:].T)
    if not np.isfinite(gram).all():
        raise ArithmeticError("Nonfinite CAS source Gram matrix")
    free = available(xp)
    cap = capacity(n, nr, free, max_space)
    if verbose:
        print("plan", xp.__name__, "CSFs", n, "free_bytes", free, "space", cap, flush=True)
    basis = xp.empty((cap, n), dtype=np.float64)
    sigma = xp.empty_like(basis)
    proj = np.zeros((cap, cap))
    basis[:nr] = 0.
    basis[:nr, :k] = xp.asarray(c)
    sigma[:nr] = source
    rows, end, columns = 0, nr, nr
    restarts = 0
    largest_asym = 0.
    for step in range(1, maxiter+1):
        left = host(sigma[rows:end]@basis[:end].T)
        right = host(basis[rows:end]@sigma[:end].T)
        asym = float(np.max(abs(left-right)))
        if not asym <= 1.e-9:
            raise ArithmeticError(f"Non-Hermitian projected Hamiltonian, asymmetry {asym}")
        largest_asym = max(largest_asym, asym)
        proj[rows:end, :end] = 0.5*(left+right)
        proj[:end, rows:end] = proj[rows:end, :end].T
        w, vec = np.linalg.eigh(proj[:end, :end])
        w = w[:nr]
        rot = xp.asarray(vec[:, :nr].T)
        x = rot@basis[:end]
        y = rot@sigma[:end]
        res = y-xp.asarray(w[:, None])*x
        err = host(xp.linalg.norm(res, axis=1))
        if not np.isfinite(err).all():
            raise ArithmeticError("Nonfinite CSF residuals")
        if verbose:
            print("ITER", step, "width", end, "seconds", round(time.perf_counter()-start, 3),
                  "E", (w+shift).tolist(), "norm", err.tolist(), flush=True)
        active = np.flatnonzero(err > tol)
        if not len(active):
            break
        if step == maxiter:
            raise ArithmeticError(f"Unconverged after {step} iterations, last residuals {err}")
        if end+len(active) > cap:
            basis[:nr], sigma[:nr] = x, y
            proj[:nr, :nr] = np.diag(w)
            rows = nr
            restarts += 1
        else:
            rows = end
        del x, y
        trial = res[xp.asarray(active)]
        del res
        trial /= xp.minimum(xp.asarray(w[active, None]+shift)-op.diag[None, :], -0.07)
        trial = orthogonal(xp, trial, basis[:rows])
        end = rows+len(trial)
        if end > cap:
            raise ArithmeticError("Davidson expansion exceeds the CSF space")
        basis[rows:end] = trial
        del trial
        sync(xp)
        t = time.perf_counter()
        for i in range(rows, end):
            sigma[i] = op.apply(basis[i])
            sigma[i] -= shift*basis[i]
        sync(xp)
        action_seconds += time.perf_counter()-t
        columns += end-rows
    elapsed = time.perf_counter()-start
    del basis, sigma, res, y
    energies = np.empty(nr)
    direct = np.empty(nr)
    for i in range(nr):
        hx = op.apply(x[i])
        energies[i] = float((x[i]@hx)/(x[i]@x[i]))
        direct[i] = float(xp.linalg.norm(hx-energies[i]*x[i]))
        del hx
    ortho = float(np.max(abs(host(x@x.T)-np.eye(nr))))
    if not (np.all(direct <= tol) and ortho < 1.e-9):
        raise ArithmeticError(f"Final physical residuals {direct}, orthogonality {ortho}")
    cas = host(x[:, :k])
    overlap = cas@c.T
    correlation = decomposition(op.sectors, source, x, overlap, e, energies, tol)
    result = dict(csfs=n, spin_adapted=True, s2_norm=None, sector_pairs=len(op.sectors),
                space=cap, free_bytes=free, correlation=correlation, solver_seconds=elapsed,
                action_seconds=action_seconds, sigma_batches=step+1, sigma_vectors=columns+nr,
                validation_seconds=time.perf_counter()-start-elapsed, iterations=step,
                restarts=restarts, max_asym=largest_asym, orthogonality=ortho,
                cas_residual=cas_error.tolist(), source_gram=gram.tolist(),
                energy_Eh=energies.tolist(), gap_eV=((energies-energies[0])*27.211386245988).tolist(),
                residual=direct.tolist(), overlap=overlap.tolist(), cas_weight=np.sum(cas*cas, axis=1).tolist(),
                cas_coefficients=cas.tolist())
    if dyall is not None:
        from .csf_dyall import resolve
        tick = time.perf_counter()
        result["dyall"] = resolve(op, dyall, c, source, x, result, tol)
        result["dyall_seconds"] = time.perf_counter()-tick
    return result


def solve(data, backend="auto", max_space=72, tol=1.e-9, maxiter=100, verbose=True,
          check_dyall=False):
    from .csf import Hamiltonian

    if backend not in ("cpu", "cuda", "auto"):
        raise ValueError("Invalid backend")
    start = time.perf_counter()
    xp, reason = np, None
    if backend != "cpu":
        try:
            import cupy as cp
        except ImportError:
            if backend == "cuda":
                raise
            reason = "no_cupy"
        else:
            try:
                cp.cuda.runtime.memGetInfo()
                xp = cp
            except cp.cuda.runtime.CUDARuntimeError as exc:
                if backend == "cuda":
                    raise
                reason = str(exc)
    args = [int(data[key]) for key in ("nclosed", "nfrozen", "nact", "nelec_active")]
    closed, frozen, active, ne = args
    h1, e, ci = data["h1"], data["e_cas"], data["ci"]
    graph = Coupling(active, ne)
    reference(e, ci, graph.size(0, 0))
    dim = graph.dimension(closed-frozen, len(h1)-closed-active)
    # Reject an impossible resident calculation before building any blocks.
    # The post-warmup plan below accounts for the actual memory left by H.
    try:
        capacity(dim, len(e), available(xp), max_space)
    except MemoryError as exc:
        if backend != "auto" or xp is np:
            raise
        xp, reason = np, str(exc)
        capacity(dim, len(e), available(xp), max_space)
    op = Hamiltonian(h1, data["df"], float(data["enuc"]), *args, xp=xp)
    if op.dim != dim:
        raise ArithmeticError(f"Expected {dim} singlet CSFs, got {op.dim}")
    sync(xp)
    setup = time.perf_counter()-start
    result = davidson(op, e, ci, max_space, tol, maxiter, verbose, data if check_dyall else None)
    return dict(backend="cpu" if xp is np else "cuda", fallback=reason,
                setup_seconds=setup, total_seconds=time.perf_counter()-start,
                tolerance=tol, cas_energy_Eh=e.tolist(), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-space", type=int, default=72)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1.e-9)
    parser.add_argument("--check-dyall", action="store_true",
                        help="Resolve CI minus uncontracted Dyall PT2 for semicanonical external orbitals")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    with np.load(args.input, allow_pickle=False) as data:
        result = solve(data, args.backend, args.max_space, args.tol, args.maxiter,
                       check_dyall=args.check_dyall)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Validated", result["gap_eV"], result["total_seconds"])


if __name__ == "__main__":
    main()
