# SPDX-License-Identifier: GPL-3.0-or-later
"""Uncontracted singlet MR-CISD and Davidson +Q with host-resident history."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import resource
import time

import numpy as np

from .csf_graph import Coupling
from .csf_offload import _plan, davidson
from .csf_solve import available, reference, sync
from .csf_stream import StreamHamiltonian


def _backend(backend, size):
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("Unknown CSF backend")
    if backend == "cpu":
        return np, None
    try:
        import cupy as cp
    except ImportError:
        if backend == "cuda":
            raise
        return np, "no_cupy"
    try:
        if available(cp) < size:
            raise MemoryError(f"Need at least {size} device bytes just for CSF vectors")
    except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
        if backend == "cuda":
            raise
        return np, str(exc)
    return cp, None


def _augment(hpp, e, ci, extra):
    """Add low CAS eigenvectors in the orthogonal complement on fixed orbitals."""
    if not extra:
        return e, ci
    q = np.linalg.qr(ci, mode="complete")[0][:, len(e):]
    w, u = np.linalg.eigh(q.T @ hpp @ q)
    return np.r_[e, w[:extra]], np.column_stack((ci, q@u[:, :extra]))


def solve(data, backend="auto", max_space=20, tol=1.e-9, maxiter=160, *,
          mixed=False, compact=True, sparse=False, workspace_bytes=2 << 30,
          dense_bytes=None, chunk_bytes=16 << 20, host_bytes=None,
          source_policy="auto", progress=None, verbose=True, host_kernels="auto",
          keep_previous=False, follow=False, extra_roots=0, history="fp64",
          factorized=False, compact_maps=False, coarse_lock=False, ozaki_library=None,
          warp_panels=False, preconditioner="diagonal", tune_gemm=False, cache_bytes=0,
          check_ozaki20=False, resident_refine=False, fast_fp32=False, resident_coarse=False,
          quick_tune=False):
    """Run the complete CSF space. No symmetry labels or orbital filters are read.

    The host budget applies to the history, its staging area and the solver
    scratch after constructing the operator and its diagonal.
    """
    start = time.perf_counter()
    c, f, a, ne = (int(data[k]) for k in ("nclosed", "nfrozen", "nact", "nelec_active"))
    v = len(data["h1"])-c-a
    graph = Coupling(a, ne)
    n = graph.dimension(c-f, v)
    e, ci = data["e_cas"], data["ci"]
    reference(e, ci, graph.size(0, 0))
    targets = len(e)
    if extra_roots < 0 or extra_roots+targets > graph.size(0, 0):
        raise ValueError("Additional roots exceed the remaining CAS space")
    if not mixed and (history == "hv32" or coarse_lock or ozaki_library):
        raise ValueError("Compressed history, coarse locking and Ozaki refresh require mixed=True")
    if (tune_gemm or cache_bytes or check_ozaki20) and not ozaki_library:
        raise ValueError("Tuning, caching or a 20-modulus check requires an Ozaki library")
    if quick_tune and not tune_gemm:
        raise ValueError("Quick tuning requires --tune-gemm")
    if resident_coarse and not resident_refine:
        raise ValueError("Resident coarse search requires --resident-refine")
    if fast_fp32 and not (mixed and warp_panels):
        raise ValueError("Fast FP32 requires mixed actions and warp panels")
    if resident_refine and not (mixed and compact):
        raise ValueError("Resident refinement requires compact mixed actions")
    if cache_bytes < 0:
        raise ValueError("Negative cache budget")
    xp, reason = _backend(backend, (24 if mixed else 16)*n)
    free = available(np)-8*n
    if host_bytes is not None:
        free = min(free, host_bytes)
    # Reject impossible histories before building the MO and GUGA factors.
    if preconditioner == "feedback":
        free -= (8 if xp is not np else 16)*n
    _plan(n, targets+extra_roots, max_space, free, chunk_bytes, False, xp is not np, xp is np, source_policy,
          mixed and compact and xp is not np, history)

    def make_operator(array):
        host = None
        if (array is np and factorized and
                (host_kernels == "openmp" or (host_kernels == "auto" and n >= 1 << 20))):
            from .csf_host import load
            host = load()
        return StreamHamiltonian(data, array, mixed=mixed, sparse=sparse, verbose=verbose,
                                 workspace_bytes=workspace_bytes, dense_bytes=dense_bytes,
                                 factorized=factorized, compact_maps=compact_maps, host=host,
                                 warp_panels=warp_panels, fast_fp32=fast_fp32)

    op = None
    try:
        op = make_operator(xp)
    except MemoryError as exc:
        if backend != "auto" or xp is np:
            raise
        reason = str(exc)
        xp = np
    if op is None:
        op = make_operator(xp)
    if ozaki_library and xp is not np:
        from .csf_gemm import Gemm
        tuning = dict(tune=tune_gemm, cache_bytes=cache_bytes, quick_tune=quick_tune)
        op.refresh_gemm = Gemm(ozaki_library, **tuning)
        if check_ozaki20:
            # Independent route, snapshot and shape validation. Never used
            # for a fallback after a failed physical residual or for +Q sources.
            op.check_gemm = Gemm(ozaki_library, moduli=20, **tuning)
    e, ci = _augment(op.hpp, e, ci, extra_roots)
    sync(xp)
    setup = time.perf_counter()-start
    pool = None if xp is np else xp.get_default_memory_pool()
    prepared = None if pool is None else pool.used_bytes()
    result = davidson(op, e, ci, max_space, tol, maxiter, verbose, progress=progress,
                      source_policy=source_policy, host_bytes=host_bytes, chunk_bytes=chunk_bytes,
                      mixed=mixed, compact=compact, host_kernels=host_kernels, keep_previous=keep_previous,
                      follow=follow, history=history, coarse_lock=coarse_lock, preconditioner=preconditioner,
                      resident_refine=resident_refine, resident_coarse=resident_coarse)
    sync(xp)
    return dict(backend="cpu" if xp is np else "cuda", fallback=reason,
                cas_energy_Eh=e.tolist(), input_roots=targets, extra_roots=extra_roots,
                tolerance=tol, ncorrelated_closed=c-f, nvirtual=v,
                nactive=a, active_electrons=ne, cas_dimension=op.cas, frozen=f, point_group=False,
                workspace_bytes=op.workspace, gpu_pool_used_setup_bytes=prepared,
                factorized=bool(factorized), compact_maps=bool(compact_maps),
                sparse_transitions=op.sparse_transitions,
                warp_panels=bool(warp_panels and xp is not np),
                fast_fp32=op.fast_fp32,
                refresh_gemm=None if op.refresh_gemm is None else op.refresh_gemm.stats(),
                check_gemm=None if op.check_gemm is None else op.check_gemm.stats(),
                scratch_pool_bytes=0 if op.scratch_pool is None else op.scratch_pool.total_bytes(),
                gpu_pool_reserved_end_bytes=None if pool is None else pool.total_bytes(),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                setup_seconds=setup, total_seconds=time.perf_counter()-start, **result)


def _arguments(argv, optimized):
    """The package entry and the low-level tuning CLI use the same solver."""
    parser = argparse.ArgumentParser(prog="python -m " + __package__ if optimized else None, description=__doc__)
    parser.add_argument("input", type=Path, help="Singlet CAS reference (.npz)")
    parser.add_argument("output", type=Path, help="New JSON file for MR-CISD and +Q energies")
    parser.add_argument("--backend", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--max-space", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1.e-9)
    parser.add_argument("--maxiter", type=int, default=160)
    parser.add_argument("--follow", action="store_true",
                        help="Select Ritz roots by their overlaps with the requested CAS subspaces")
    parser.add_argument("--extra-roots", type=int, default=0,
                        help="Include low CAS roots outside the input span on the same fixed orbitals")
    parser.add_argument("--ozaki-library", type=Path,
                        help="Optional CUDA GEMM adapter for mixed precision")
    parser.add_argument("--host-kernels", choices=("auto", "numpy", "openmp"), default="auto")
    parser.add_argument("--workspace-mib", type=int, default=512 if optimized else 2048, help="Target orbital tile scratch")
    parser.add_argument("--dense-mib", type=int, help="Limit per dense map, in FP64 MiB")
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--host-mib", type=int, help="Limit available host bytes for the solver in MiB")
    parser.add_argument("--progress", type=Path, help="Optional new JSONL file with cumulative counters")
    if optimized:
        parser.add_argument("--precision", choices=("mixed", "fp64"), default="mixed",
                            help="Use projected FP32 corrections or an all-FP64 search")
    else:
        parser.add_argument("--mixed", action="store_true",
                            help="Permit FP32 corrections with FP64 Ritz refresh and final verification")
        parser.add_argument("--keep-previous", action="store_true",
                            help="Retain independent directions from the preceding Ritz block on restart")
        parser.add_argument("--wide-transfer", action="store_true", help="Use FP64 for all vector transfers")
        parser.add_argument("--sparse", action="store_true", help="Use CSR for large sparse spin projections")
        parser.add_argument("--history", choices=("fp64", "hv32"), default="fp64",
                            help="Compress shifted correction images only (hv32 requires --mixed)")
        parser.add_argument("--coarse-lock", action="store_true",
                            help="Temporarily skip proposals for roots below the coarse threshold")
        parser.add_argument("--factorized", action="store_true",
                            help="Factor large hole maps and permit sparse exchange projections with --sparse")
        parser.add_argument("--compact-maps", action="store_true",
                            help="Recast large maps locally and pool short-lived CUDA panels separately")
        parser.add_argument("--preconditioner", choices=("diagonal", "cas", "schur", "host-schur", "feedback"),
                            default="diagonal", help="Optional full CAS block or Schur Davidson preconditioner")
        parser.add_argument("--fast-fp32", action="store_true",
                            help="Use column panels for compatible FP32 products with --mixed --warp-panels")
        parser.add_argument("--resident-refine", action="store_true",
                            help="Try projected short-recurrence corrections after a mixed Ritz refresh")
        parser.add_argument("--resident-coarse", action="store_true",
                            help="Limit coarse history and try a projected correction before the Ritz refresh")
        parser.add_argument("--quick-tune", action="store_true",
                            help="Reduce GEMM timing probes while retaining shape checks with --tune-gemm")
        parser.add_argument("--check-ozaki20", action="store_true",
                            help="Use a fresh 20-modulus route for final direct checks in mixed refinement")
        parser.add_argument("--tune-gemm", action="store_true",
                            help="Probe short GEMM panels for Ozaki refreshes")
        parser.add_argument("--cache-mib", type=int, default=0,
                            help="Additional memory budget for reused Ozaki operands in MiB")
        parser.add_argument("--warp-panels", action="store_true",
                            help="Use warp-cooperative spin transforms and pair transfers on CUDA")
        parser.add_argument("--source-policy", choices=("auto", "keep", "recompute"), default="auto")
    args = parser.parse_args(argv)
    if args.output.exists() or args.progress == args.output:
        parser.error("Choose a new, distinct output path")
    if optimized:
        if args.precision == "fp64" and args.ozaki_library:
            parser.error("--ozaki-library requires --precision mixed")
        mixed = args.precision == "mixed"
        ozaki = args.ozaki_library is not None
        # These controls affect storage and arithmetic only. Root selection,
        # frozen orbitals, convergence criteria and iteration limits are inputs.
        opts = dict(mixed=mixed, compact=True, sparse="auto", factorized=True,
                    compact_maps=True, warp_panels=True, fast_fp32=mixed,
                    history="hv32" if mixed else "fp64", coarse_lock=mixed,
                    preconditioner="host-schur", source_policy="recompute", keep_previous=True,
                    resident_coarse=mixed, resident_refine=mixed, tune_gemm=ozaki,
                    quick_tune=ozaki, check_ozaki20=ozaki, cache_bytes=(128 << 20) if ozaki else 0)
    else:
        opts = dict(mixed=args.mixed, compact=not args.wide_transfer, sparse="auto" if args.sparse else False,
                    source_policy=args.source_policy,
                    keep_previous=args.keep_previous, history=args.history, factorized=args.factorized,
                    compact_maps=args.compact_maps, coarse_lock=args.coarse_lock, warp_panels=args.warp_panels,
                    preconditioner=args.preconditioner, tune_gemm=args.tune_gemm, cache_bytes=args.cache_mib << 20,
                    resident_coarse=args.resident_coarse, quick_tune=args.quick_tune,
                    check_ozaki20=args.check_ozaki20, resident_refine=args.resident_refine, fast_fp32=args.fast_fp32)
    opts.update(backend=args.backend, max_space=args.max_space, tol=args.tol, maxiter=args.maxiter,
                follow=args.follow, extra_roots=args.extra_roots, host_kernels=args.host_kernels,
                workspace_bytes=args.workspace_mib << 20, ozaki_library=args.ozaki_library,
                chunk_bytes=args.chunk_mib << 20, dense_bytes=None if args.dense_mib is None else args.dense_mib << 20,
                host_bytes=None if args.host_mib is None else args.host_mib << 20)
    return args, opts


def main(argv=None, *, optimized=False):
    args, opts = _arguments(argv, optimized)
    ctx = nullcontext() if args.progress is None else args.progress.open("x")
    with ctx as log, np.load(args.input, allow_pickle=False) as data:
        def emit(record):
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
        result = solve(data, progress=None if log is None else emit, **opts)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as out:
        print(encoded, file=out)
    print("MR-CISD / Eh", result["energy_Eh"])
    print("MR-CISD +Q / Eh", result["plus_q_Eh"])
    print("Verified residuals / Eh", result["residual"])


if __name__ == "__main__":
    main()
