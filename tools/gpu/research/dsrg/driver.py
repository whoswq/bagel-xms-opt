# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a direct-CSF reference followed by energy or Cartesian response."""
from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..mrci.reference import checked_input, check_reference, export_reference
from .ao import AOFactors
from .solver import solve


def reference(path, blocks, frozen):
    data = export_reference(path, blocks, frozen, raw_ao=True)
    data["df"] = AOFactors(data.pop("mo"), data.pop("raw"), data.pop("whitener"))
    return data


def products(library, mib):
    if library is None:
        return nullcontext()
    from ..mrci.csf_gemm import Gemm
    workspace = min(1024, mib//5) << 20
    return Gemm(library, moduli=20, workspace_bytes=workspace, tune=True, quick_tune=True,
                cache_bytes=min(128, mib//20) << 20)


def measure(data, backend, s, mib, gemm, repeat):
    samples = []
    for _ in range(repeat):
        start = perf_counter()
        value = solve(data, s=s, backend=backend, max_mib=mib, gemm=gemm)
        if value["backend"] == "cuda":
            import cupy as cp
            cp.cuda.runtime.deviceSynchronize()
        elapsed = perf_counter()-start
        if samples and not np.allclose(value["heff"], initial, atol=1.e-10, rtol=0.):
            raise ArithmeticError("inconsistent repeated DSRG calculation")
        initial = value["heff"]
        samples.append(dict(seconds=elapsed, phases=value["times"], backend=value["backend"],
                            fallback=value["fallback"], residual=value["residual"]))
    return dict(value, samples=samples, cas=data["e_cas"],
                products=None if gemm is None else gemm.stats())


def measure_response(path, blocks, args):
    """One reference, one factorization, independent energy/adjoint sweeps."""
    from . import derivatives, native, response
    from .solver import _sync

    start = perf_counter()
    mol, mo, data, aux, checks = native.orbitals(path, blocks, args.nfrozen)

    def run(backend, integral):
        point = response.from_orbitals(mol, mo, data, auxbasis=aux, max_mib=args.max_mib,
                                        backend=integral)
        cp = response.prepare(point, backend=backend, max_mib=args.max_mib,
                              integral_backend=integral)
        _sync(cp.xp)
        setup = perf_counter()-start
        samples = []
        for _ in range(args.repeat):
            tick = perf_counter()
            result = derivatives.cartesian(cp, s=args.s, max_mib=args.max_mib,
                                           roots=args.gradient, pairs=args.pair,
                                           external=not args.model_only)
            info = result["info"]
            samples.append(dict(seconds=perf_counter()-tick, **info))
            if len(samples) == 1:
                initial = result["energies"]
            elif not np.allclose(result["energies"], initial, atol=1.e-10, rtol=0.):
                raise ArithmeticError("inconsistent repeated DSRG calculation")
        return dict(result, method="SA-DSRG-MRPT2c", s=args.s, cas=data["e_cas"],
                    input_and_adapter_seconds=setup, reference_checks=checks,
                    samples=samples, fallback=None)

    if args.backend == "cpu":
        return run("cpu", "cpu")
    try:
        import cupy as cp
        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("no CUDA device")
    except (ImportError, OSError, RuntimeError) as err:
        if args.backend == "cuda":
            raise
        reason = str(err)
    else:
        try:
            if args.integral_backend != "cpu":
                try:
                    return run("cuda", "cuda")
                except (ImportError, AttributeError, OSError, NotImplementedError) as err:
                    if args.integral_backend != "auto":
                        raise
                    reason = str(err)
            else:
                reason = None
            return dict(run("cuda", "cpu"), integral_fallback=reason)
        except (MemoryError, cp.cuda.memory.OutOfMemoryError) as err:
            if args.backend == "cuda":
                raise
            reason = str(err)
    return dict(run("cpu", "cpu"), fallback=reason)


def for_json(result):
    """Only masked off-diagonal NACs can be missing. Reject all other NaNs."""
    output = dict(result)
    for key in ("nac", "nac_pt1"):
        if key in output:
            x = output[key]
            if not np.array_equal(np.isnan(x), np.broadcast_to(
                    output["degenerate"][..., None, None], x.shape)):
                raise ArithmeticError("inconsistent derivative coupling mask")
            output[key] = np.where(np.isnan(x), None, x)
    return output


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="BAGEL RHF/guess/SA-CASSCF JSON")
    ap.add_argument("output", type=Path, help="new output directory")
    ap.add_argument("--driver", type=Path, required=True)
    ap.add_argument("--nfrozen", type=int, required=True)
    ap.add_argument("--scratch", type=Path, help="temporary AO buffer directory, preferably RAM-backed")
    ap.add_argument("--backend", choices=["cuda", "cpu", "auto"], default="cuda")
    ap.add_argument("--s", type=float, default=0.5)
    ap.add_argument("--repeat", type=int, default=1, help="independent solves of the same reference")
    ap.add_argument("--max-mib", type=int, default=2048)
    ap.add_argument("--ozaki-library", type=Path)
    ap.add_argument("--cartesian", action="store_true", help="analytic gradients and all root pairs")
    ap.add_argument("--gradient", type=int, action="append", metavar="I",
                    help="only requested derivatives, gradient of final state I (0-based, repeatable)")
    ap.add_argument("--pair", type=int, nargs=2, action="append", metavar=("I", "J"),
                    help="coupling for ordered final states I J (0-based, repeatable)")
    ap.add_argument("--model-only", action="store_true", help="omit external first-order NAC")
    ap.add_argument("--integral-backend", choices=["cpu", "cuda", "auto"], default="auto",
                    help="DF and DF derivative back end for --cartesian")
    args = ap.parse_args()
    if args.gradient or args.pair:
        args.cartesian = True
    if args.model_only and not args.cartesian:
        ap.error("--model-only requires a Cartesian calculation")
    if args.repeat < 1 or args.max_mib < 1 or not 0 <= args.s < np.inf:
        ap.error("invalid numerical controls")
    if args.ozaki_library and args.backend != "cuda":
        ap.error("an explicit Ozaki library requires --backend cuda")
    if args.cartesian and args.ozaki_library:
        ap.error("Cartesian response uses FP64")
    if args.integral_backend != "auto" and not args.cartesian:
        ap.error("--integral-backend requires --cartesian")
    if args.integral_backend == "cuda" and args.backend != "cuda":
        ap.error("strict CUDA integrals require --backend cuda")
    job, frozen = checked_input(Namespace(command="prepare", input=args.input, nfrozen=args.nfrozen))
    # Only storage policy changes. The research bridge reads a complete
    # raw AO block after the reference solver has released its device buffers.
    if not args.cartesian:
        job["bagel"][0]["gpu"].update(integrals=False, pipeline=False, resident_scf=False,
                                      reuse_cas_df=False, overlap_cas_df=False)
    driver = args.driver.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    logfile = args.output/"reference.log"
    inp = json.dumps(job, allow_nan=False, indent=2)
    (args.output/"input.json").write_text(inp)
    with TemporaryDirectory(dir=args.scratch) as tmp:
        stage = Path(tmp)
        (stage/"input.json").write_text(inp)
        mode = "prepare-orbitals" if args.cartesian else "prepare-npz"
        start = perf_counter()
        with logfile.open("w") as out:
            subprocess.run([driver, mode, frozen], cwd=stage, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
        check_reference(logfile.read_text())
        origin = perf_counter()
        if args.cartesian:
            r = measure_response(stage/"data.bin", job["bagel"], args)
        else:
            data = reference(stage/"data.bin", job["bagel"], args.nfrozen)
            with products(args.ozaki_library, args.max_mib) as mm:
                setup = perf_counter()-origin
                r = measure(data, args.backend, args.s, args.max_mib, mm, args.repeat)
            del data
            r.update(input_and_adapter_seconds=setup)
        r.update(reference_seconds=origin-start, reference_bytes=(stage/"data.bin").stat().st_size)
    with (args.output/"result.json").open("x") as dest:
        json.dump(for_json(r), dest, default=lambda a: a.tolist(), allow_nan=False, indent=2)
    print(r["method"], r["backend"], "E / Eh", r["energies"])
    print("DSRG seconds", [s["seconds"] for s in r["samples"]])


if __name__ == "__main__":
    main()
