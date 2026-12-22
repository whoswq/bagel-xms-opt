"""Generate standard XMS E+F(S1)+full NAC(0,1) inputs from the experiment root."""
import argparse
import json
from pathlib import Path

import efn
from efn import PAIRED, settings

HERE = Path(__file__).resolve().parent
bench = efn.load(HERE.parent / "bench.py")
PIPELINES = ("baseline", "rdm", "modules", "chain", "reuse")


def job(name, mode, tables, refs=None, *, pipeline="baseline"):
    settings.require(name in PAIRED, "Expected a standard CPU/GPU pair")
    settings.require(pipeline in PIPELINES, "Unknown pipeline")
    settings.require(refs is None or pipeline not in ("chain", "reuse"), "GPU RHF requires a fresh reference")
    reference = settings.job(name, False, tables)["bagel"]
    guess = reference[2]
    settings.require((guess["nelec"], guess["nact"]) != (16, 16), "Excluded CAS(16,16)")
    # run.sh starts each job in ROOT/results/key.repeat.
    data = efn.job(name, mode, Path("../..") / tables, compensated_df=True, resident=True,
                   pt=bench.job({})["bagel"][-1])
    settings.require(data["bagel"][:3] == reference[:3], f"{name}: different reference")
    call = data["bagel"][-1]
    method = call["method"][0]
    if mode != "cpu" and pipeline == "rdm":
        method["smith_opt"]["gpu_rdm"] = True
    elif mode != "cpu" and pipeline != "baseline":
        method["smith_opt"].update(gpu_df=True, gpu_rdm=True)
        if refs is None:
            method["casscf_opt"]["gpu"].update(enabled=True, device=0, profile=True)
        if pipeline in ("chain", "reuse"):
            data["bagel"][:3] = settings.job(name, True, tables)["bagel"][:3]
        if pipeline == "reuse":
            method["smith_opt"]["reuse_df"] = True
    if refs is not None:
        folder = refs / name
        expected = settings.template(name, False)
        expected["bagel"].append(dict(title="save_ref", file="ref"))
        settings.require(json.loads((folder / "prepare.json").read_text()) == expected,
                         f"{name}: different preparation input")
        log = (folder / "prepare.log").read_text(errors="replace")
        settings.require("SCF iteration converged." in log and "Second-order optimization converged." in log
                         and not any(s in log for s in ("ERROR:", "EXCEPTION", "Convergence not reached")),
                         f"{name}: failed reference")
        archive = folder / "ref.archive"
        settings.require(archive.is_file() and archive.stat().st_size, f"{name}: missing or empty archive")
        method["algorithm"] = "noopt"
        method["smith_opt"]["rma_scratch"] = dict(dir=".")
        data["bagel"] = [dict(title="load_ref", file=str(Path("../..") / folder / "ref")), call]
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tables", type=Path, default=Path("tables"))
    parser.add_argument("--refs", type=Path, help="existing standard reference directory")
    parser.add_argument("--pipeline", choices=PIPELINES, default="baseline",
                        help="rdm adds GPU RDM only. modules enables GPU DF, RDM and fresh CASSCF. chain adds GPU RHF. "
                             "reuse also passes CASSCF DF data to SMITH")
    parser.add_argument("--cases", nargs="+", choices=PAIRED, default=PAIRED)
    parser.add_argument("--modes", nargs="+", choices=efn.MODES, default=("cpu", "auto"))
    args = parser.parse_args(argv)
    if args.refs is not None and args.pipeline in ("chain", "reuse"):
        parser.error(f"--pipeline {args.pipeline} requires fresh RHF without --refs")
    jobs = {f"{name}-xms-{mode}.json": job(name, mode, args.tables, args.refs, pipeline=args.pipeline)
            for name in args.cases for mode in args.modes}
    args.out.mkdir()
    for filename, data in jobs.items():
        settings.write(args.out / filename, data)


if __name__ == "__main__":
    from tools.gpu.bench.compat import forward
    forward('xms-caspt2', derivatives=True)
    main()
