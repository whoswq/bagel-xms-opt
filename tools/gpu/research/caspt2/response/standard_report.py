"""Audit one CPU/auto pair per standard case from the experiment root.

Energy and gap maxima cover all available final spectra. Fixed references
exclude RHF and macro steps. Wall times are for sample 1 only.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import struct

import efn
import standard

CASES = standard.settings.CASES
COLUMNS = """
case directory reference threads passed reason accuracy
max_energy_Eh max_gap_Eh max_gradient max_coupling phase vectors failed abs_fallback
macros_cpu_gpu
pt_steps_cpu_gpu max_pt_residual max_z_residual response_calls gpu_states gpu_lambda lambda_skipped z_host cpu_s gpu_s
""".split()
INVALID = (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, struct.error)


def metrics(row, cpu, gpu, pair):
    energy = pair["energy"]
    row["accuracy"] = pair["accuracy"]
    states = ["states", "cas_states"]
    if row["reference"] in ("full", "split"):
        states.append("rhf")
        row.update(macros_cpu_gpu=f'{cpu["macros"]}/{gpu["macros"]}')
    row["max_energy_Eh"] = max(x for k in states for x in energy[k]["errors_Eh"])
    row["max_gap_Eh"] = max(x for k in ("gaps", "cas_gaps") for x in energy[k]["errors_Eh"])
    row["max_gradient"], row["max_coupling"] = pair["max_by_vector"]
    row["vectors"], row["failed"], row["abs_fallback"] = pair["vector_counts"]
    row["phase"] = pair["phase"]
    row["pt_steps_cpu_gpu"] = "/".join(str(sum(p["iters"] for p in r["pt"])) for r in (cpu, gpu))
    row["max_pt_residual"] = max(p["residual"] for r in (cpu, gpu) for p in r["pt"])
    row["max_z_residual"] = max(z["orbital_rms"] + z["scaled_ci_rms"] for r in (cpu, gpu)
                                for z in r["z_stops"] + r["native_host_checks"] + r["native_recycle_checks"])


def audit(name, folder, tables, refs, pipeline="baseline", split=False):
    row = dict(case=name, directory=folder.name)
    errors, samples = [], {}
    if not folder.is_dir():
        return dict(row, passed=0, reason="missing directory")
    try:
        env = (folder / "environment").read_text().splitlines()[0]
        match = re.fullmatch(r"threads=(\d+) repeat=1", env)
        if not match:
            raise ValueError("expected threads and repeat=1")
        row["threads"] = int(match[1])
        if row["threads"] != CASES[name].threads:
            errors.append(f"expected {CASES[name].threads} threads")
    except INVALID as exc:
        errors.append(f"environment {exc}")
    for mode in ("cpu", "auto"):
        path = folder / f"{name}-xms-{mode}.1"
        try:
            data = json.loads((path / "input.json").read_text())
            fixed = data["bagel"][0]["title"] == "load_ref"
            route = "modules" if fixed and pipeline in ("chain", "reuse") else pipeline
            if data != standard.job(name, mode, tables, refs if fixed else None, pipeline=route):
                raise ValueError("nonstandard input")
            if fixed and (path / data["bagel"][0]["file"]).resolve() != (refs/name/"ref").resolve():
                raise ValueError("different reference archive")
            if split and fixed != (mode == "cpu"):
                raise ValueError("expected prepared CPU and fresh GPU")
            row["reference"] = "split" if split else ("fixed" if fixed else "full")
            result = efn.parse(path, include_preparation=split and fixed)
            json.dumps(result, allow_nan=False)
            samples[mode] = result
            errors.extend(f"{mode} {msg}" for msg in result["errors"])
            if result["thread_counts"] != [str(CASES[name].threads)]:
                errors.append(f"{mode} wrong or missing runtime thread count")
            target = data["bagel"][-1]["method"][0]["zthresh"]
            if len(result["native_recycle_checks"]) < sum(z["threshold"] < target for z in result["z_stops"]):
                errors.append(f"{mode} missing recycled Z residual")
            if not result["reference"]:
                errors.append(f"{mode} missing CAS_REFERENCE")
            if result["lambda_calls"] is None and not (result["lambda_states"] or result["lambda_skips"]):
                errors.append(f"{mode} missing per-state lambda diagnostics")
            row["cpu_s" if mode == "cpu" else "gpu_s"] = round(result["wall_s"], 6)
            if mode == "auto":
                cov = result["resident_coverage"]
                roots = data["bagel"][-1]["method"][0]["nstate"]
                row.update(response_calls=sum(stage["calls"] for stage in result["device"]),
                           gpu_states=f'{len(cov["amplitude_states"])}/{roots}',
                           gpu_lambda=f'{len(cov["lambda_accepted"])}/{2*roots}',
                           lambda_skipped=cov["lambda_skipped"] or 0,
                           z_host=len(result["native_host_checks"]))
        except OSError as exc:
            errors.append(f"{mode} {Path(exc.filename).name if exc.filename else 'file'} unavailable")
        except INVALID as exc:
            errors.append(f"{mode} {exc}")
    if len(samples) == 2:
        cpu, gpu = samples["cpu"], samples["auto"]
        try:
            pair = efn.compare(cpu, gpu)
            errors.extend(msg for msg in pair["failed"] if msg not in cpu["errors"] + gpu["errors"])
            if "energy" in pair and cpu["reference"] and gpu["reference"]:
                metrics(row, cpu, gpu, pair)
        except INVALID as exc:
            errors.append(f"comparison {exc}")
    return dict(row, passed=int(not errors), reason=" | ".join(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("overrides", nargs="*", metavar="CASE=DIRECTORY")
    parser.add_argument("--tables", type=Path, default=Path("tables"))
    parser.add_argument("--refs", type=Path, default=Path("standard_refs"))
    parser.add_argument("--pipeline", choices=standard.PIPELINES, default="baseline",
                        help="expected pipeline. Fixed references use modules for chain and reuse")
    parser.add_argument("--cpu-archive", nargs="+", choices=standard.PAIRED, default=(),
                        help="compare a separate CPU preparation and restart to fresh GPU. Clocks differ in scope")
    parser.add_argument("--cases", nargs="+", choices=standard.PAIRED, default=standard.PAIRED,
                        help="only audit these cases (others are marked out of scope)")
    args = parser.parse_args(argv)
    folders = {name: Path(f"standard_{name}") for name in CASES}
    for item in args.overrides:
        name, _, folder = item.partition("=")
        if name not in args.cases or not folder or Path(folder).name != folder or folder == "..":
            parser.error(f"expected standard CASE=DIRECTORY under experiment root, got {item}")
        folders[name] = Path(folder)
    rows = [audit(name, folder, args.tables, args.refs, args.pipeline, name in args.cpu_archive) if name in args.cases
            else dict(case=name, reason="GPU-only CASSCF" if CASES[name].gpu_only else "out of scope")
            for name, folder in folders.items()]
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return int(any(row.get("passed") == 0 for row in rows))


if __name__ == "__main__":
    from tools.gpu.bench.compat import forward
    forward('xms-caspt2', derivatives=True)
    raise SystemExit(main())
