"""Audit the three TPE DF-RHF experiments from local records, with optional raw logs."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trials(white, metric, native):
    """Only RHF results. Paths are relative to the five archived job directories."""
    yield "cpu", 0, "run", "input", white["historical_conventional_cpu"]
    for key, row in white["previous_pair"].items():
        yield key, 1, "fix/" + key, "fix/" + key, row
    yield "compensated", 2, "cpu", "cpu", white["compensated_cpu"]
    for key, row in zip(("gpu", "gpu2", "gpu3"), white["gpu_runs"], strict=True):
        yield key, 2, key, key, row
    yield "spectral", 3, "cpu/spectral", "cpu/spectral", metric["spectral_compensated_cpu"]
    for key, row in metric["runs"].items():
        yield key, 3, "measured/" + key, "measured/" + key, row
    for group in ("injection_diagnostics", "unrefined_diagnostics_3cores"):
        for key, row in metric[group].items():
            yield key, 3, key, None, row
    for row in native["gpu_runs"]:
        key = Path(row["log"]).stem
        yield key, 4, key, "native", row


def extract(dirs, records, native, metric):
    """Recover the original eight-decimal trajectories and full-precision probes."""
    source = json.loads((HERE.parent / "casscf/energy_suite.json").read_text())["ta"]["input"]
    mol, hf = source[:2]
    mol.pop("gpu")
    paths = {}
    for name, root, stem, input_stem, row in records:
        path = dirs[root] / (stem + ".log")
        require(sha(path) == row["log_sha256"], f"Log digest mismatch at {path}")
        if input_stem:
            inp = dirs[root] / (input_stem + ".json")
            require(
                sha(inp) == row.get("input_sha256", native["gpu_input_sha256"]),
                f"Input mismatch at {inp}",
            )
            m, h = json.loads(inp.read_text())["bagel"][:2]
            gpu = m.pop("gpu", None)
            if name.startswith("native-"):
                require(gpu == native["gpu_options"], "Native input options")
            require(bool(h.pop("compensated_df", False)) == (name in ("spectral", "compensated")), name)
            require(m == mol and h == hf, f"Molecular or SCF input changed at {inp}")
        log = path.read_text()
        ((energy, residual, count),) = re.findall(
            r"RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)", log
        )
        actual = (float(energy), float(residual), int(count))
        require(
            actual == (row["energy"], row["residual"], row["iterations"]),
            f"Final result mismatch at {path}",
        )
        if "initial" in row:
            (first,) = re.findall(r"RHF_INITIAL energy=(\S+)", log)
            require(float(first) == row["initial"], f"Initial result mismatch at {path}")
        if "times_s" in row:
            (hf_time,) = re.findall(r"METHOD: HF +([\d.]+)", log)
            require(float(hf_time) == row["times_s"]["hf"], f"HF timer mismatch at {path}")
        if name.startswith("native-"):
            require(
                "CUDA_NATIVE_DF " in log
                and "orbital_moduli=0 " in log
                and "CUDA Ozaki II" not in log
                and "CUDA_SCF_PRECISION" not in log,
                name,
            )
        if name.startswith("device-"):
            require("orbital_moduli=18 " in log and "CUDA_SCF_EXCHANGE verify_moduli=14" in log, name)
        steps = re.findall(r"^\s*(\d+)\s+(-\d+\.\d{8})\s+[\d.]+\s+[\d.]+\s*$", log, re.M)
        require([int(i) for i, _ in steps] == list(range(int(count))), f"Incomplete SCF rows at {path}")
        if name in ("cpu", "before", "compensated", "spectral", "native-1", "gpu", "device-1"):
            paths[name] = [s for _, s in steps[:-1]]

    def fields(line):
        return {k: (v if k == "matrix" else float(v)) for k, v in (x.split("=") for x in line.split())}

    gram = dirs[3] / "gram"
    require(
        [fields(x) for x in (gram / "gram.log").read_text().splitlines()] == metric["gram"],
        "Gram matrix controls differ",
    )
    for file, expected in metric["independent_residual"].items():
        require(fields((gram / (file + ".log")).read_text()) == expected, f"Metric residual for {file}")
    controls = dict(intermediate_Eh=paths, probe_Eh={}, log_sha256={})
    for name in ("tacpu", "tagpu", "tam14", "taoz", "taoz14", "fix/tastable"):
        file = dirs[1] / (name + ".log")
        (value,) = re.findall(r"(?:RHF_STEP 0 |RHF_INITIAL energy=)(\S+)", file.read_text())
        controls["probe_Eh"][name] = float(value)
        controls["log_sha256"][name] = sha(file)
    f = dirs[1] / "proj.log"
    controls["log_sha256"]["proj"] = sha(f)
    # Keep the original strings. Subtracting the rounded doubles can lose this difference.
    controls["fixed_electronic_Eh"] = re.findall(r"^H .+ elec (\S+)", f.read_text(), re.M)[:2]
    return controls


def column_checks(q):
    with (HERE / "columns.csv").open(newline="") as handle:
        sample = [v for v in csv.DictReader(handle) if v["system"] == "TPE"]

    def values(name):
        return [float(row[name]) for row in sample]

    ref, mag = values("ref_norm"), values("absolute_product_norm")
    nz = [i for i, r in enumerate(ref) if r]
    require(len(sample) == 96 and len(nz) == 93, "Incomplete TPE sample")
    u, a = 2.0**-53, (q - 1) * 2.0**-113

    def rho(r, v):
        return u / (1 - u) * r + a / (1 - a) * v

    bound = rho(math.hypot(*ref), math.hypot(*mag))
    print("sample chi_F", math.hypot(*mag) / math.hypot(*ref), "rho_F estimate", bound)
    oz = values("ozaki18_error")
    for key in ("cpu_fp64", "gpu_fp64"):
        e = values(key + "_error")
        # These are rounding-model estimates from finite-precision column norms.
        scale = [e[i] / (u * mag[i]) for i in nz]
        ratio = [(e[i] - rho(ref[i], mag[i])) / (oz[i] + rho(ref[i], mag[i])) for i in nz]
        require(min(ratio) > 1, f"Indeterminate comparison for {key}")
        print(
            key,
            "median e/(u*mag)",
            median(scale),
            "min conservative column ratio",
            min(ratio),
            "conservative block ratio",
            (math.hypot(*e) - bound) / (math.hypot(*oz) + bound),
        )


def trajectory(controls, old, new):
    series = controls["intermediate_Eh"]
    rows = [(Decimal(a), Decimal(b)) for a, b in zip(series[old], series[new], strict=True)]
    require(len(rows) == 22, "Expected 22 intermediate steps")
    delta = [b - a for a, b in rows]
    tol = [max(max(abs(a), abs(b)) * Decimal("1e-10"), Decimal("1e-12")) for a, b in rows]
    count = sum(abs(x) > t for x, t in zip(delta, tol))
    ambiguous = sum(abs(abs(x) - t) <= Decimal("1e-8") for x, t in zip(delta, tol))
    print(
        f"{old}/{new} max |step delta| (printed)",
        max(map(abs, delta)),
        "flagged",
        count,
        "near rounding boundary",
        ambiguous,
    )
    return list(map(float, delta))


def verify(controls, white, metric, native):
    cpu, comp, sp = (
        metric["references_Eh"][k] for k in ("conventional", "compensated", "spectral_compensated")
    )
    require(native["cpu_result"] == white["historical_conventional_cpu"], "CPU baseline differs")
    require(
        [cpu, comp, sp]
        == [
            v["energy"]
            for v in (native["cpu_result"], white["compensated_cpu"], metric["spectral_compensated_cpu"])
        ],
        "Inconsistent CPU references",
    )
    probe = controls["probe_Eh"]
    require(
        probe["tacpu"] == native["initial_cpu_Eh"]
        and probe["fix/tastable"] == white["compensated_cpu"]["initial"]
        and probe["taoz"] == white["gpu_runs"][0]["initial"],
        "Mismatched step-0 controls",
    )
    a, b = map(Decimal, controls["fixed_electronic_Eh"])
    print("fixed orbitals: replace raw three-center integrals, delta Eh", b - a)
    for x, y in [("tagpu", "taoz"), ("tam14", "taoz14"), ("tagpu", "tam14"), ("taoz", "taoz14")]:
        print("step 0", x, "to", y, probe[y] - probe[x])
    for key, values in white["binary128_sample"]["panel_ms"].items():
        require(len(values) == 9 and median(values) == white["binary128_sample"]["median_ms"][key], key)
    for item in [*metric["gram"], *metric["independent_residual"].values()]:
        err, rel = item["error"], item["relative"]
        require(
            0 < err < math.inf
            and 0 < rel < math.inf
            and item["failed"] == int(rel > 1.0e-12 and err > 1.0e-12)
            and item["abs_fallback"] == int(rel > 1.0e-12 and err <= 1.0e-12),
            "Matrix check mismatch",
        )
    inj = metric["injection_diagnostics"]
    print("reconstruction-only energy shift", inj["test-cplain"]["energy"] - inj["cpum"]["energy"])
    for label, stats in metric["comparisons"].items():
        runs = [metric["runs"][k] for k in stats["names"]]
        for row in runs:
            require(stats["energy"] == row["energy"], f"Nonreproducible energy for {label}")
            for ref, check in stats["vs"].items():
                diff = abs(row["energy"] - metric["references_Eh"][ref])
                require(check == dict(error=diff, failed=int(diff > 1.0e-10), abs_fallback=0), label)
        for k, v in stats["median_s"].items():
            require(v == median(r["times_s"][k] for r in runs), f"Median mismatch {label} {k}")
    fp, enh = native["gpu_runs"], [metric["runs"][f"device-{i}"] for i in range(1, 4)]
    require(len(fp) == 3 and len({r["orbital_sha256"] for r in fp}) == 1, "Native repetitions")
    require(
        not any(native["gpu_options"][k] for k in ("reference_metric", "ozaki2", "adaptive_precision"))
        and native["gpu_options"]["metric_inverse"] == "fp64",
        "Native backend",
    )
    for run in enh:
        require(
            run["metric"]["source"] == "cuda"
            and run["metric"]["method"] == "spectral"
            and run["spectral"]["correction_moduli"] == 20
            and run["spectral"]["steps"] == 2
            and run["spectral"]["final"] <= 1.0e-12
            and run["moduli"] == "18/12/12",
            "Spectral backend",
        )
    for label, group in [("GPU FP64", fp), ("GPU spectral", enh)]:
        for ref, e in [("CPU FP64", cpu), ("CPU spectral", sp)]:
            errors = [abs(r["energy"] - e) for r in group]
            print(
                label,
                ref,
                "max error Eh",
                max(errors),
                "failed",
                sum(x > 1.0e-10 for x in errors),
                "abs_fallback 0",
            )
    x, y = fp[0]["energy"], enh[0]["energy"]
    require(all(r["energy"] == x for r in fp), "Native run disagreement")
    for k, t in native["median_s"].items():
        require(t == median(r["times_s"][k] for r in fp), f"Native median mismatch {k}")
    print("fixed spectral CPU ratio", abs((x - sp) / (y - sp)), "paired ratio", abs((x - cpu) / (y - sp)))
    require(abs((x - cpu) / (y - sp)) == native["fp64_to_spectral_discrepancy_ratio"], "Paired ratio")
    print("half native energy separation", abs(x - cpu) / 2)
    print("symmetric to spectral shifts CPU/GPU", sp - comp, y - white["gpu_runs"][0]["energy"])
    print("spectral step 0 delta", enh[0]["initial"] - metric["spectral_compensated_cpu"]["initial"])
    for pair in [("cpu", "before"), ("compensated", "gpu"), ("spectral", "device-1")]:
        trajectory(controls, *pair)
    delta = trajectory(controls, "cpu", "native-1")
    require(delta == native["intermediate_energies"]["signed_delta_Eh"], "Native trajectory mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs",
        type=Path,
        nargs=5,
        metavar=("CPU", "STEP0", "FULL", "METRIC", "NATIVE"),
        help="cross-check against archived job directories",
    )
    parser.add_argument("--extract", action="store_true", help="print raw-log supplement as JSON")
    args = parser.parse_args()
    if args.extract and not args.logs:
        parser.error("--extract requires --logs")
    white, metric, native = [
        json.loads((HERE.parent / f"{k}.json").read_text())
        for k in ("rhf_whitening", "metric_spectral", "rhf_native_fp64")
    ]
    require(sha(HERE.parent / metric["prior"]) == metric["prior_sha256"], "Prior digest mismatch")
    records = list(trials(white, metric, native))
    for name, _, _, _, row in records:
        require(
            row["iterations"] == 23 and 0 <= row["residual"] < 1.0e-10 and math.isfinite(row["energy"]),
            f"Invalid convergence record for {name}",
        )
    if args.logs:
        raw = extract(args.logs, records, native, metric)
        if args.extract:
            print(json.dumps(raw, indent=2, allow_nan=False))
            return
    data = json.loads((HERE / "rhf_controls.json").read_text())
    if args.logs:
        require(raw == data, "Control archive mismatch")
        print("Verified", len(records), "full RHF logs and the input files with archived digests")
    column_checks(white["binary128_sample"]["q"])
    verify(data, white, metric, native)


if __name__ == "__main__":
    main()
