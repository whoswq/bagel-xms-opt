#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate DF-RHF inputs or collect the complete five-case comparison.

inputs NEW_DIR writes 30 input files. collect WORKDIR OUTPUT_JSON verifies
WORKDIR/inputs and reads WORKDIR/logs/<case>-<route>[-2|-3].log. The product
diagnostics have a separate format. Only the printed iteration table has
eight decimal places. Use initial and energy for endpoint differences.
"""
import argparse
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[4]
GEOMETRIES = ROOT / "examples/gpu"

CASES = {"ox": "ox", "oxdz": "ox", "nap": "naphthalene", "napdz": "naphthalene", "tpe": "tpe"}
BOHR = 0.52917721067  # src/util/constants.h, in angstrom
# Keep the export limited to diagnostic fields, independent of host banners.
FIELDS = {
    "CUDA_METRIC": "source method moduli n cutoff removed last_removed first_kept",
    "CUDA_SPECTRAL": "correction_moduli steps initial final",
    "CUDA_SCF_PRECISION": "trials accepted retries exact reason final",
    "CUDA_SCF_EXCHANGE": "verify_moduli",
    "PROBE_REFINEMENT": "mode step rank residual",
    "CPU_REFINEMENT": "step rank internal relative enabled",
    "PROBE_EXCHANGE": "iteration before_energy before_residual after_energy after_residual after_converged",
}


def inputs(setup_path):
    setup = json.loads(setup_path.read_text())
    data = {}
    for case, name in CASES.items():
        molecule = json.loads((GEOMETRIES / name / "input.json").read_text())["bagel"][0]
        del molecule["gpu"]
        if case == "oxdz":
            molecule.update(basis="cc-pvdz", df_basis="cc-pvdz-jkfit")
        if case == "napdz":
            molecule.update(basis="aug-cc-pvdz", df_basis="aug-cc-pvdz-jkfit", thresh_overlap=1e-8)
        hf = setup["hf"]
        data[case + "-cpu"] = {"bagel": [molecule, hf]}
        data[case + "-spec"] = {"bagel": [molecule, dict(hf, compensated_df=True)]}
        data[case + "-native"] = {"bagel": [dict(molecule, gpu=setup["gpu_options"]), hf]}
        for route, metric, exchange in [("gpu", 18, 12), ("g14", 18, 14), ("g20", 20, 12)]:
            gpu = dict(setup["gpu_base"], reference_metric=False, resident_scf=True,
                       metric_inverse="spectral", ozaki2_metric_moduli=metric,
                       ozaki2_exchange_moduli=exchange)
            data[case + "-" + route] = {"bagel": [dict(molecule, gpu=gpu), hf]}
    return data


def series():
    """Map log stems to input stems, thread counts and required status."""
    jobs = {}
    for case in CASES:
        for route in ("gpu", "native", "g14", "g20", "ref0", "ref1", "refauto"):
            key = case + "-" + route
            jobs[key] = (case + "-gpu" if route.startswith("ref") else key, 4, True)
            if route in ("gpu", "native"):
                for suffix in ("-2", "-3"):
                    jobs[key + suffix] = jobs[key]
        for threads in (4, 8):
            if (threads == 4 and case == "tpe") or (threads == 8 and case not in ("nap", "tpe")):
                continue
            for route in ("cpu", "spec", "corr"):
                key = f"{case}-{route}{threads}"
                source = case + ("-cpu" if route == "cpu" else "-spec")
                jobs[key] = (source, threads, True)
                if case == "nap" and route == "cpu":
                    for suffix in ("-2", "-3"):
                        jobs[key + suffix] = jobs[key]
    return jobs


def check(condition, message):
    if not condition:
        raise ValueError(message)


def scalar(value):
    if re.fullmatch(r"[a-z_][a-z_0-9]*", value) and value not in ("inf", "nan"):
        return value
    x = int(value) if re.fullmatch(r"-?\d+", value) else float(value)
    check(math.isfinite(x), "nonfinite field")
    return x


def parse(key, text, document, threads):
    molecule, hf = document["bagel"]
    gpu = molecule.get("gpu")
    accelerated = bool(gpu and gpu["ozaki2"])
    probe = key.split("-")[1].startswith("ref")
    corrected = "-corr" in key

    def one(pattern):
        matches = re.findall(pattern, text, re.M)
        check(len(matches) == 1, f"expected one match for {pattern}")
        return matches[0]

    def rows(tag):
        entries = []
        for line in re.findall(r"^ *" + tag + r" +(.+)$", text, re.M):
            fields = dict(pair.split("=") for pair in line.split())
            check(len(fields) == len(line.split()), f"duplicate field in {tag}")
            if tag == "CUDA_METRIC":
                fields = {k: v for k, v in fields.items() if not k.endswith("_s")}
            if tag in FIELDS:
                check(fields.keys() == set(FIELDS[tag].split()), f"wrong fields in {tag}")
            entries.append({k: scalar(v) for k, v in fields.items()})
        return entries

    def record(tag, expected=True):
        entries = rows(tag)
        check(len(entries) == int(expected), f"unexpected or missing {tag}")
        return entries[0] if expected else {}

    # Compare the geometry printed in bohr with the coordinates actually requested.
    atoms = re.findall(r'^ *(\{ "atom" .+\}),? *$', text, re.M)
    check(len(atoms) == len(molecule["geometry"]), "wrong atom count")
    scale = BOHR if molecule["angstrom"] else 1.
    for line, atom in zip(atoms, molecule["geometry"]):
        shown = json.loads(line)
        check(shown["atom"] == atom["atom"] and len(shown["xyz"]) == 3 and
              all(abs(x / scale - y) <= 5.001e-7 for x, y in zip(atom["xyz"], shown["xyz"])),
              "geometry mismatch")
    check(one(r"=== RHF iteration \((.+)\) ===") == molecule["basis"], "wrong basis")
    check(int(one(r"using (\d+) threads per process")) == threads, "wrong thread count")
    n = int(one(r"Number of basis functions: +(\d+)"))
    electrons = int(one(r"Number of electrons *: +(\d+)"))
    check(electrons % 2 == 0, "odd electron count")
    check(text.count("SCF iteration converged.") == 1 and text.rstrip().endswith("=========="),
          "incomplete RHF")
    initial = float(record("RHF_INITIAL")["energy"])
    result = record("RHF_RESULT")
    check(0 <= result["residual"] <= hf["thresh"], "unconverged residual")
    table = re.findall(r"^ *(\d+) +(-?\d+\.\d+) +\d+\.\d+ +\d+\.\d+ *$", text, re.M)
    check([int(i) for i, _ in table] == list(range(result["iterations"])) and table, "bad SCF steps")
    steps = [float(energy) for _, energy in table]
    check(abs(steps[0] - initial) <= 5.001e-9 and abs(steps[-1] - result["energy"]) <= 5.001e-9,
          "inconsistent SCF endpoints")
    seconds = float(one(r"METHOD: HF +(\d+\.\d+)"))
    prep = float(one(r"METHOD: MOLECULE +(\d+\.\d+)"))

    cpu_spectral = "CPU RHF compensated DF reference (spectral, CPU eigensolver)"
    check(text.count("CPU RHF compensated DF") == text.count(cpu_spectral)
          == int(hf.get("compensated_df", False)), "wrong CPU path")
    check(("CUDA" in text) == bool(gpu), "wrong computing device")
    resident = record("CUDA_RESIDENT_SCF", bool(gpu))
    metric = record("CUDA_METRIC", bool(gpu))
    spectral = record("CUDA_SPECTRAL", accelerated)
    precision = record("CUDA_SCF_PRECISION", accelerated)
    verify = record("CUDA_SCF_EXCHANGE", accelerated and gpu["ozaki2_exchange_moduli"] == 12)
    exchange = record("PROBE_EXCHANGE", probe)
    moduli = re.findall(r"CUDA Ozaki II GEMMul8 [\d.]+ moduli=([\d/]+)", text)
    check(len(moduli) == int(accelerated), "wrong Ozaki II path")
    if gpu:
        aux = metric["n"]
        check(metric["source"] == "cuda" and metric["method"] == gpu["metric_inverse"]
              and metric["moduli"] == gpu.get("ozaki2_metric_moduli", 0)
              and metric["cutoff"] == molecule.get("thresh_overlap", 1e-8), "wrong metric path")
        check(resident["n"] == n and resident["nocc"] == electrons // 2
              and resident["history"] == hf["diis_size"], "wrong resident SCF dimensions")
    else:
        aux = int(one(r"Number of auxiliary basis functions: +(\d+)"))
    if accelerated:
        k = gpu["ozaki2_exchange_moduli"]
        check(moduli[0] == f"{metric['moduli']}/{k}/{k}" and verify.get("verify_moduli", k) == 14,
              "wrong exchange precision")
        check(precision["final"] == "fp64" and spectral["correction_moduli"] == 20,
              "wrong SCF or refinement precision")
        check(precision["accepted"] + precision["exact"] == len(steps), "wrong SCF precision counts")
        if "-ref0" not in key and "-ref1" not in key:
            check(spectral["final"] <= 1e-12, "unconverged automatic refinement")

    device_rows, host_rows = rows("PROBE_REFINEMENT"), rows("CPU_REFINEMENT")
    check(bool(device_rows) == probe and bool(host_rows) == corrected, "wrong refinement path")
    refinement = device_rows + host_rows
    for i, row in enumerate(refinement):
        check(row["step"] == i and 0 < row["rank"] <= aux, "bad refinement step or rank")
        if probe:
            check(row["mode"] == scalar(key.split("-ref")[1])
                  and row["rank"] == aux - metric["removed"], "wrong GPU refinement")
        else:
            check(row["enabled"] == 1, "CPU correction disabled")
    if corrected:
        check(max(refinement[-1]["internal"], refinement[-1]["relative"]) <= 1e-12,
              "unconverged CPU refinement")
    if probe:
        mode = refinement[0]["mode"]
        check(len(refinement) == spectral["steps"] + 1 and (mode == "auto" or mode == spectral["steps"]),
              "wrong number of corrections")
        for i, field in [(0, "initial"), (-1, "final")]:
            check(math.isclose(refinement[i]["residual"], spectral[field], rel_tol=5.1e-6),
                  "inconsistent refinement residuals")
        i = exchange["iteration"]
        check(0 <= i < len(steps) and abs(exchange["after_energy"] - steps[i]) <= 5.001e-9
              and exchange["before_residual"] <= hf["thresh"]
              and exchange["after_converged"] == int(i == len(steps) - 1), "bad exchange retry")
        if exchange["after_converged"]:
            check(exchange["after_energy"] == result["energy"]
                  and exchange["after_residual"] == result["residual"], "wrong exchange endpoint")

    return dict(energy=result["energy"], residual=result["residual"], iterations=len(steps),
                initial=initial, steps=steps, seconds=seconds, molecule_seconds=prep,
                total_seconds=round(seconds + prep, 2), threads=threads, n=n, aux=aux, nocc=electrons // 2,
                metric=metric,
                precision=precision, spectral=spectral, exchange=exchange, refinement=refinement,
                moduli=moduli[0] if moduli else None, verify_moduli=verify.get("verify_moduli"),
                orbital_moduli=resident.get("orbital_moduli"))


def collect(workdir, setup_path):
    documents = inputs(setup_path)
    actual = {f.stem: json.loads(f.read_text()) for f in (workdir / "inputs").glob("*.json")}
    check(actual.keys() == documents.keys(), "missing or unexpected input files")
    for key, expected in documents.items():
        check(json.dumps(actual[key], sort_keys=True) == json.dumps(expected, sort_keys=True),
              f"wrong input for {key}")
    jobs = series()
    runs = {}
    for path in sorted((workdir / "logs").glob("*.log")):
        key = path.stem
        if key.endswith("-product"):
            continue
        check(key in jobs, f"unexpected log {key}")
        source, threads, _ = jobs[key]
        try:
            runs[key] = parse(key, path.read_text(), actual[source], threads)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
    missing = [key for key, (_, _, required) in jobs.items() if required and key not in runs]
    check(not missing, f"missing logs {missing}")
    return {"molecules": {case: actual[case + "-cpu"]["bagel"][0] for case in CASES}, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", required=True, type=Path, help="Archived reproduce/inputs/setup.json")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("inputs").add_argument("new_dir", type=Path)
    collector = sub.add_parser("collect")
    collector.add_argument("workdir", type=Path)
    collector.add_argument("output_json", type=Path)
    args = parser.parse_args()
    if args.action == "inputs":
        args.new_dir.mkdir()
        for key, data in inputs(args.setup).items():
            (args.new_dir / (key + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    else:
        args.output_json.write_text(json.dumps(collect(args.workdir, args.setup), indent=2, allow_nan=False) + "\n")
