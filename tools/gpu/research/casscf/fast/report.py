#!/usr/bin/env python3
"""Compare accelerated spectral CASSCF measurements to the existing CPU/GPU D runs."""
import argparse
from array import array
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory

from prepare import accelerated_input

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "abcd"))
from summary import FIELDS, TOL, pair, progress


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match(pattern, log):
    found, = re.findall(pattern, log)
    return found


def validated_run(folder, control, projection, log, recovery):
    if not (folder / "success").exists() or "EXCEPTION" in log or "CUDA_CI unavailable" in log:
        raise ValueError(f"{folder} did not complete on the GPU")
    data = json.loads((folder / "input.json").read_text())
    if data != json.loads(accelerated_input(control / "input.json", recovery)):
        raise ValueError("Unexpected change in the accelerated input")
    control_status = json.loads((control / "status.json").read_text())
    if digest(folder / "initial.bin") != control_status["initial_sha256"]:
        raise ValueError("Reordered orbitals changed")
    if digest(Path(data["bagel"][-1]["csf_table"])) != control_status["csf_sha256"]:
        raise ValueError("CSF table changed")
    for name in ("alpha.txt", "beta.txt", "overlap.bin"):
        if digest(folder / "snapshots" / name) != digest(control / "snapshots" / name):
            raise ValueError(f"Changed determinant order or AO overlap in {name}")
    method = match(r"ABCD_METRIC side=gpu .* method=(\S+)", log)
    if method != f"spectral20/{projection}" or "CUDA_CASSCF OzakiII-18 trial_moduli=13" not in log:
        raise ValueError("Unexpected DF precision")
    binary, recorded_input = (line.split()[0] for line in (folder / "before.sha256").read_text().splitlines())
    if digest(folder / "input.json") != recorded_input:
        raise ValueError("Input changed after launch")
    if projection == 18 and binary != control_status["binary_sha256"]:
        raise ValueError("D18 must use the same binary as GPU D")
    macros, micros = map(int, match(r"ABCD_FINAL macro=(\d+) micro=(\d+)", log))
    wall, max_rss = (folder / "time.txt").read_text().split()
    # Use the same convergence and J, B, MO digest checks as ABCD. The
    # temporary manifest does not mutate either experiment's archive.
    status = {k: control_status[k] for k in (
        "rhf_sha256", "rhf_mode", "rhf_energy", "rhf_residual", "csf_sha256",
        "initial_sha256", "j_sha256", "b_sha256", "rank", "spectral")}
    status.update(side="gpu", status="done", macro=macros, micro=micros,
                  binary_sha256=binary, wall_s=float(wall))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "input.json").write_text(json.dumps(data))
        (root / "run.log").write_text(log)
        (root / "status.json").write_text(json.dumps(status))
        run = progress(root)
    run["peak_host_rss_kib"] = int(max_rss)
    run["cumulative_recovery"] = recovery
    run["adaptive"] = {}
    for key in ("CUDA_CAS_ADAPTIVE", "CUDA_CI_PRECISION"):
        values = match(key + r" ([^\n]+)", log)
        run["adaptive"][key] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", values)}
    run["gemm_shape_choices"] = dict(Counter(re.findall(r"CUDA_CAS_GEMM .* selected=(\w+)", log)))
    run["project_hits"] = int(next(iter(re.findall(r"CUDA_CAS_PROJECT_HITS (\d+)", log)), 0))
    run["reuse_hits"] = {k: int(v) for row in re.findall(r"CUDA_CAS_REUSE ([^\n]+)", log)
                         for k, v in re.findall(r"(\w+)=(\d+)", row)}
    decisions = re.findall(r"CUDA_CAS_PRECISION macro=(\d+) reason=(\S+) allow_fp32=(\d+)", log)
    for i, reason, allow in decisions:
        run["steps"][int(i)].update(guard=reason, allow_fp32=int(allow))
    run["guard_calls"] = dict(Counter(reason for _, reason, _ in decisions))
    if any(s["micro"] and "guard" not in s for s in run["steps"].values()):
        raise ValueError("Missing per-macro precision decision")
    guarded = sum(s["micro"] for s in run["steps"].values() if s.get("guard") not in (None, "progress", "predicted"))
    if guarded != run["adaptive"]["CUDA_CAS_ADAPTIVE"]["protected_hvp"]:
        raise ValueError("Precision decisions and protected HVP counter disagree")
    return run


def timing_samples(log, run):
    # The printed stopwatch has two decimals and omits interrupted Schur
    # steps. Use it for within-macro medians only, never for aggregate time.
    samples = defaultdict(list)
    for record in log.split("ABCD_MICRO iter=")[1:]:
        i = int(record.split()[0])
        timing = re.search(r"res : .* step: +\S+ +([.\d]+)\s*\n", record)
        if timing:
            samples[i].append(float(timing[1]))
        elif "coupled Schur detected indefinite curvature" not in record:
            raise ValueError("Missing micro stopwatch")
    groups = defaultdict(list)
    for i, step in run["steps"].items():
        times = samples[i]
        step["micro_timed"] = len(times)
        if times:
            step["micro_median_s"] = median(times)
            groups[step.get("guard", "fixed")].extend(times)
    run["micro_stopwatch"] = {group: dict(timed=len(times), median_s=median(times))
                              for group, times in groups.items()}


def read_run(folder, control=None, projection=None, recovery=False):
    log = (folder / "run.log").read_text()
    run = validated_run(folder, control, projection, log, recovery) if projection else progress(folder)
    if run["status"] != "done" or sum(s["micro"] for s in run["steps"].values()) != run["micro"]:
        raise ValueError(f"Incomplete macro or micro log in {folder}")
    run["digest"] = {name: digest(folder / name) for name in (
        "input.json", "run.log", "snapshots/final.mo", "snapshots/final.ci", "snapshots/overlap.bin")}
    run["orbital_target"] = json.loads((folder / "input.json").read_text())["bagel"][-1]["thresh"]
    run["cpu_threads"] = int(match(r"using (\d+) threads per process", log))
    if "CUDA_CAS_DEVICE " in log:
        rates = match(r"CUDA_CAS_DEVICE ([^\n]+)", log)
        run["device_probe"] = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", rates)}
        ci = match(r"CUDA_CI_PLAN ([^\n]+)", log)
        run["ci_plan"] = dict(re.findall(r"(\w+)=(\S+)", ci))
        run["peak_device_tracked_bytes"] = int(match(r"CUDA_CI rows=.* peak_bytes=(\d+)", log))
        if int(match(r"CUDA_CAS_HESSIAN steps=(\d+)", log)) != run["micro"]:
            raise ValueError("GPU Hessian count differs from recorded microsteps")
    run["final_ci_rms"] = run["steps"][run["converged_at"]]["ci_rms"]
    run["initial"] = {k: run["steps"][0][k] for k in FIELDS}
    run["seconds"] = {key: float(value) for key, value in re.findall(
        r"(\w+)=([.\d]+)s\b", run.pop("profile"))}
    run["seconds"]["prepare"] = float(match(r"ABCD_PREPARE seconds=(\S+)", log))
    run["seconds"]["method"] = float(match(r"METHOD: CASSCF\s+([.\d]+)", log))
    run["micro_ms"] = 1000 * run["seconds"]["micro"] / run["micro"]
    timing_samples(log, run)
    return run


def first_change(left, right, study, control, label):
    """Find divergence within same-start runs, including raw (not aligned) CI and MO files."""
    steps = sorted(left.keys() & right.keys())
    result = {}
    for key, fields in (("decision", ("guard", "allow_fp32")), ("energy", FIELDS),
                        ("residual", ("orbital_rms", "ci_rms"))):
        result[key] = next((i for i in steps if any(left[i].get(k) != right[i].get(k)
                                                    for k in fields)), None)
    for kind in ("mo", "ci"):
        def different(i):
            name = f"{i}.{kind}"
            return digest(study / control / "snapshots" / name) != digest(study / label / "snapshots" / name)
        result[f"snapshot_{kind}"] = next((i for i in steps if different(i)), None)
    # Raw coefficient differences have a phase convention. Only use them
    # to test bitwise agreement, not to diagnose state character.
    lhs, rhs = (array("d", (study / key / "snapshots/0.ci").read_bytes()) for key in (control, label))
    if len(lhs) != len(rhs):
        raise ValueError("Initial CI sizes differ")
    result["initial_raw_ci_norm"] = math.sqrt(math.fsum((x-y)**2 for x, y in zip(lhs, rhs)))
    return result


def comparisons(runs, study):
    for i, label in enumerate(runs):
        for control in list(runs)[:i]:
            reference, trial = runs[control], runs[label]
            for key in ("j_digest", "b_digest", "csf_sha256", "df_rank", "orbital_target", "optimizer"):
                if reference[key] != trial[key]:
                    raise ValueError(f"Control field {key} changed between {control} and {label}")
            report = pair(reference, trial)
            report["delta_Eh"] = report.pop("delta_gpu_minus_cpu")
            report["delta_initial_Eh"] = {k: trial["initial"][k] - reference["initial"][k] for k in FIELDS}
            if control in ("D18", "D20"):
                report["first_change"] = first_change(reference["steps"], trial["steps"], study, control, label)
            report["wall_speedup"] = reference["wall_s"] / trial["wall_s"]
            report["iteration_speedup"] = reference["seconds"]["total"] / trial["seconds"]["total"]
            report["micro_per_step_speedup"] = reference["micro_ms"] / trial["micro_ms"]
            for key in FIELDS:
                report["intermediate"][key].pop("warnings")
            yield f"{label} minus {control}", report


def write_steps(runs, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["run", "macro", "E0_Eh", "E1_Eh", "gap_Eh", "orbital_rms", "ci_rms",
                     "rms_ratio", "micro", "radius", "step_norm", "rejected", "guard", "allow_fp32",
                     "micro_timed", "micro_median_s", "orbital_target"])
    for label, run in runs.items():
        previous = None
        for i, step in run.pop("steps").items():
            rms = step.get("orbital_rms")
            writer.writerow([label, i, *(step[k] for k in FIELDS), rms, step.get("ci_rms"),
                             rms / previous if rms and previous else None, step["micro"], step["radius"],
                             (step["update"] or {}).get("norm"), int(step["rejected"]),
                             step.get("guard"), step.get("allow_fp32"), step["micro_timed"],
                             step.get("micro_median_s"), run["orbital_target"]])
            if rms and not step["rejected"]:
                previous = rms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abcd", type=Path, help="completed ABCD control experiment")
    parser.add_argument("study", type=Path, help="directory containing D18 and D20")
    parser.add_argument("output", type=Path, help="new directory for CSV and JSON")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--only18", action="store_true", help="validate D18 before D20 finishes")
    scope.add_argument("--recovery", action="store_true", help="include the D20R scheduling control")
    args = parser.parse_args()
    gpu = args.abcd / "gpu/D"
    cases = {"CPU-D": read_run(args.abcd / "cpu/D"), "GPU-D": read_run(gpu)}
    for w in (18,) if args.only18 else (18, 20):
        cases[f"D{w}"] = read_run(args.study / f"D{w}", gpu, w)
    if args.recovery:
        cases["D20R"] = read_run(args.study / "D20R", gpu, 20, recovery=True)
    result = dict(tolerance_Eh=TOL, runs=cases, comparisons=dict(comparisons(cases, args.study)))
    args.output.mkdir()
    with (args.output / "trajectory.csv").open("x", newline="") as stream:
        write_steps(cases, stream)
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
