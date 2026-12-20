#!/usr/bin/env python3
"""Audit a complete three-state spectral GPU calculation and export its trajectory."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(pattern, text):
    result, = re.findall(pattern, text)
    return result


def energies(values):
    e0, e1, e2 = map(float, values)
    result = dict(E0=e0, E1=e1, E2=e2, gap10=e1-e0, gap20=e2-e0, gap21=e2-e1)
    if not all(map(math.isfinite, result.values())):
        raise ValueError("Nonfinite energies")
    return result


def delta(first, last):
    return {k: last[k] - first[k] for k in first}


def trajectory(log):
    records = []
    for index, radius, *values in re.findall(
            r"^ABCD_MACRO iter=(\d+) radius=(\S+) energy0=(\S+) energy1=(\S+) energy2=(\S+)"
            r" gap=(\S+) gap20=(\S+) gap21=(\S+)", log, re.MULTILINE):
        row = energies(values[:3])
        if int(index) != len(records) or list(row.values())[3:] != list(map(float, values[3:])):
            raise ValueError("Discontinuous trajectory or inconsistent energy gap")
        records.append(dict(iter=int(index), **row, orbital_rms=None, ci_rms=None, micro=0,
                            rejected=False, radius=float(radius), guard=None, allow_fp32=None))
    for index, rms, ci in re.findall(r"ABCD_GRAD iter=(\d+) rms=(\S+) ci=(\S+)", log):
        records[int(index)].update(orbital_rms=float(rms), ci_rms=float(ci))
    for index in re.findall(r"ABCD_REJECT iter=(\d+)", log):
        records[int(index)]["rejected"] = True
    for index in re.findall(r"ABCD_MICRO iter=(\d+)", log):
        records[int(index)]["micro"] += 1
    for index, reason, allow in re.findall(r"CUDA_CAS_PRECISION macro=(\d+) reason=(\w+) allow_fp32=(\d+)", log):
        records[int(index)].update(guard=reason, allow_fp32=bool(int(allow)))
    return records


def read_snapshots(folder, cas, rows):
    initial, final = folder / "initial.bin", folder / "final.bin"
    n = math.isqrt(initial.stat().st_size // 8)
    snap = folder / "snapshots"
    if not n or any(path.stat().st_size != n*n*8 for path in (initial, final, snap / "overlap.bin")):
        raise ValueError("Invalid orbital or overlap matrix")
    count = [len((snap / name).read_text().splitlines()) for name in ("alpha.txt", "beta.txt")]
    mo_bytes = n * (cas["nclosed"] + cas["nact"]) * 8
    ci_bytes = count[0] * count[1] * cas["nstate"] * 8
    for stem in [str(r["iter"]) for r in rows] + ["final"]:
        if (snap / (stem+".mo")).stat().st_size != mo_bytes or (snap / (stem+".ci")).stat().st_size != ci_bytes:
            raise ValueError(f"Incomplete snapshot {stem}")
    if ((snap / "0.mo").read_bytes() != initial.read_bytes()[:mo_bytes] or
            (snap / "final.mo").read_bytes() != final.read_bytes()[:mo_bytes]):
        raise ValueError("Full and occupied MO disagree")
    return n


def compare_expansion(folder, smaller, n):
    a, b = [json.loads((p / "input.json").read_text()) for p in (smaller, folder)]
    before, after = [d["bagel"][-1] for d in (a, b)]
    if any(k not in after["active"] for k in before["active"]):
        raise ValueError("Original active orbitals not retained")
    added = sorted(set(after["active"]) - set(before["active"]))
    if (not added or len(added) != after["nact"] - before["nact"] or
            len(added) != 2 * (before["nclosed"] - after["nclosed"])):
        raise ValueError("Inconsistent orbital or electron count")
    for key in ("active", "nclosed", "nact", "csf_table"):
        before[key] = after[key]
    if a != b:
        raise ValueError("Changes outside active space")
    def columns(path):
        data = (path / "initial.bin").read_bytes()
        return sorted(data[i:i+8*n] for i in range(0, len(data), 8*n))
    left, right = columns(smaller), columns(folder)
    if left != right:
        raise ValueError("Initial RHF coefficients differ beyond an orbital reordering")
    return dict(added=added, matching_columns=n, sorted_columns_sha256=hashlib.sha256(b"".join(left)).hexdigest())


def analyze(folder, reference):
    data = json.loads((folder / "input.json").read_text())
    mol, hf, cas = data["bagel"]
    if cas["nstate"] != 3 or hf["title"] != "hf":
        raise ValueError("Expected a three-state calculation with independent RHF")
    if (folder / "exit.txt").read_text().strip() != "0":
        raise ValueError("Nonzero exit")
    log = (folder / "run.log").read_text()
    markers = ("Second-order optimization converged.", "CUDA_CAS_SPECTRAL representation=whitened metric=identity",
               "CUDA_HANDOFF ", "raw_host_bytes=0", "host_copy=0 prewhitened=1",
               "CUDA_SPECTRAL correction_moduli=20", "CUDA_METRIC source=cuda method=spectral moduli=20",
               "CUDA_CASSCF OzakiII-18 trial_moduli=13")
    if any(m not in log for m in markers) or "EXCEPTION" in log or "CUDA_CI unavailable" in log:
        raise ValueError("Missing device path or solver convergence")
    ehf, residual, count = one(r"RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)", log)
    rows = trajectory(log)
    index, rms, *before = one(r"CAS_FINAL (\d+) (\S+) (\S+) (\S+) (\S+)", log)
    macros, micros, *after = one(r"ABCD_FINAL macro=(\d+) micro=(\d+) energy0=(\S+) energy1=(\S+) energy2=(\S+)", log)
    last, semi = energies(before), energies(after)
    if (int(index) + 1 != len(rows) or int(macros) != len(rows) or
            sum(r["micro"] for r in rows) != int(micros) or
            not math.isfinite(float(ehf)) or not 0 <= float(residual) < hf["thresh"] or
            not 0 <= float(rms) < cas["thresh"] or float(rms) != rows[-1]["orbital_rms"] or
            not math.isfinite(rows[-1]["ci_rms"]) or
            any(last[k] != rows[-1][k] for k in last)):
        raise ValueError("Convergence or iteration count mismatch")
    telemetry = {key: one(r"  CUDA_" + key + r" ([^\n]+)", log) for key in (
        "SPECTRAL", "METRIC", "SCF_EXCHANGE", "SCF_PRECISION", "SCF_TRANSFERS", "CAS_SPECTRAL", "HANDOFF", "CAS_DEVICE",
        "CAS_LEASE", "CI_PLAN", "CI_PRECISION", "CI", "CAS_ADAPTIVE", "CAS_HESSIAN", "CAS_ERI")}
    if ("states=3 " not in telemetry["CI"] or "failed=0" not in telemetry["CAS_ERI"] or
            "moduli=20 " not in telemetry["CAS_SPECTRAL"] or
            int(one(r"steps=(\d+)", telemetry["CAS_HESSIAN"])) != int(micros)):
        raise ValueError("Unexpected GPU routing or numerical check failure")
    n = read_snapshots(folder, cas, rows)
    wall, rss = (folder / "run.time").read_text().split()
    profile = one(r"\[CASOPT_PROF\] ([^\n]+)", log)
    meta = dict(nbasis=n, nclosed=cas["nclosed"], nact=cas["nact"], active=cas["active"], basis=mol["basis"],
                df_basis=mol["df_basis"], nstate=cas["nstate"], thresholds=[hf["thresh"], cas["thresh"]])
    result = dict(settings=meta, wall_s=float(wall), peak_host_KiB=int(rss),
                  cpu_threads=int(one(r"using (\d+) threads per process", log)),
                  rhf=dict(energy=float(ehf), residual=float(residual), iterations=int(count)),
                  macros=int(macros), micros=int(micros), orbital_rms=float(rms), ci_rms=rows[-1]["ci_rms"],
                  final=last, last_step=delta({k: rows[-2][k] for k in last}, last),
                  after_semi=semi, semi_delta=delta(last, semi), telemetry=telemetry,
                  method_s={k: float(v) for k, v in re.findall(r"\* METHOD: (\w+)\s+([.\d]+)", log)},
                  rhf_timers_s={k: float(v) for k, v in re.findall(r"- CUDA ([^\n]+?) +([.\d]+)\n", log)},
                  profile_s={k: float(v) for k, v in re.findall(r"(\w+)=([.\d]+)s\b", profile)},
                  guard_counts=dict(Counter(r["guard"] for r in rows if r["guard"])),
                  gemm_choices=dict(Counter(re.findall(r"CUDA_CAS_GEMM .* selected=(\w+)", log))),
                  sha256={name: digest(folder / name) for name in (
                      "input.json", "run.log", "initial.bin", "final.bin", "snapshots/overlap.bin",
                      "snapshots/final.mo", "snapshots/final.ci", "snapshots/alpha.txt", "snapshots/beta.txt")})
    if (folder / "before.sha256").exists():
        exe, saved = (line.split()[0] for line in (folder / "before.sha256").read_text().splitlines())
        if saved != result["sha256"]["input.json"]:
            raise ValueError("Input changed after launch")
        result["sha256"]["binary"] = exe
    if reference:
        ref = json.loads((reference / "input.json").read_text())
        ref["bagel"][-1]["nstate"] = 3
        if data != ref:
            raise ValueError("Expected only nstate to change from control")
        other = (reference / "run.log").read_text()
        _, _, e0, e1 = one(r"CAS_FINAL (\d+) (\S+) (\S+) (\S+)", other)
        macros, micros = one(r"ABCD_FINAL macro=(\d+) micro=(\d+)", other)
        result["control"] = dict(input_sha256=digest(reference / "input.json"),
                                 log_sha256=digest(reference / "run.log"), macros=int(macros), micros=int(micros),
                                 E0=float(e0), E1=float(e1), gap10=float(e1)-float(e0),
                                 wall_s=float((reference / "run.time").read_text().split()[0]),
                                 method_s={k: float(v) for k, v in re.findall(r"\* METHOD: (\w+)\s+([.\d]+)", other)},
                                 same_initial_mo=digest(reference / "initial.bin") == result["sha256"]["initial.bin"],
                                 delta_rhf_Eh=float(ehf)-float(one(r"RHF_RESULT energy=(\S+)", other)))
    return result, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path, help="optional SA2 run with the same physical inputs")
    parser.add_argument("--smaller", type=Path, help="optional SA3 run before expanding the active space")
    args = parser.parse_args()
    report, records = analyze(args.run, args.control)
    if args.smaller:
        report["expansion"] = compare_expansion(args.run, args.smaller, report["settings"]["nbasis"])
    args.output.mkdir()
    (args.output / "input.json").write_bytes((args.run / "input.json").read_bytes())
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output / "trajectory.csv").open("x", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        table.writeheader()
        table.writerows(records)
