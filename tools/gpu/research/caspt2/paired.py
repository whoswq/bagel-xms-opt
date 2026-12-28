"""Prepare and audit paired orthogonal XMS energy restarts from one saved reference."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from tools.gpu.bench.methods.caspt2 import verify_msmr
from tools.gpu.bench.timings import ordered, records, require

MODES = {"sssr": "SS-SR", "msmr": "MS-MR"}


def inputs(steps):
    """Split an explicit SA-CASSCF / SMITH energy example, preserving its scientific settings."""
    cas, = [b for b in steps if b["title"] == "casscf"]
    smith, = [b for b in steps if b["title"] == "smith"]
    k = steps.index(smith)
    require(steps.index(cas) < k and cas["nstate"] > 1 and
            all(b["title"] == "print" for b in steps[k+1:]), "Expected a standalone XMS energy step")
    require(smith["method"] == "caspt2" and smith["ms"] and smith["xms"] and
            smith.get("orthogonal_basis", smith.get("shift_imag", False)) and
            0 < smith["thresh"] < math.inf and
            smith["maxiter"] > 0, "Expected explicit orthogonal XMS settings and limits")
    jobs = {"reference": steps[:k] + [dict(title="save_ref", file="ref")]}
    for mode in MODES:
        opts = dict(smith.get("smith_opt", {}), reuse_df=False)
        job = dict(smith, sssr=mode == "sssr", orthogonal_basis=True, smith_opt=opts)
        jobs[mode] = [dict(title="load_ref", file="ref"), job]
    return jobs


def check_log(text, mode, n, job, *, csf_energies=None):
    if csf_energies is None:
        require(text.count("METHOD: LOAD_REF") == 1, "Missing or repeated reference load")
    else:
        # The direct CSF bridge uses a private archive and bypasses LOAD_REF.
        # Compare the roots actually read by SMITH to the AO export.
        direct, = records(text, "DIRECT_CSF")
        roots, = [line.split()[1:] for line in text.splitlines()
                  if line.strip().startswith("XMS_CAS_ROOTS ")]
        require(direct["det_vectors"] == 0 and direct["roots"] == n == len(roots) and
                direct["frozen"] == job["ncore"] and all(math.isfinite(float(e)) for e in roots)
                and list(map(float, roots)) == list(csf_energies), "CSF reference mismatch")
    require(MODES[mode] + " internal contraction is used" in text
            and "ERROR:" not in text and "SMITH convergence not reached" not in text,
            f"Missing or failed {mode} restart")
    states = ordered(text, "CASPT2_STATE", n)
    limits = ordered(text, "CASPT2_RESIDUAL_TARGET", n)
    energies = [r["E"] for r in ordered(text, "CASPT2_ENERGY_FULLPREC", n)]
    require(all(math.isfinite(e) for e in energies), "Invalid energy")
    for state, limit in zip(states, limits):
        require(limit["kind"] == "T" and job["thresh"] == limit["input"] and
                0 < limit["effective"] <= limit["input"] and state["converged"] == 1 and
                0 < state["iters"] <= job["maxiter"] and 0 <= state["residual"] < limit["effective"],
                f"Unconverged {mode} state {state['state']}")
    if mode == "msmr":
        verify_msmr(text, states, [r["effective"] for r in limits], records(text, "MSMR_GPU"))
    return energies, states


def report(folder, jobs, stream):
    """Report final energy order separately from the amplitude target labels."""
    reference = (folder/"reference.log").read_text()
    cas = next(b for b in jobs["reference"] if b["title"] == "casscf")
    n = cas["nstate"]
    spectra = [r.split()[1:] for r in reference.splitlines() if r.strip().startswith("CAS_RESULT ")]
    require("Second-order optimization converged." in reference and "ERROR:" not in reference
            and reference.count("METHOD: SAVE_REF") == 1, "Incomplete reference")
    # Unprofiled CPU references have no CAS_RESULT line.
    if spectra or cas.get("casscf_opt", {}).get("profile"):
        require(len(spectra) == 1 and len(spectra[0]) == n and
                all(math.isfinite(float(e)) for e in spectra[0]), "Incomplete reference spectrum")
    rows = []
    for mode in MODES:
        text = (folder/(mode + ".log")).read_text()
        e, states = check_log(text, mode, n, jobs[mode][-1])
        for i, value in enumerate(e):
            rows.append([MODES[mode], i, value, value - e[0], max(r["residual"] for r in states)])
    writer = csv.writer(stream)
    writer.writerow(["contraction", "energy_order", "energy_Eh", "excitation_Eh", "max_T_residual"])
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "report"))
    parser.add_argument("input", type=Path, help="original, explicit CASSCF + XMS energy JSON")
    parser.add_argument("folder", type=Path, help="independent workspace with the required CSF table")
    args = parser.parse_args()
    jobs = inputs(json.loads(args.input.read_text())["bagel"])
    if args.command == "prepare":
        args.folder.mkdir(parents=True, exist_ok=True)
        for name in ("ref.archive", *(k+s for k in jobs for s in (".json", ".log"))):
            p = args.folder/name
            require(not p.exists() and not p.is_symlink(), f"Already present: {p}")
        for name, steps in jobs.items():
            with (args.folder/(name + ".json")).open("x") as f:
                json.dump({"bagel": steps}, f, indent=2)
                f.write("\n")
    else:
        for name, steps in jobs.items():
            require(json.loads((args.folder/(name + ".json")).read_text()) == {"bagel": steps},
                    f"Input differs from prepared {name} job")
        report(args.folder, jobs, sys.stdout)


if __name__ == "__main__":
    main()
