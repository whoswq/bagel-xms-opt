"""Repeat the LiH displacement checks with the same thresholds as the chain pair."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import inputs

BOHR_ANGSTROM = 0.52917721067


def run(binary, directory, job):
    directory.mkdir()
    (directory / "input.json").write_text(json.dumps(job, indent=2))
    with (directory / "driver.log").open("w") as out:
        subprocess.run([binary, "input.json"], cwd=directory, check=True, stdout=out,
                       stderr=subprocess.STDOUT, timeout=180)
    text = (directory / "driver.log").read_text()
    if "ERROR:" in text or "Convergence not reached" in text:
        raise RuntimeError(f"Solver failure in {directory.name}")
    return text


def displace(binary, directory, job, step):
    energies = []
    for direction in (1, -1):
        changed = deepcopy(job)
        atoms = changed["bagel"][0]["geometry"]
        if atoms[1]["atom"] != "H" or not changed["bagel"][0]["angstrom"]:
            raise ValueError("Expected LiH input in angstroms")
        atoms[1]["xyz"][2] += direction * step * BOHR_ANGSTROM
        log = run(binary, directory / str(direction), changed)
        values = re.findall(r"^CAS_SPECTRUM (.*)$", log, re.M)
        if "Second-order optimization converged." not in log or len(values) != 4 or len(set(values)) != 1:
            raise ValueError("Missing or inconsistent displaced energies")
        energies.append(list(map(float, values[0].split())))
    slopes = [(a-b) / (2*step) for a, b in zip(*energies)]
    numerical = deepcopy(job)
    numerical["bagel"][-1] = dict(title="nacme", target=0, target2=1, numerical=True,
                                  nacmtype="full", nproc=1, dx=step,
                                  method=job["bagel"][-1]["method"])
    folder = directory / "nac"
    text = run(binary, folder, numerical)
    detail = (folder / "finite.log").read_text()
    if ("NACME calculated with finite difference" not in text or
            text.count("Finite difference evaluation") != 6 or
            detail.count("Second-order optimization converged.") != 12 or
            "Convergence not reached" in detail or "ERROR:" in detail):
        raise ValueError("Numerical NAC incomplete")
    lines = text.split("* Nuclear energy gradient")[-1]
    coupling = list(map(float, re.findall(r"^\s+[xyz]\s+([-+.0-9eE]+)\s*$", lines, re.M)[:6]))
    if len(coupling) != 6 or len(slopes) != 2:
        raise ValueError("Missing Cartesian components")
    return dict(step_bohr=step, energies_Eh=energies, slopes=slopes, d01=coupling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("chain_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.chain_report.read_text())
    job = inputs(report)["lih-xms-host"]
    args.output.mkdir()
    entries = []
    for step in (0.001, 0.0005):
        target = args.output / str(step)
        target.mkdir()
        row = displace(args.binary.resolve(), target, job, step)
        for mode in ("host", "chain"):
            vectors = report["samples"][f"lih-xms-{mode}.1"]["vectors"]
            phase = 1 if sum(x*y for x, y in zip(vectors[2], row["d01"])) >= 0 else -1
            diff = [x-phase*y for x, y in zip(vectors[2], row["d01"])]
            row[mode] = dict(abs_gradient_Hz=[abs(v[5]-x) for v,x in zip(vectors[:2],row["slopes"])],
                             phase=phase, atom_error_d01=[math.hypot(*diff[i:i+3]) for i in (0,3)])
        entries.append(row)
    (args.output / "finite_lih.json").write_text(json.dumps(entries, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
