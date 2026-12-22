"""Rebuild the historical diagnostic tables from an explicit external archive."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
GROUPS = """
beforechain4 beforedf4 beforesafe4 blocktime checkbatch checked example02 final4
finalbatch finalchain finaldf finallow first fixhost fixloose fixtight fullaudit
hostonly initial isono_effective isono_metric isono_z isoonly_effective isoz_only
large oldful profile8 release01 release02 resitest ring rsmall second separate
time8 timeful tiny waterr
""".split()


def write_csv(path, data):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def rows(path, result):
    for name, pair in result["comparisons"].items():
        trial = result["samples"].get(name, {})
        energies = pair.get("spectrum_error", []) + pair.get("reference_error", [])
        for group in pair.get("energy", {}).values():
            energies.extend(group["errors_Eh"])
        vectors = pair.get("max_by_vector", [])
        half = len(vectors) // 2
        counts = pair.get("vector_counts", [0, 0, 0])
        ops = trial.get("device", []).copy()
        for kind in ("smith_resident", "smith_transform"):
            for group in trial.get(kind, {}).values():
                ops.extend(group)
        coverage = trial.get("resident_coverage", {})
        checked_z = trial.get("native_host_checks") or trial.get("determinant_checks") or trial.get("true_residuals", [])
        yield dict(group=path.stem, sample=name, passed=int(not pair["failed"]),
                   reason=" | ".join(dict.fromkeys(pair["failed"])),
                   energies=len(energies), energy_failed=sum(d>1.e-9 for d in energies),
                   max_energy_Eh=max(energies, default=None),
                   vectors=counts[0], failed=counts[1], abs_fallback=counts[2],
                   max_gradient=max(vectors[:half], default=None),
                   max_coupling=max(vectors[half:], default=None),
                   op_checks=sum(r.get("checked", 0) for r in ops),
                   op_failed=sum(r.get("failed", 0) for r in ops),
                   op_abs_fallback=sum(r.get("abs_fallback", 0) for r in ops),
                   resident_states=len(coverage.get("amplitude_states", [])),
                   resident_lambda=len(coverage.get("lambda_accepted", [])),
                   sequential_lambda=int(trial.get("lambda_batch_fallback", False)),
                   z_host=len(checked_z))


def timings(path, result):
    groups = defaultdict(list)
    for name, sample in result["samples"].items():
        groups[name.rsplit(".", 1)[0]].append(sample)
    for name, samples in sorted(groups.items()):
        def stage(tag):
            values = [s.get("timers_s", {}).get(tag, []) for s in samples]
            return round(median(map(sum, values)), 4) if all(values) else None

        repeats = result["repeat"].get(name, {}).get("compared_to_first", [])
        valid = all(not s["errors"] for s in samples)
        yield dict(group=path.stem, mode=name, n=len(samples), complete=int(valid),
                   inconsistent_repeats=sum(bool(r["failed"]) for r in repeats),
                   wall_s=round(median(s["wall_s"] for s in samples), 6) if valid else None,
                   reference_s=stage("Reference calculation"),
                   energy_s=stage("CASPT2 energy evaluation"),
                   lambda_batch_s=stage("lambda_batch"),
                   lambda_other_s=stage("CASPT2 lambda equation"),
                   ci_s=stage("CI derivative contraction"),
                   fused_ci_s=stage("Fused direct4 + CI derivative contraction"),
                   z_s=stage("Z-CASSCF solution"),
                   integrals_s=stage("Gradient integral contraction"))


def collect(archive):
    """Ignore unrelated experiments and keep the first block-Z run only once."""
    pairs, times = [], []
    for group in GROUPS:
        filename = archive / (group + ".json")
        data = json.loads(filename.read_text())
        if data.get("xms_vector_tolerance", data.get("vector_tolerance")) != 1.e-8:
            raise ValueError(f"Unexpected derivative tolerance in {filename.name}")
        first = archive / "tblock8.json"
        if group == "blocktime" and first.exists():
            pilot = json.loads(first.read_text())
            for key in ("samples", "comparisons"):
                subset = {k: v for k, v in data[key].items() if k.endswith(".1")}
                if not subset or subset != pilot[key]:
                    raise ValueError(f"tblock8 {key} differ from blocktime round 1")
        pairs.extend(rows(filename, data))
        times.extend(timings(filename, data))
    return pairs, times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="directory containing the archived audit reports")
    parser.add_argument("--output", type=Path, default=ROOT, help="destination for both CSV files")
    args = parser.parse_args()
    pairs, times = collect(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "pairs.csv", pairs)
    write_csv(args.output / "timings.csv", times)
