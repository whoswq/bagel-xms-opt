"""Summarize success and failure counts without removing incomplete or failed jobs."""
from pathlib import Path
import argparse
import csv
import json


def summarize(path):
    d = json.loads(path.read_text())
    pairs = list(d["comparisons"].values())
    records = list(d["samples"].values())
    ops = [r for sample in records for r in sample["device"]]
    transforms = [r for sample in records for xs in sample["smith_transform"].values() for r in xs]
    repeats = [v for g in d["repeat"].values() for v in g["compared_to_first"]]
    complete = [p for p in pairs if "vector_counts" in p]
    vectors, failed, absolute = [sum(p["vector_counts"][i] for p in complete) for i in range(3)]
    def maximum(arr):
        return max(arr,default=None)
    return dict(group=path.stem, runs=len(records), invalid_runs=sum(bool(x["errors"]) for x in records),
                pairs=len(pairs), failed_pairs=sum(bool(p["failed"]) for p in pairs),
                repeats=len(repeats), failed_repeats=sum(bool(p["failed"]) for p in repeats),
                vectors=vectors, failed_vectors=failed, abs_fallback=absolute,
                max_energy_Eh=maximum(v for p in complete for v in p["spectrum_error"]),
                max_gradient=maximum(v for p in complete for v in p["max_by_vector"][:2]),
                max_coupling=maximum(v for p in complete for v in p["max_by_vector"][2:]),
                op_calls=sum(r["calls"] for r in ops), op_checks=sum(r["checked"] for r in ops),
                op_failed=sum(r["failed"] for r in ops), op_abs_fallback=sum(r["abs_fallback"] for r in ops),
                transform_checks=sum(r.get("checked",0) for r in transforms),
                transform_failed=sum(r.get("failed",0) for r in transforms),
                transform_abs_fallback=sum(r.get("abs_fallback",0) for r in transforms))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    rows = [summarize(f) for f in sorted(a.reports.glob("*.json"))]
    if not rows:
        raise ValueError("No audited reports in this directory")
    with a.output.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
