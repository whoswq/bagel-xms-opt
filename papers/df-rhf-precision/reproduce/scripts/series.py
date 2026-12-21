"""Recompute paired RHF tests, finite-precision controls and paper tables."""
import csv
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path

root = Path(__file__).resolve().parents[1]
results = root / "results"
results.mkdir(exist_ok=True)
labels = dict(oxdz="Ox/D", ox="Ox/aD", napdz="Nap/aD", nap="Nap/aT", tpe="TPE/aD")
data = json.loads((root / "inputs/series.json").read_text())
runs = data["runs"]
trace = []
pairs = []
controls = []


def check(ok, what):
    if not ok:
        raise ValueError(what)


def write(name, rows):
    with (results / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(name, rows):
    with (results / (name + ".tex")).open("w") as f:
        print("\\newcommand{\\" + name + "Rows}{%", file=f)
        for row in rows:
            print(" & ".join(row) + r" \\%", file=f)
        print("}", file=f)


def sci(x, digits=2):
    if not float(x):
        return "0"
    m, e = f"{float(x):.{digits}e}".split("e")
    return rf"\sci{{{m}}}{{{int(e)}}}"


def compare(case, kind, left, right):
    a, b = (runs[case + "-" + k] for k in (left, right))
    delta = b["energy"] - a["energy"]
    steps = []
    # Compare printed energies only over common preconvergence steps.
    for i, (x, y) in enumerate(zip(a["steps"][:-1], b["steps"][:-1])):
        x, y = Decimal(str(x)), Decimal(str(y))
        rel = Decimal("1e-10") * max(abs(x), abs(y))
        tol = max(rel, Decimal("1e-12"))
        steps.append(dict(case=case, pair=kind, step=i, signed_Eh=y-x, tolerance=tol,
                          flag=int(abs(y-x) > tol), uncertain=int(abs(abs(y-x)-tol) <= Decimal("1e-8"))))
    trace.extend(steps)
    pairs.append(dict(case=case, pair=kind, left=left, right=right, signed_Eh=delta,
                      abs_Eh=abs(delta), failed_paper=int(abs(delta) > 1e-10),
                      abs_fallback=0,
                      initial_signed_Eh=b["initial"]-a["initial"],
                      steps=len(steps), max_step_Eh=max(abs(s["signed_Eh"]) for s in steps),
                      flagged=sum(s["flag"] for s in steps), uncertain=sum(s["uncertain"] for s in steps)))
    return delta


check(len(runs) == 77 and set(labels) == set(data["molecules"]), "Unexpected campaign")
for key, a in runs.items():
    check(a["iterations"] == len(a["steps"]) and 1 < a["iterations"] <= 100, key)
    check(0 <= a["residual"] < 1e-10, key)
    check(all(isfinite(x) for x in [a["energy"], a["initial"], *a["steps"]]), key)
    check(abs(a["steps"][0]-a["initial"]) <= 5.1e-9 and
          abs(a["steps"][-1]-a["energy"]) <= 5.1e-9, key)

energy_rows = []
for case, label in labels.items():
    group = {k.split("-", 1)[1]: v for k, v in runs.items() if k.startswith(case + "-")}
    threads = "8" if case == "tpe" else "4"
    raw, spec, corr = [k + threads for k in ("cpu", "spec", "corr")]
    auto = group["refauto"]
    rank = auto["metric"]["n"] - auto["metric"]["removed"]
    check(group["gpu"]["orbital_moduli"] == (18 if case in ("nap", "tpe") else 0), case)
    check(group["gpu"]["precision"]["accepted"] == (4 if case.startswith("ox") else 3), case)
    for key, run in group.items():
        check((run["n"], run["aux"], run["nocc"]) == (auto["n"], auto["aux"], auto["nocc"]), key)
        if run.get("metric"):
            check(run["metric"]["n"] - run["metric"]["removed"] == rank, key)
        for i, s in enumerate(run.get("refinement", [])):
            check(s["rank"] == rank and s["step"] == i, key)
    for backend in ("gpu", "native"):
        for idx in (2, 3):
            compare(case, f"{backend}_repeat{idx}", backend, f"{backend}-{idx}")
    native = compare(case, "native", raw, "native")
    spectral = compare(case, "spectral", spec, "gpu")
    both = compare(case, "both_refined", corr, "gpu")
    cpu_update = compare(case, "cpu_update", spec, corr)
    gpu_update = compare(case, "gpu_update", "ref0", "refauto")
    compare(case, "gpu_one_update", "ref0", "ref1")
    check(compare(case, "instrumentation", "gpu", "refauto") == 0, case)
    exchange = compare(case, "exchange14", "gpu", "g14")
    projection = compare(case, "projection20", "gpu", "g20")
    if case == "nap":
        for path in ("cpu", "spec", "corr"):
            compare(case, path + "_threads", path + "4", path + "8")
            compare(case, path + "_8_gpu", path + "8", "native" if path == "cpu" else "gpu")
        for idx in (2, 3):
            compare(case, f"cpu4_repeat{idx}", raw, f"cpu4-{idx}")
            compare(case, f"cpu8_repeat{idx}", "cpu8", f"cpu8-{idx}")

    cpu = group[corr]["refinement"]
    gpu = auto["refinement"]
    ex = auto["exchange"]
    check(ex["after_converged"] and ex["iteration"] == auto["iterations"] - 1, case)
    check(ex["after_energy"] == auto["energy"] and ex["after_residual"] == auto["residual"], case)
    check(ex["before_residual"] < 1e-10 and gpu[-1]["residual"] <= 1e-12, case)
    check(cpu[-1]["relative"] <= 1e-12, case)
    check([s["residual"] for s in gpu[:2]] ==
          [group[k]["refinement"][-1]["residual"] for k in ("ref0", "ref1")], case)
    switch = ex["after_energy"] - ex["before_energy"]
    repeats = {}
    for k in ("native", "gpu"):
        launches = [group[k + suffix] for suffix in ("", "-2", "-3")]
        energies = [v["energy"] for v in launches]
        repeats[k + "_spread_Eh"] = max(energies) - min(energies)
    counts = {v["iterations"] for v in group.values()}
    check(len(counts) == 1, f"Report separate iteration counts for {case}")
    check(max(repeats.values()) == 0, f"Report measured GPU spreads for {case}")
    controls.append(dict(case=case, label=label, rank=rank, iterations=auto["iterations"],
                         max_residual=max(v["residual"] for v in group.values()),
                         cpu_before=cpu[0]["relative"], cpu_after=cpu[-1]["relative"],
                         gpu_before=gpu[0]["residual"], gpu_one=gpu[1]["residual"],
                         gpu_after=gpu[-1]["residual"], native_abs_Eh=abs(native),
                         spectral_abs_Eh=abs(spectral), both_refined_abs_Eh=abs(both),
                         cpu_update_Eh=cpu_update, gpu_update_Eh=gpu_update,
                         switch_Eh=switch, exchange14_Eh=exchange, projection20_Eh=projection, **repeats))
    energy_rows.append([label, str(auto["iterations"]), sci(cpu_update), sci(gpu_update),
                        sci(switch, 3), sci(exchange), sci(projection)])

write("series", controls)
write("pairs", pairs)
write("steps", trace)
table("series", energy_rows)

with (results / "products.csv").open() as f:
    cols = {(r["case"], r["method"]): r for r in csv.DictReader(f)}
product_rows = []
resolution = []
for case, label in labels.items():
    cpu, gpu, oz, high = [cols[case, m] for m in ("cpu_fp64", "gpu_fp64", "ozaki18", "ozaki20")]
    check(int(oz["n"]) == runs[case + "-gpu"]["n"], case)
    check(oz["H_wins"] == oz["nonzero"] and int(oz["H_failed"]) == 0, case)
    q = runs[case + "-gpu"]["aux"]
    u = (q - 1) * 2.0**-113
    resolution.append(dict(case=case, q=q, chi_F=float(oz["chi_F"]),
                           H_bound_rel_est=u / (1-u) * float(oz["chi_F"]),
                           rounding_rel=float(oz["rounding_rel"]),
                           gain18_to20_H=float(oz["H_rel"]) / float(high["H_rel"]),
                           gain18_to20_R=float(oz["R_rel"]) / float(high["R_rel"]),
                           excess20=float(high["H_rel"]) / float(oz["rounding_rel"])-1))
    product_rows.append([label, oz["ncols"]] + [sci(r["H_rel"]) for r in (cpu, gpu, oz, high)]
                        + [cpu["direct_failed"], gpu["direct_failed"]])
table("products", product_rows)
write("resolution", resolution)
print(f"Verified {len(runs)} SCF records, {len(pairs)} comparisons and {len(trace)} steps.")
