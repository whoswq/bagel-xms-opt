"""Recompute paired RHF tests, finite-precision controls and paper tables."""
import csv
from decimal import Decimal
import json
from math import hypot, isclose, isfinite, prod, sqrt
from pathlib import Path
from statistics import median
import products

root = Path(__file__).resolve().parents[1]
results = root / "results"
results.mkdir(exist_ok=True)
labels = dict(oxdz="Ox/D", ox="Ox/aD", napdz="Nap/aD", nap="Nap/aT", tpe="TPE/aD")
data = json.loads((root / "inputs/series.json").read_text())
runs = data["runs"]
trace = []
pairs = []
controls = []
# Real INT8 prefixes in GEMMul8 3.5.7, src/oz2/common/table.hpp.
MODULI = (256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
          223, 217, 211, 199, 197, 193, 191, 181, 179, 173)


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


def eta_stats(case, method, eta):
    return dict(case=case, method=method, nonzero=len(eta), eta_min=min(eta),
                eta_median=median(eta), eta_max=max(eta),
                within_factor_two=sum(0.5 <= x <= 2 for x in eta))


def triangle_counts(case, method, panel):
    """Classify O vs N using distances to H, then check each direct measurement."""
    rejected = accepted = 0
    for i, (en, eo) in enumerate(zip(panel[method + "_high_error"], panel["ozaki18_high_error"])):
        t = products.TOL * max(1., panel[method + "_norm"][i], panel["ozaki18_norm"][i])
        reject, accept = abs(en - eo) > t, en + eo <= t
        check(reject or accept, f"Unresolved distance {case} {method} {i}")
        check(reject == (panel[method + "_vs_ozaki18"][i] > t), f"Direct distance {case} {method} {i}")
        if case == "tpe" and method == "gpu_fp64":
            # Same indices for the two sets of 45 rejections, despite different comparators.
            t_high = products.TOL * max(1., panel[method + "_norm"][i], panel["high_norm"][i])
            check(reject == (en > t_high), f"TPE GPU vs H decision at column {i}")
        rejected += reject
        accepted += accept
    return dict(lower_reject=rejected, upper_accept=accepted)


def modulus_scan(case, label, panel, nonzero, cols, gamma):
    """Compare errors before rounding H. T is the ideal fast-mode scaling limit."""
    cpu, gpu = (panel[m + "_high_error"] for m in products.NATIVE)
    rho = [gamma * a for a in panel["absolute_product_norm"]]
    for count in range(12, 21, 2):
        method = f"ozaki{count}"
        row = cols[case, method]
        e = panel[method + "_high_error"]
        smaller = sum(e[i] < min(cpu[i], gpu[i]) for i in nonzero)
        larger = sum(e[i] > max(cpu[i], gpu[i]) for i in nonzero)
        tied = sum(e[i] in (cpu[i], gpu[i]) for i in nonzero)
        check(smaller == int(row["H_wins"]), (case, method, "ordering"))
        lower = min((min(cpu[i], gpu[i]) - rho[i]) / (e[i] + rho[i]) for i in nonzero)
        if count >= 16:
            check(lower > 1 and int(row["H_failed"]) == 0, (case, method, "resolution"))
        if count == 12:
            check(larger == len(nonzero), (case, method, "ordering"))
        limit = prod(MODULI[:count]) - 1
        scale_gain = block_gain = ""
        if count < 20:
            scale_gain = sqrt((prod(MODULI[:count+2]) - 1) / limit)
            block_gain = float(row["H_rel"]) / float(cols[case, f"ozaki{count+2}"]["H_rel"])
        yield dict(case=case, label=label, moduli=count, H_rel=row["H_rel"],
                   relative_to_gpu=float(row["H_rel"])/float(cols[case, "gpu_fp64"]["H_rel"]),
                   nonzero=len(nonzero), smaller_both=smaller, larger_both=larger,
                   between=len(nonzero)-smaller-larger-tied, tied=tied, H_failed=row["H_failed"],
                   min_ratio_est=lower, ideal_T=sqrt(limit / 2),
                   ideal_scale_gain=scale_gain, measured_block_gain=block_gain)


def exact_step_scale(rank, s):
    """Evaluate the exact-arithmetic right side at a measured residual."""
    a = sqrt(rank) * s
    return s * a * (3 + a) / 4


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
energy_gaps = {}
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
    # The native/native comparison changes both implementations. The next
    # three differences use exactly the same GPU endpoint within each case.
    baseline = compare(case, "gpu_vs_cpu_fp64", raw, "gpu")
    spectral = compare(case, "spectral", spec, "gpu")
    both = compare(case, "both_refined", corr, "gpu")
    g = group["gpu"]
    check(g["threads"] == 4 and rank == g["aux"] - (2 if case == "tpe" else 0), case)
    check(g["metric"]["cutoff"] == (1e-10 if case == "nap" else 1e-8), case)
    check(g["moduli"] == "18/12/12" and g["verify_moduli"] == 14 and
          g["metric"]["method"] == "spectral" and g["metric"]["source"] == "cuda", case)
    check(all(group[name]["threads"] == int(threads) for name in (raw, spec, corr)), case)
    check(abs(spectral) < abs(baseline) and abs(both) < abs(baseline), case)
    energy_gaps[case] = dict(
        gpu_key=case + "-gpu", cpu_threads=int(threads), gpu_Eh=g["energy"],
        cpu_fp64_Eh=group[raw]["energy"], cpu_spec_Eh=group[spec]["energy"],
        cpu_refined_Eh=group[corr]["energy"], fp64_gap_Eh=abs(baseline),
        spec_gap_Eh=abs(spectral), refined_gap_Eh=abs(both),
        gap_ratio=abs(baseline/spectral), fp64_failed=int(abs(baseline) > 1e-10),
        spec_failed=int(abs(spectral) > 1e-10), refined_failed=int(abs(both) > 1e-10))
    cpu_update = compare(case, "cpu_update", spec, corr)
    gpu_update = compare(case, "gpu_update", "ref0", "refauto")
    compare(case, "gpu_one_update", "ref0", "ref1")
    check(compare(case, "instrumentation", "gpu", "refauto") == 0, case)
    exchange = compare(case, "exchange14", "gpu", "g14")
    projection = compare(case, "projection20", "gpu", "g20")
    if case == "nap":
        compare(case, "gpu_vs_cpu_fp64_8", "cpu8", "gpu")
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
    check(cpu[-1]["internal"] <= 1e-12 and cpu[-1]["relative"] < 1e-12, case)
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
                         cpu_internal_after=cpu[-1]["internal"],
                         gpu_before=gpu[0]["residual"], gpu_one=gpu[1]["residual"],
                         gpu_after=gpu[-1]["residual"],
                         exact_step1_est=exact_step_scale(rank, gpu[0]["residual"]),
                         exact_step2_est=exact_step_scale(rank, gpu[1]["residual"]) if len(gpu) > 2 else "",
                         native_abs_Eh=abs(native),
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
scales = []
unit = 2.0**-53
pooled = {m: [] for m in products.NATIVE + [f"ozaki{k}" for k in range(12, 21, 2)]}
benchmarks, benchmark_rows, columns, scan = [], [], [], []
for case, label in labels.items():
    cpu, gpu, oz, high = [cols[case, m] for m in ("cpu_fp64", "gpu_fp64", "ozaki18", "ozaki20")]
    check(int(oz["n"]) == runs[case + "-gpu"]["n"], case)
    check(oz["H_wins"] == oz["nonzero"] and int(oz["H_failed"]) == 0, case)
    q = runs[case + "-gpu"]["aux"]
    u = (q - 1) * 2.0**-113
    # Normalize each distance using both norms as in the paper.
    d_native = float(cpu["direct_abs"]) / max(1., float(oz["Y_norm"]), float(cpu["Y_norm"]))
    d_high = float(oz["H_abs"]) / max(1., float(oz["Y_norm"]), float(oz["H_norm"]))
    check((d_native <= 1e-12) == bool(int(cpu["direct_matrix_passed"])), case)
    check((d_high <= 1e-12) == bool(int(oz["H_matrix_passed"])), case)
    gaps = energy_gaps[case]
    benchmarks.append(dict(case=case, label=label, d_native=d_native, d_high=d_high, **gaps))
    benchmark_rows.append([label, '$' + format(gaps["gpu_Eh"], ".14f") + '$',
                           sci(gaps["fp64_gap_Eh"]), sci(gaps["spec_gap_Eh"]),
                           format(gaps["gap_ratio"], ".1f" if gaps["gap_ratio"] < 100 else ".0f")])
    n, mode = products.CASES[case]
    panel = products.load(root / "inputs/products" / (case + ".csv.gz"), n, mode)
    hnorm, absolute = panel["high_norm"], panel["absolute_product_norm"]
    nonzero = [i for i, h in enumerate(hnorm) if h]
    scan.extend(modulus_scan(case, label, panel, nonzero, cols, u/(1-u)))
    diagonal = [i for i, (mu, nu) in enumerate(products.pairs(n, mode)) if mu == nu]
    scale_F = unit * float(oz["chi_F"])
    for method, pool in pooled.items():
        err = panel[method + "_high_error"]
        eta = [err[i] / (unit * absolute[i]) for i in nonzero]
        pool.extend(eta)
        row = cols[case, method]
        # The quadratic weights are ||H_j||^2 / ||H||_F^2. Screened zeros
        # contribute nothing to either sum but still enter the threshold test.
        weighted = sum((hnorm[i] / float(row["H_norm"]))**2 * (err[i] / hnorm[i])**2
                       for i in nonzero)
        check(isclose(weighted, float(row["H_rel"])**2, rel_tol=1e-12), (case, method))
        counts = dict(lower_reject="", upper_accept="")
        if method in products.NATIVE:
            counts = triangle_counts(case, method, panel)
            check(counts["lower_reject"] == int(row["direct_failed"]), (case, method))
        scales.append(dict(**eta_stats(case, method, eta), u_chi_F=scale_F, qu_chi_F=q*scale_F,
                           eta_F=float(row["H_rel"])/scale_F,
                           diagonal_error_share=(hypot(*(err[i] for i in diagonal))/hypot(*err))**2,
                           **counts))
    for i, (mu, nu) in enumerate(products.pairs(n, mode)):
        h = panel["high_norm"][i]
        if not h:
            continue
        chi = panel["absolute_product_norm"][i] / h
        bound = u/(1-u)*chi
        errors = {m: panel[m + "_high_error"][i]/h for m in ("cpu_fp64", "gpu_fp64", "ozaki18")}
        # Triangle inequality with the estimated accumulation bound for H.
        lower = (min(errors["cpu_fp64"], errors["gpu_fp64"]) - bound)/(errors["ozaki18"] + bound)
        check(lower > 1, f"Unresolved column {case} {mu} {nu}")
        columns.append(dict(case=case, mu=mu, nu=nu, chi=chi, scale=unit*chi,
                            **errors, H_bound_rel_est=bound, min_ratio_est=lower))
    resolution.append(dict(case=case, q=q, chi_F=float(oz["chi_F"]),
                           H_bound_rel_est=u / (1-u) * float(oz["chi_F"]),
                           rounding_rel=float(oz["rounding_rel"]),
                           gain18_to20_H=float(oz["H_rel"]) / float(high["H_rel"]),
                           gain18_to20_R=float(oz["R_rel"]) / float(high["R_rel"]),
                           excess20=float(high["H_rel"]) / float(oz["rounding_rel"])-1))
    product_rows.append([label, sci(scale_F)] + [sci(r["H_rel"]) for r in (cpu, gpu, oz, high)]
                        + [cpu["direct_failed"], gpu["direct_failed"]])
for method, pool in pooled.items():
    check(len(pool) == len(columns), method)
    scales.append(eta_stats("pooled", method, pool))
write("scales", scales)
table("products", product_rows)
write("resolution", resolution)
check(len(columns) == sum(int(cols[c, "ozaki18"]["nonzero"]) for c in labels), "Column coverage")
check([b["case"] for b in benchmarks if b["fp64_failed"]] == ["napdz", "nap", "tpe"],
      "Recheck the reference-dependent decisions")
check(not any(b["spec_failed"] or b["refined_failed"] for b in benchmarks), "Spectral comparison")
write("benchmark", benchmarks)
table("benchmark", benchmark_rows)
write("whitening", columns)
write("modulus_scan", scan)

# Separate, earlier TPE controls. Keep each GPU energy fixed along its row.
with (results / "comparisons.csv").open() as f:
    earlier = {(r["gpu"], r["cpu"]): float(r["abs_Eh"]) for r in csv.DictReader(f)}
table("crosscheck", [[label] + [sci(earlier[k, x]) for x in ("cpu", "compensated", "spectral")]
                     for label, k in (("Symmetric", "gpu"), ("Spectral", "device"))])
print(f"Verified {len(runs)} SCF records, {len(pairs)} comparisons and {len(trace)} steps.")
