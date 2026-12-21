"""Recalculate all figures and table entries from exported norms and scalar records."""
import csv
import json
from decimal import Decimal as D
from math import isfinite, hypot, isclose, ulp
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
inputs, out = root / "inputs", root / "results"
out.mkdir(exist_ok=True)
tol, etol, u = 1e-12, 1e-10, 2.0**-53


def read(key):
    return json.loads((inputs / (key + ".json")).read_text())


def write(key, records):
    with (out / (key + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def check(test, detail):
    if not test:
        raise ValueError(detail)


def sci(x, digits=3):
    if x == 0:
        return "0"
    a, b = f"{x:.{digits}e}".split("e")
    return a + r"\times 10^{" + str(int(b)) + "}"


def texfile(name, rows):
    body = "".join(" & ".join(row) + r" \\" + "%\n" for row in rows)
    (out / (name + ".tex")).write_text("\\newcommand{\\" + name + "Rows}{%\n" + body + "}\n")


def status(err, scale):
    return int(err > tol * max(1, scale)), int(tol * scale < err <= tol)


check("precision/columns.csv" in read("sources"), "missing column source")
with (inputs / "columns.csv").open() as f:
    allcols = list(csv.DictReader(f))
systems, runs, controls, setup = map(read, ("molecules", "runs", "controls", "setup"))
check(len(allcols) == 192 and set(systems) == {"TPE", "Oxazole"}, "systems")
native = ["cpu_fp64", "gpu_fp64"]
mods = ["ozaki" + str(i) for i in range(12, 21, 2)]
methods = native + mods + ["gpu_compensated"]
summary, paired, sweep, estimates, columns, pooled = [], [], [], [], [], []
for system, mol in systems.items():
    rows = [r for r in allcols if r["system"] == system]
    n, q = mol["n"], mol["q"]
    anchors = [(n - 1) * i // 32 for i in range(1, 33)]
    check(
        [(int(r["mu"]), int(r["nu"])) for r in rows]
        == [(a, b) for b in anchors for a in (b, b - 1, b // 2)],
        "sample order",
    )

    def field(k):
        values = [float(row[k]) for row in rows]
        check(all(isfinite(v) and v >= 0 for v in values), k)
        return values

    ref, mag = field("ref_norm"), field("absolute_product_norm")
    nz = [j for j, x in enumerate(ref) if x > 0]
    gamma = (q - 1) * 2.0**-113 / (1 - (q - 1) * 2.0**-113)
    rho = [u / (1 - u) * x + gamma * y for x, y in zip(ref, mag)]
    block_rho = u / (1 - u) * hypot(*ref) + gamma * hypot(*mag)
    e = {m: field(m + "_error") for m in methods}
    a = {m: field(m + "_norm") for m in methods}
    for i, r in enumerate(rows):
        item = dict(
            system=system,
            mu=r["mu"],
            nu=r["nu"],
            chi=mag[i] / ref[i] if ref[i] else "",
            unit_scale=u * mag[i] / ref[i] if ref[i] else "",
            rho=rho[i],
        )
        for m in methods:
            item[m + "_rel"] = e[m][i] / ref[i] if ref[i] else ""
            item[m + "_eta"] = e[m][i] / (u * mag[i]) if mag[i] else ""
        columns.append(item)
    for m in methods:
        v = e[m]
        for j in set(range(96)) - set(nz):
            check(v[j] == a[m][j] == 0, "nonzero result on a zero column")
        f, b = zip(*(status(x, max(y, z)) for x, y, z in zip(v, ref, a[m])))
        err, scale = hypot(*v), max(hypot(*ref), hypot(*a[m]))
        mf, mb = status(err, scale)
        stats = dict(
            nonzero=len(nz),
            failed=sum(f),
            abs_fallback=sum(b),
            matrix_failed=mf,
            matrix_abs_fallback=mb,
            matrix_error=err,
            matrix_scale=scale,
            max_column=max(v),
        )
        old = mol["methods"][m]
        check(all(isclose(old[k], x, rel_tol=1e-12) for k, x in stats.items()), (system, m))
        summary.append(
            dict(
                system=system,
                method=m,
                **stats,
                relative=err / hypot(*ref),
                wins=sum(v[i] < min(e[t][i] for t in native) for i in nz),
            )
        )
    if system == "TPE":
        sets = [{j for j in range(96) if status(e[m][j], max(ref[j], a[m][j]))[0]} for m in native]
        check(
            len(sets[0] & sets[1]) == 44 and set(range(0, 96, 3)) <= sets[1], "native failure overlap"
        )
        check(
            [(rows[i]["mu"], rows[i]["nu"]) for i in range(96) if not ref[i]]
            == [("206", "412"), ("230", "461"), ("254", "509")],
            "zero indices",
        )
    for m in native:
        conservative = [(e[m][j] - rho[j]) / (e["ozaki18"][j] + rho[j]) for j in nz]
        estimates.append(
            dict(
                system=system,
                method=m,
                chi_F=hypot(*mag) / hypot(*ref),
                u_chi_F=u * hypot(*mag) / hypot(*ref),
                rho=block_rho,
                ratio=hypot(*e[m]) / hypot(*e["ozaki18"]),
                lower_ratio=(hypot(*e[m]) - block_rho) / (hypot(*e["ozaki18"]) + block_rho),
                min_column_lower_ratio=min(conservative),
            )
        )
    # For N and O we retained distances to R, not the directions of those errors.
    # Bound the N--O distance for each pair before applying the tolerance.
    for m in native + ["reference"]:
        errs = e.get(m, [0.0] * 96)
        norms = a.get(m, ref)
        bounds = []
        for j, r in enumerate(rows):
            o = e["ozaki18"][j]
            lo, hi = abs(errs[j] - o), errs[j] + o
            scale = max(norms[j], a["ozaki18"][j])
            bounds.append((lo / max(1, scale), hi / max(1, scale)))
            flags = [status(v, scale) for v in [lo, hi]]
            paired.append(
                dict(
                    system=system,
                    method=m,
                    mu=r["mu"],
                    nu=r["nu"],
                    lower=lo,
                    upper=hi,
                    scale=scale,
                    failed_min=flags[0][0],
                    failed_max=flags[1][0],
                    abs_fallback=flags[0][1] if flags[0] == flags[1] else "undetermined",
                )
            )
        for p in range(-15, -9):
            t = 10.0**p
            low = sum(l > t for l, h in bounds)
            high = sum(h > t for l, h in bounds)
            sweep.append(dict(system=system, method=m, tolerance=t, failed_min=low, failed_max=high))
            check(low == high, ("Ambiguous classification", system, m, p))
            if p == -12:
                expected = {"TPE": [45, 45, 0], "Oxazole": [15, 6, 0]}[system][
                    (native + ["reference"]).index(m)
                ]
                check(low == expected, (system, m, low))
for m in methods:
    eta = [c[m + "_eta"] for c in columns if c["chi"]]
    check(len(eta) == 189, m)
    pooled.append(
        dict(
            method=m,
            minimum=min(eta),
            median=median(eta),
            maximum=max(eta),
            wins=sum(r["wins"] for r in summary if r["method"] == m),
        )
    )
check([row["wins"] for row in pooled[2:7]] == [0, 91, 189, 189, 189], "modulus sweep")
write("methods", summary)
write("column_errors", columns)
write("reference_bounds", paired)
reference_counts = []
for system in systems:
    for m in native + ["reference"]:
        v = [r for r in paired if r["system"] == system and r["method"] == m]
        check(
            all(r["failed_min"] == r["failed_max"] and type(r["abs_fallback"]) == int for r in v),
            "bounds",
        )
        reference_counts.append(
            dict(
                system=system,
                reference=m,
                failed=sum(r["failed_min"] for r in v),
                abs_fallback=sum(r["abs_fallback"] for r in v),
            )
        )
write("reference_counts", reference_counts)
write("sweep", sweep)
write("rounding", estimates)
write("normalized", pooled)
labels = ["CPU FP64", "GPU FP64"] + ["Ozaki II, " + m[5:] for m in mods] + ["GPU compensated"]
tab = []
for m, label in zip(methods, labels):
    row = [label]
    for s in ["TPE", "Oxazole"]:
        (v,) = [t for t in summary if t["system"] == s and t["method"] == m]
        row.extend(["$" + sci(v["relative"]) + "$", str(v["failed"]), str(v["abs_fallback"])])
    tab.append(row)
texfile("methods", tab)

check(
    not any(setup["gpu_options"][k] for k in ("ozaki2", "adaptive_precision", "reference_metric")),
    "native GPU switches",
)
check(setup["hf"]["thresh"] == etol, "SCF threshold")
check(len(runs) == 30, "incomplete archive")
for k, v in runs.items():
    check(
        v["iterations"] == 23 and isfinite(v["energy"]) and 0 <= v["residual"] < setup["hf"]["thresh"],
        k,
    )
for i in (1, 2, 3):
    v = runs[f"device-{i}"]
    check(
        v["moduli"] == "18/12/12"
        and v["spectral"]["steps"] == 2
        and v["spectral"]["correction_moduli"] == 20
        and v["spectral"]["final"] <= tol,
        f"device-{i}",
    )


def energy(k):
    return runs[k]["energy"]


def diff(i, j):
    return energy(i) - energy(j)


groups = {
    "cpu": ["cpu"],
    "spectral": ["spectral"],
    "native": [f"native-{i}" for i in (1, 2, 3)],
    "device": [f"device-{i}" for i in (1, 2, 3)],
    "compensated": ["compensated"],
    "gpu": ["gpu", "gpu2", "gpu3"],
    "shared": [f"shared-{i}" for i in (1, 2, 3)],
}
main = []
for name, group in groups.items():
    check(len(set(energy(k) for k in group)) == 1, name)
    times = [runs[k]["times_s"]["hf"] for k in group]
    r = runs[group[0]]
    main.append(
        dict(
            method=name,
            repeats=len(group),
            energy=r["energy"],
            residual=r["residual"],
            iterations=r["iterations"],
            seconds=median(times),
            minimum=min(times),
            maximum=max(times),
        )
    )
write("calculations", main)
texfile(
    "scf",
    [
        [
            name,
            f"${v['energy']:.14f}$",
            str(v["iterations"]),
            "$" + sci(v["residual"]) + "$",
            f"{v['seconds']:.2f}",
        ]
        for name, v in zip(["CPU FP64", "CPU spectral", "GPU FP64", "GPU spectral"], main[:4])
    ],
)
comparison = []
for gpu in ["native", "device", "gpu", "shared"]:
    for cpu in ["cpu", "spectral", "compensated"]:
        delta = [diff(k, cpu) for k in groups[gpu]]
        comparison.append(
            dict(
                gpu=gpu,
                cpu=cpu,
                signed_Eh=delta[0],
                abs_Eh=abs(delta[0]),
                failed=sum(abs(x) > etol for x in delta),
                abs_fallback=0,
                repeats=len(delta),
            )
        )
write("comparisons", comparison)
check([t["failed"] for t in comparison[:6]] == [3, 3, 3, 3, 0, 3], "energy classifications")
traces, counts = [], []
for label, left, right in [
    ("native", "cpu", "native-1"),
    ("spectral", "spectral", "device-1"),
    ("symmetric", "compensated", "gpu"),
    ("historical", "cpu", "before"),
]:
    x, y = [controls["intermediate_Eh"][k] for k in (left, right)]
    check(len(x) == len(y) == 22, label)
    series = []
    for i, (a, b) in enumerate(zip(map(D, x), map(D, y))):
        t = max(D("1e-12"), D("1e-10") * max(abs(a), abs(b)))
        series.append(
            dict(
                pair=label,
                step=i,
                delta=b - a,
                tolerance=t,
                flag=int(abs(b - a) > t),
                near_boundary=int(abs(abs(b - a) - t) <= D("1e-8")),
            )
        )
    traces.extend(series)
    counts.append(
        dict(
            pair=label,
            max_abs_Eh=max(abs(y["delta"]) for y in series),
            flagged=sum(t["flag"] for t in series),
            uncertain=sum(t["near_boundary"] for t in series),
            final_signed_Eh=diff(right, left),
        )
    )
check([(t["flagged"], t["uncertain"]) for t in counts[:3]] == [(22, 0), (0, 0), (1, 0)], "SCF flags")
write("trajectories", traces)
write("diagnostics", counts)

metric = read("metric")
defects = metric["independent_residual"]
for r in [*metric["gram"], *defects.values()]:
    check(
        isfinite(r["error"])
        and r["relative"] > 0
        and status(r["error"], r["error"] / r["relative"]) == (r["failed"], r["abs_fallback"]),
        r,
    )
write("gram", metric["gram"])
write("defects", [dict(case=k, **v) for k, v in defects.items()])
check([v["failed"] for v in defects.values()] == [1, 1, 0, 0], "whitening check")
write(
    "paths",
    [
        dict(
            case=k,
            delta=abs(diff(k, "spectral")),
            failed=int(abs(diff(k, "spectral")) > etol),
            abs_fallback=0,
        )
        for k in ["fp", "g18", "g20", "shared-1", "device-1", "v1/ondev", "s20", "on20"]
    ],
)
panel = {k: median(x) for k, x in setup["panel"]["panel_ms"].items()}
probe = controls["probe_Eh"]
sub = read("subspaces")
for name, k in zip(
    ["cpu-fp64", "gpu-fp64", "cpu-high", "gpu-high"], ["cpu", "native-1", "spectral", "device-1"]
):
    check(sub["exports"][name]["energy_Eh"] == energy(k), name)
fixed = list(map(D, controls["fixed_electronic_Eh"]))
derived = dict(
    panel_ms=panel,
    panel_speedup=panel["fp64_ms"] / panel["reuse_ms"],
    module_speedup=main[2]["seconds"] / main[3]["seconds"],
    occupied_jk_seconds={
        "native": median(runs[x]["times_s"]["jk_occupied"] for x in groups["native"]),
        "spectral": median(runs[x]["times_s"]["jk_occupied"] for x in groups["device"]),
    },
    occupied_sines=sub["pairs"],
    native_ulp=ulp(energy("cpu")),
    native_separation_in_ulps=diff("native-1", "cpu") / ulp(energy("cpu")),
    spectral_kappa=setup["lambda_max_approx"] / runs["fp"]["metric"]["first_kept"],
    fixed_orbital_delta=str(fixed[1] - fixed[0]),
    frozen_minus_compensated=float(setup["frozen_total_Eh"]) - energy("compensated"),
    shift={
        a + " to " + b: diff(b, a)
        for a, b in [
            ("cpum", "test-cplain"),
            ("before", "after"),
            ("compensated", "spectral"),
            ("gpu", "device-1"),
            ("shared-1", "device-1"),
            ("device-1", "on20"),
            ("g18", "g20"),
        ]
    },
    step_zero={
        a + " to " + b: probe[b] - probe[a]
        for a, b in [("tagpu", "taoz"), ("tam14", "taoz14"), ("tagpu", "tam14"), ("taoz", "taoz14")]
    },
)
(out / "checks.json").write_text(json.dumps(derived, indent=2, allow_nan=False) + "\n")
print("Checked 192 columns and 30 converged records. All plotted rejection counts resolved.")
