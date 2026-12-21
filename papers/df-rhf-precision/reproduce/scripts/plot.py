"""Render paper figures using only the saved CSV tables."""
from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, NullLocator, MultipleLocator

root = Path(__file__).resolve().parents[1]
dest = root / "figures"
dest.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9.4,
        "axes.titlesize": 10.2,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 1.05,
        "pdf.fonttype": 42,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "lines.linewidth": 1.35,
        "lines.markersize": 5.0,
        "lines.markeredgewidth": 1.15,
        "lines.markerfacecolor": "white",
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)
blue = "#185998"
orange = "#bd501d"
green = "#00776d"
violet = "#7c4697"
grey = "#4b5563"


def data(name, **filters):
    with (root / "results" / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]


def numbers(rows, key):
    return [float(r[key]) for r in rows]


def pair(a, b):
    fig = plt.figure(figsize=(7.0, 2.96))
    ax = [fig.add_axes([x / 7.0, 0.57 / 2.96, 2.57 / 7.0, 1.94 / 2.96]) for x in (0.73, 4.29)]
    for i, (p, title) in enumerate(zip(ax, [a, b])):
        p.set_title(("(a)  ", "(b)  ")[i] + title, loc="left", pad=8, fontweight="bold")
        p.tick_params(which="major", length=4)
        p.tick_params(which="minor", length=2.2)
    return fig, *ax


def save(fig, name):
    fig.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(dest / (name + ".png"), dpi=600)
    plt.close(fig)


def logaxis(p, which, low, high, exponents):
    getattr(p, "set_" + which + "scale")("log")
    axis = getattr(p, which + "axis")
    axis.set_ticks([10.0**k for k in exponents])
    axis.set_major_formatter(LogFormatterMathtext())
    axis.set_minor_locator(NullLocator())
    getattr(p, "set_" + which + "lim")(low, high)


def cutoff(p, t):
    p.axhline(t, color=violet, ls=(0, (4, 2.5)), lw=1.1, zorder=0)


def counts(p):
    p.set_ylim(-5, 100)
    p.set_yticks([0, 24, 48, 72, 96])
    p.set_ylabel("Columns rejected (of 96)")


fig, l, r = pair("TPE whitening", "TPE total energy")
for key, lab, col, mk in [
    ("cpu_fp64", "CPU FP64", orange, "s"),
    ("gpu_fp64", "GPU FP64", blue, "o"),
    ("reference", "Rounded binary128", green, "^"),
]:
    v = data("sweep", system="TPE", method=key)
    l.plot(
        numbers(v, "tolerance"),
        numbers(v, "failed_min"),
        marker=mk,
        color=col,
        label=lab,
        ms=6.3 if mk == "s" else 4.1,
        ls="--" if mk == "s" else "-",
    )
logaxis(l, "x", 5e-16, 2e-10, range(-15, -9))
counts(l)
l.set_xlabel("Column tolerance parameter")
l.legend(loc="upper right", borderaxespad=0.3, handlelength=1.55)
l.annotate("45", (1e-12, 45), xytext=(-6, -14), textcoords="offset points", weight="bold")
for gpu, x in [("native", 0), ("device", 1)]:
    y = [float(data("comparisons", gpu=gpu, cpu=c)[0]["abs_Eh"]) for c in ("cpu", "spectral")]
    r.plot([x - 0.1, x + 0.1], y, color="#acb4ba", lw=1.5)
    for i, (col, mk, lab) in enumerate([(orange, "s", "CPU FP64"), (green, "^", "CPU spectral")]):
        r.plot(
            x - 0.1 + i * 0.2, y[i], marker=mk, color=col, ms=6.6, ls="", label=lab if not x else None
        )
cutoff(r, 1e-10)
r.set_xlim(-0.5, 1.5)
logaxis(r, "y", 1.3e-12, 2e-6, range(-12, -5))
r.set_xticks([0, 1], ["GPU FP64", "GPU spectral"])
r.set_ylabel(r"$|E_{\mathrm{GPU}}-E_{\mathrm{CPU}}|$ ($E_{\mathrm{h}}$)")
r.legend(loc="lower left", handletextpad=0.25)
save(fig, "reference")

fig, l, r = pair("Tetraphenylethene", "Oxazole")
for p, s in zip([l, r], ["TPE", "Oxazole"]):
    v = [a for a in data("column_errors", system=s) if a["chi"]]
    for m, col, mk, lab in [
        ("cpu_fp64", orange, "s", "CPU FP64"),
        ("gpu_fp64", blue, "o", "GPU FP64"),
        ("ozaki18", green, "^", "Ozaki II, 18"),
    ]:
        p.plot(
            numbers(v, "chi"),
            numbers(v, m + "_rel"),
            marker=mk,
            ms=3.4,
            ls="",
            mfc="none",
            mew=0.78,
            color=col,
            label=lab,
            alpha=0.82,
        )
    x = [10, 1e6]
    p.plot(x, [2**-53 * y for y in x], ls=(0, (3, 2)), color="#151515", lw=1, label=r"$u\chi_j$")
    logaxis(p, "x", 10, 1e6, range(1, 7))
    logaxis(p, "y", 9e-21, 1.5e-10, range(-20, -9, 2))
    p.set_ylabel("Relative column error")
    p.set_xlabel(r"Cancellation ratio $\chi_j$")
l.legend(loc="lower left", ncol=2, fontsize=7.7, columnspacing=0.9, handlelength=1.4, handletextpad=0.4)
save(fig, "cancellation")

fig, l, r = pair("Sample matrix", "Individual columns")
for s, color, mk in [("TPE", blue, "o"), ("Oxazole", orange, "s")]:
    d = data("methods", system=s)
    v = [a for a in d if a["method"].startswith("ozaki")]
    k = [int(x["method"][5:]) for x in v]
    for p, key in [(l, "relative"), (r, "failed")]:
        p.plot(k, numbers(v, key), color=color, marker=mk, label=s, ms=6 if s == "TPE" else 4)
        p.set_xticks(k)
        p.set_xlim(11.5, 20.5)
        p.set_xlabel("Number of moduli")
        p.axhline(
            float(next(t[key] for t in d if t["method"] == "gpu_fp64")),
            color=color,
            ls=(0, (4, 3)),
            lw=1,
        )
logaxis(l, "y", 2e-20, 5e-8, range(-19, -7, 2))
l.set_ylabel("Relative Frobenius error")
l.legend(loc="lower left")
counts(r)
r.legend(loc="upper right")
save(fig, "moduli")

fig, l, r = pair("Whitening residual", "Energy difference")


def categories(p, ys, labels, colors):
    p.set_xlim(-0.55, len(ys) - 0.45)
    for j, (y, col) in enumerate(zip(ys, colors)):
        p.plot(
            j,
            y,
            marker="s" if col == orange else "o" if col == blue else "^",
            ms=7.0,
            color=col,
            ls="",
            mew=1.6,
        )
    p.set_xticks(range(len(ys)), labels, fontsize=8.0)
    p.tick_params(axis="x", length=0, pad=6)


v = [
    float(data("defects", case=k)[0]["relative"])
    for k in ["cpuVD", "gpuVD", "factors.bin", "device-residual"]
]
categories(l, v, ["CPU\nraw", "GPU\nraw", "GPU\nrefined", "GPU\nrefined"], [orange, blue, green, green])
logaxis(l, "y", 5e-14, 2e-6, range(-13, -5))
l.set_ylabel("Relative Frobenius residual")
cutoff(l, 1e-12)
l.text(1, -0.21, "CPU metric", ha="center", va="top", fontsize=8, transform=l.get_xaxis_transform())
l.text(3, -0.21, "GPU metric", ha="center", va="top", fontsize=8, transform=l.get_xaxis_transform())
v = [float(data("paths", case=k)[0]["delta"]) for k in ["fp", "g18", "g20", "shared-1", "device-1"]]
categories(r, v, ["FP64", "18", "20", "CPU V", "GPU V"], [orange, blue, blue, green, green])
logaxis(r, "y", 1.2e-12, 2e-6, range(-12, -5))
r.set_ylabel(r"$|E-E_{\mathrm{CPU,spec}}|$ ($E_{\mathrm{h}}$)")
cutoff(r, 1e-10)
for p, x in [(l, 2.5), (r, 2.5)]:
    p.axvline(x, color="#adb5bd", lw=0.85, ls=":")
r.text(1, -0.17, "Reconstruction", ha="center", va="top", fontsize=8, transform=r.get_xaxis_transform())
r.text(3.5, -0.17, "Projection", ha="center", va="top", fontsize=8, transform=r.get_xaxis_transform())
save(fig, "metric")

fig, l, r = pair("Before convergence", "At convergence")
for i, (key, color, mk, label) in enumerate(
    [
        ("native", orange, "s", "Native"),
        ("symmetric", blue, "o", "Symmetric"),
        ("spectral", green, "^", "Spectral"),
    ]
):
    d = data("trajectories", pair=key)
    l.plot(
        numbers(d, "step"),
        [v * 1e9 for v in numbers(d, "delta")],
        marker=mk,
        ms=3.6,
        color=color,
        label=label,
        lw=1.15,
    )
    v = abs(float(data("diagnostics", pair=key)[0]["final_signed_Eh"]))
    r.plot(i, v, ls="", marker=mk, color=color, ms=6.4, mew=1.55)
    r.annotate(f"{v:.3g}", (i, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
l.set_ylim(-190, 490)
l.set_xlim(-0.6, 21.6)
l.xaxis.set_major_locator(MultipleLocator(3))
l.set_yticks([-100, 0, 100, 200, 300, 400])
l.set_xlabel("SCF iteration")
l.set_ylabel(r"$E_{\mathrm{GPU}}-E_{\mathrm{CPU}}$ (n$E_{\mathrm{h}}$)")
l.axhspan(-10, 10, color="0.90", zorder=0)
l.legend(
    loc="center", bbox_to_anchor=(0.50, 0.58), ncol=2, fontsize=7.8, handlelength=1.3, columnspacing=0.9
)
logaxis(r, "y", 1.4e-12, 4e-6, range(-12, -5))
cutoff(r, 1e-10)
r.set_xlim(-0.54, 2.54)
r.set_xticks([0, 1, 2], ["Native", "Symmetric", "Spectral"])
r.set_ylabel(r"$|E_{\mathrm{GPU}}-E_{\mathrm{CPU}}|$ ($E_{\mathrm{h}}$)")
save(fig, "trajectory")


fig, l, r = pair("Retained-space residual", "Converged energy difference")
rows = data("series")
ticks = list(range(len(rows)))
for ax in (l, r):
    ax.set_xlim(-.48, len(rows) - .52)
    ax.set_xticks(ticks, [s["label"].replace("/", "\n") for s in rows])
    ax.tick_params(axis="x", pad=5)
for p, k, dy, color, marker, label in [
    (l, "cpu", -.13, blue, "o", "CPU"),
    (l, "gpu", .13, orange, "s", "GPU"),
]:
    x = [t + dy for t in ticks]
    before, after = (numbers(rows, k + "_" + v) for v in ("before", "after"))
    p.vlines(x, after, before, color=color, lw=1)
    p.plot(x, before, marker, color=color, label=label)
    p.plot(x, after, marker, color=color, mfc=color, ms=4)
logaxis(l, "y", 7e-16, 5e-5, range(-15, -4, 2))
cutoff(l, 1e-12)
l.legend(loc="upper left", ncol=2, columnspacing=0.9, handlelength=1)
l.set_ylabel("Relative residual")
for k, shift, color, marker, label in [
    ("native", -.19, grey, "D", "Native"),
    ("spectral", 0., blue, "o", "Spectral"),
    ("both_refined", .19, green, "^", "Both refined"),
]:
    gaps = numbers(rows, k + "_abs_Eh")
    if not all(1e-13 < y < 4e-5 for y in gaps):
        raise ValueError("Check the log scale for the new energy differences")
    r.plot([t + shift for t in ticks], gaps, marker, color=color, label=label)
logaxis(r, "y", 1e-13, 4e-5, range(-13, -4, 2))
cutoff(r, 1e-10)
r.set_ylabel(r"$|E_{\mathrm{GPU}}-E_{\mathrm{CPU}}|$ ($E_{\mathrm{h}}$)")
r.legend(loc="upper center", ncol=3, fontsize=7.4, handlelength=.8, handletextpad=.4, columnspacing=.9)
save(fig, "series")

# Main text. Each connector joins two assessments of the same GPU output.
fig = plt.figure(figsize=(7, 2.98))
rows = data("benchmark")
for i, (title, xlabel, key1, key2, lab, tol, lo, hi, ticks) in enumerate([
    ("Converged RHF energy", r"$|E_{\mathrm{GPU}}-E_{\mathrm{CPU}}|$  ($E_{\mathrm{h}}$)",
     "fp64_gap_Eh", "spec_gap_Eh", "Compensated spectral CPU", 1e-10, 2.5e-13, 4e-8, range(-12, -7, 2)),
    ("Whitening product", r"Normalized distance  $d(O,Z)$", "d_native", "d_high",
     "Binary128 sum", 1e-12, 1e-17, 2e-10, range(-16, -9, 2)),
]):
    ax = fig.add_axes([(.85 + i*3.16)/7, .54/2.98, 2.81/7, 1.73/2.98])
    ax.set_title(("(a)  ", "(b)  ")[i] + title, loc="left", pad=25, fontweight="bold")
    logaxis(ax, "x", lo, hi, ticks)
    ax.set_ylim(4.54, -.54)
    ax.set_yticks(range(5), labels=[r["label"] for r in rows] if i == 0 else [])
    ax.set_xlabel(xlabel)
    ax.axvline(tol, color=violet, ls=(0, (3, 2)), lw=1.05)
    native, high = numbers(rows, key1), numbers(rows, key2)
    if not all(lo < v < hi for v in native + high):
        raise ValueError("Check limits of benchmark plot")
    ax.hlines(range(5), high, native, color="#89979e", lw=1.35)
    ax.plot(native, range(5), "s", ms=5.6, mew=1.45, color=orange, label="Native CPU")
    ax.plot(high, range(5), "o", ms=5.8, mew=1.45, color=green, label=lab)
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.025), borderaxespad=0, ncol=2,
              fontsize=7.65, handlelength=1.0, handletextpad=.38, columnspacing=1.2)
save(fig, "benchmark")

fig, l, r = pair("Cancellation in each column", "Effect of the modulus count")
rows = sorted(data("whitening"), key=lambda row: float(row["chi"]))
x = numbers(rows, "chi")
for key, color, symbol, name in [("cpu_fp64", orange, "s", "CPU FP64"),
                                 ("ozaki18", green, "o", "Ozaki II, 18")]:
    l.scatter(x, numbers(rows, key), marker=symbol, s=4, edgecolor=color, facecolor="none",
              lw=.38, alpha=.7, rasterized=True)
    l.plot([], [], symbol, color=color, label=name, ms=4)
l.plot(x, numbers(rows, "scale"), ls="--", color="black", lw=.9, label=r"$u\chi_j$")
logaxis(l, "x", 4, 7e5, range(1, 6))
logaxis(l, "y", 3e-18, 5e-10, range(-17, -9, 2))
l.set_xlabel(r"Cancellation ratio  $\chi_j$")
l.set_ylabel("Relative column error")
l.legend(loc="upper left", fontsize=7.25, handlelength=1.4, borderaxespad=.18, labelspacing=.28)
for j, (name, color, mk) in enumerate(zip(data("benchmark"),
        [blue, "#507d28", orange, violet, "#0c7576"], ["o", "^", "D", "v", "s"])):
    vals = data("modulus_scan", case=name["case"])
    at = [v + .22*(j-2) for v in numbers(vals, "moduli")]
    r.plot(at, numbers(vals, "relative_to_gpu"), mk, ms=4.35, color=color, label=name["label"])
r.axhline(1, color="black", ls="--", lw=.9)
r.set_xlim(11.05, 20.95)
r.set_xticks([12, 14, 16, 18, 20])
logaxis(r, "y", 4e-7, 1.8e3, range(-6, 4, 2))
r.set_ylabel("Error relative to GPU FP64")
r.set_xlabel("Number of moduli")
r.legend(loc="upper right", fontsize=7.15, ncol=2, handlelength=1, handletextpad=.32,
         columnspacing=.55, borderaxespad=.16, labelspacing=.25)
save(fig, "whitening")
