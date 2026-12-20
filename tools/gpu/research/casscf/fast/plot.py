#!/usr/bin/env python3
"""Plot the per-macro residual and micro-step stopwatch recorded in trajectory.csv."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter


def draw(folder):
    runs = defaultdict(list)
    with (folder / "trajectory.csv").open() as source:
        for row in csv.DictReader(source):
            runs[row["run"]].append(row)
    target, = {float(row["orbital_target"]) for rows in runs.values() for row in rows}
    protected = [{int(row["macro"]) for row in rows if row["guard"] not in ("", "progress", "predicted")}
                 for rows in runs.values() if any(row["guard"] for row in rows)]
    common = set.intersection(*protected)
    fig = plt.figure(figsize=(7.4, 5.7))
    top, bottom = [fig.add_axes((1 / 7.4, y / 5.7, 6.15 / 7.4, h / 5.7))
                   for y, h in [(2.48, 2.47), (.65, 1.65)]]
    shade = "#f5e8cf"
    for ax in (top, bottom):
        for i in sorted(common):
            ax.axvspan(i - .5, i + .5, color=shade, lw=0, zorder=0)
        ax.set_yscale("log")
        ax.set_xlim(-1, max(int(r["macro"]) for rows in runs.values() for r in rows) + 2)
        ax.minorticks_on()
        for edge in ax.spines.values():
            edge.set_linewidth(1.5)
        ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=11)
        ax.tick_params(which="major", length=6)
        ax.tick_params(which="minor", length=3)
    top.tick_params(labelbottom=False)
    top.axhline(target, color="purple", lw=1.3, ls="--")
    top.set_ylabel("Orbital gradient RMS ($E_\\mathrm{h}$)", fontsize=12)
    bottom.set_xlabel("Macroiteration index", fontsize=13)
    bottom.set_ylabel("Median time per\nmicroiteration (s)", fontsize=12)
    bottom.yaxis.set_major_locator(FixedLocator([.05, .1, .2, .5, 1., 2.]))
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    styles = [("#2055ab", "o-", 0), ("#20835c", "^-", 2), ("#de7900", "d--", 4),
              ("#a23745", "s:", 6), ("#603998", "x-.", 3)]
    for (label, rows), (color, fmt, offset) in zip(runs.items(), styles):
        for ax, field in ((top, "orbital_rms"), (bottom, "micro_median_s")):
            x, y = zip(*[(int(row["macro"]), float(row[field])) for row in rows if row[field]])
            ax.plot(x, y, fmt, color=color, label=label, ms=6, lw=1.8,
                    markevery=(offset, 8), mfc="none", mew=1.3)
    handles = top.lines[1:] + [Patch(facecolor=shade, label="Protected")]
    fig.legend(handles=handles, loc="upper center", frameon=False, fontsize=10,
               ncol=len(handles), columnspacing=.75, handletextpad=.4, bbox_to_anchor=(.53, .985))
    fig.savefig(folder / "tpe_casscf_iterations.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    draw(parser.parse_args().directory)
