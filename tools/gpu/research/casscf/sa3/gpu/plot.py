#!/usr/bin/env python3
"""Draw the measured SA3 convergence and excited-state separation from the saved CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def draw(base):
    fig = plt.figure(figsize=(7.3, 5.7))
    top, bottom = [fig.add_axes((1 / 7.3, y / 5.7, 6.1 / 7.3, h / 5.7))
                   for y, h in [(2.99, 2.08), (.65, 2.12)]]
    for name, label, color, style in (
            ("full", "SA3-CAS(8,8)", "#2055ab", "o-"),
            ("expanded", "SA3-CAS(10,10)", "#aa392d", "d--")):
        with (base / name / "trajectory.csv").open() as stream:
            records = list(csv.DictReader(stream))
        steps = [int(row["iter"]) for row in records]
        for ax, field in ((top, "gap21"), (bottom, "orbital_rms")):
            y = [float(row[field]) for row in records]
            ax.semilogy(steps, y, style, color=color, lw=2, ms=6, label=label,
                        markevery=3, mfc="none", mew=1.25)
            ax.scatter(steps[-1], y[-1], s=32, color=color, zorder=4)
    top.set_ylabel(r"$E_2-E_1$ ($E_\mathrm{h}$)", fontsize=13)
    top.tick_params(labelbottom=False)
    bottom.axhline(1.e-8, color="purple", ls="--", lw=1.4)
    bottom.set_xlabel("Macroiteration index", fontsize=13)
    bottom.set_ylabel(r"Orbital gradient RMS ($E_\mathrm{h}$)", fontsize=12)
    for ax in (top, bottom):
        ax.minorticks_on()
        for edge in ax.spines.values():
            edge.set_linewidth(1.5)
        ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=11)
        ax.tick_params(which="major", length=6)
        ax.tick_params(which="minor", length=3)
    fig.legend(handles=top.lines, loc="upper center", ncol=2, frameon=False,
               fontsize=12, bbox_to_anchor=(.54, .993))
    fig.savefig(base / "sa3_tpe_convergence.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent)
