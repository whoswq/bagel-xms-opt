"""Plot measured wall times and independent cuts around the respective crossings."""
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

root = Path(__file__).resolve().parent
plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 11})
colors = ['#085B9B', '#BB4B17']
methods = ['Dyall PT2 (balanced)', 'XMS-CASPT2']


def figure():
    fig = plt.figure(figsize=(10.6, 4.65))
    axes = [fig.add_axes([x / 10.6, 0.84 / 4.65, 4.15 / 10.6, 2.92 / 4.65]) for x in (0.83, 6.14)]
    for ax in axes:
        for spine in ax.spines.values():
            spine.set_linewidth(1.25)
        ax.tick_params(which='both', direction='in', top=True, right=True, length=5)
        ax.tick_params(which='minor', length=2.5)
        ax.grid(axis='y', alpha=0.15)
    return fig, axes


def save(fig, stem, ncol):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='upper center',
        bbox_to_anchor=(0.51, 1.0),
        ncol=ncol,
        frameon=False,
        handlelength=2.3,
        columnspacing=1.7,
        fontsize=10,
    )
    for fmt in ['png', 'pdf']:
        fig.savefig(root / (stem + '.' + fmt), dpi=400)
    if len(sys.argv) > 1:
        fig.savefig(Path(sys.argv[1]) / (stem + '.png'), dpi=110)
    plt.close(fig)


def timing():
    with (root / 'timings.csv').open() as f:
        records = list(csv.DictReader(f))
    fig, axes = figure()
    for ax, scope, title, bounds in zip(
        axes,
        ['post', 'total'],
        ['a   PT2 including integral transformation', 'b   Full calculation with SA-CASSCF'],
        [(3, 430), (35, 4800)],
    ):
        for j, method in enumerate(('dyall', 'xms')):
            mid, lo, hi = [
                np.array([float(r[f'{method}_{scope}_{k}_ms']) for r in records])
                for k in ['median', 'min', 'max']
            ]
            x = np.arange(4) + (0.1 if j else -0.1)
            ax.errorbar(
                x,
                mid,
                yerr=(mid - lo, hi - mid),
                color=colors[j],
                marker=['o', 's'][j],
                ms=7,
                mew=1.5,
                mfc='white',
                linestyle='none',
                capsize=4,
                elinewidth=1.4,
                label=methods[j],
            )
        ax.set_xticks(np.arange(4), ['LiH\n(2,2)', 'H$_2$O\n(4,4)', 'H$_2$CO\n(6,6)', 'H$_2$CO\n(8,8)'])
        ax.set_xlim(-0.49, 3.49)
        ax.set_yscale('log')
        ax.set_ylim(*bounds)
        ax.set_ylabel('Wall time (ms)', fontsize=12)
        ax.set_title(title, loc='left', fontsize=12, pad=9)
    save(fig, 'timing', 2)


def gaps():
    fig, axes = figure()
    rows = []
    for ax, case, unit, label in zip(
        axes, ['ethylene', 'benzene'], ['rad', 'bohr'], ['a   Ethylene   SA3(2,2)', 'b   Benzene   SA2(6,6)']
    ):
        for j, name in enumerate(('balanced', 'xms')):
            d = json.loads((root.parent / 'xms/intersections' / (case + '_' + name + '.json')).read_text())
            for k in range(2):
                points = [(0.0, d['final']['gaps_Eh'][name])]
                for s in d['principal_cuts'][2 * k : 2 * k + 2]:
                    points.extend(zip((-s['radius'], s['radius']), s['gaps_Eh']))
                x, y = np.array(sorted(points)).T
                for u, v in zip(x, y):
                    rows.append([case, name, k + 1, unit, u, v])
                ax.plot(
                    1000 * x,
                    1.0e6 * y,
                    color=colors[j],
                    lw=1.7,
                    marker=['o', 's'][j],
                    mfc='none',
                    mew=1.4,
                    ms=8.5 if j == 0 else 5,
                    ls=['--', '-'][k],
                    label=('Dyall' if j == 0 else 'XMS') + '   axis ' + str(k + 1),
                )
        ax.set_title(label, loc='left', fontsize=12, pad=9)
        ax.set_ylabel(r'S$_1$ − S$_0$ gap ($\mu E_h$)', fontsize=12)
        ax.set_xlabel('Displacement from own crossing (10$^{-3}$ ' + unit + ')', fontsize=11)
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-14, 280)
        ax.yaxis.set_minor_locator(MultipleLocator(10))
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    save(fig, 'cuts', 4)
    with (root / 'cuts.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['molecule', 'method', 'axis', 'coordinate_unit', 'displacement', 'gap_Eh'])
        writer.writerows(rows)


if __name__ == '__main__':
    timing()
    gaps()
