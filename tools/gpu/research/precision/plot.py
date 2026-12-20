"""Render paired errors from the archived CSV. Run audit.py before plotting."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


here = Path(__file__).resolve().parent
with (here/'columns.csv').open(newline='') as f:
    tpe = [r for r in csv.DictReader(f) if r['system'] == 'TPE']

fig = plt.figure(figsize=(10.6, 5.0), facecolor='white')
labels = [r'$\mu=\nu$', r'$\mu=\nu-1$', r'$\mu=\lfloor\nu/2\rfloor$']
for group, label in enumerate(labels):
    ax = fig.add_axes([(.96 + group*3.18)/10.6, .78/5., 3.04/10.6, 3.28/5.])
    ax.set_yscale('log')
    ax.set_ylim(1e-14, 2e2)
    ax.set_xlim(.1, 32.9)
    ax.set_xticks([1, 8, 16, 24, 32])
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(2))
    ax.yaxis.set_major_locator(ticker.LogLocator(base=100, numticks=10))
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(ticker.FixedLocator([10.**k for k in range(-13, 2, 2)]))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=11)
    ax.tick_params(which='major', length=5)
    ax.tick_params(which='minor', length=3)
    if group == 0:
        ax.set_ylabel('Column error / tolerance', fontsize=13)
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(label, fontsize=14, pad=9)
    columns = tpe[group::3]
    x = [j for j, r in enumerate(columns, 1) if float(r['ref_norm']) != 0]
    native = [float(columns[j-1]['gpu_fp64_over_limit']) for j in x]
    ozaki = [float(columns[j-1]['ozaki18_over_limit']) for j in x]
    for j in set(range(1, len(columns)+1)) - set(x):
        ax.axvspan(j-.46, j+.46, facecolor='#eeeeee', lw=0)
    ax.vlines(x, ozaki, native, color='#9ba9b4', linewidth=.95)
    line = ax.axhline(1., color='#71479a', lw=1.3, ls='--', label='Acceptance limit')
    points, = ax.plot(x, native, 'o', ms=4.8, mec='#b94718', mew=1.4, mfc='white',
                      label='GPU FP64')
    squares, = ax.plot(x, ozaki, 's', ms=4.2, mec='#006699', mew=1.4, mfc='white',
                       label='Ozaki II, 18 moduli')
fig.text(.54, .044, r'Sample index $j$     ($\nu=\lfloor777j/32\rfloor$)', ha='center', fontsize=13)
fig.legend(handles=[points, squares, line], loc='upper center', bbox_to_anchor=(.54, 1.01),
           frameon=False, ncol=3, fontsize=12)
fig.savefig(here/'tpe_whitening.png', dpi=600)
