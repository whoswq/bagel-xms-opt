"""Plot only the compact table. The preview is for local review."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


here = Path(__file__).resolve().parent
with (here/'evidence.csv').open() as stream:
    data = list(csv.DictReader(stream))


def series(name, close=None):
    molecule = {'polygon': 'ethylene', 'angle': 'benzene', None: 'H2'}[close]
    rows = [r for r in data if r['series'] == name and r['molecule'] == molecule]
    x, y = map(list, zip(*[(float(r['x']), float(r['y'])) for r in rows]))
    if close is not None:
        x.append(x[0] if close == 'polygon' else 360.)
        y.append(y[0])
    return x, y


plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'pdf.fonttype': 42,
                     'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
fig = plt.figure(figsize=(14.1, 4.45))
a, b, c = [fig.add_axes([x/14.1, .76/4.45, 3.54/14.1, 3.05/4.45]) for x in (.9, 5.52, 10.26)]
for ax, title in zip([a,b,c], ['(a)   Ethylene, same loop', '(b)   Benzene, recentered loops',
                                r'(c)   H$_2$, third singlet']):
    ax.set_title(title, loc='left', pad=12)
    for edge in ax.spines.values():
        edge.set_linewidth(1.5)
    ax.minorticks_on()
    ax.tick_params(which='both', direction='in', top=True, right=True, width=1, length=5)
    ax.tick_params(which='minor', width=.8, length=2.7)
base, corrected = '#ad4826', '#0063a6'
common = dict(lw=1.8, ms=5.3, mfc='white', mew=1.35)
a.set_xlim(-1.73, .59)
a.set_ylim(-.84, 1.16)
a.axvline(0., lw=.9, color='.72', zorder=0)
a.axhline(0., lw=.9, color='.72', zorder=0)
a.plot(*series('s1', 'polygon'), color=base, marker='s', markevery=2, **common)
a.plot(*series('shared', 'polygon'), color=corrected, marker='o', markevery=2, **common)
a.plot(0., 0., 'k+', ms=10, mew=2.2)
a.text(-1.18, .96, r'$s=1$', ha='center', color=base)
a.text(-.02, .73, r'$s=100$', ha='center', color=corrected)
a.set_xlabel(r'$H_{11}-H_{22}$   (m$E_{\rm h}$)')
a.set_ylabel(r'$2H_{12}$   (m$E_{\rm h}$)')
b.set_xlim(-15,375)
b.set_xticks([0,90,180,270,360])
b.set_ylim(.9,1.64)
b.yaxis.set_major_locator(MultipleLocator(.2))
b.plot(*series('casscf','angle'), 's--', color=base, label='SA-CASSCF', **common)
b.plot(*series('shared','angle'), 'o-', color=corrected, label='Shared', **common)
b.set_xlabel('Angle in branching plane  (deg)')
b.set_ylabel(r'$S_1-S_0$ gap   (m$E_{\rm h}$)')
b.legend(loc='upper center', frameon=False, ncol=2, columnspacing=1., fontsize=10.2)
c.set_xlim(.62,.72)
c.set_ylim(-12., 283.)
c.yaxis.set_major_locator(MultipleLocator(50))
c.axvline(series('base')[0][5], color='.5', ls=':', lw=1.4)
c.plot(*series('base'), 's--', color=base, label='CAS(2,2)', **common)
c.plot(*series('expanded'), 'o-', color=corrected, label='CAS(2,3)', **common)
c.text(.672, 72., 'Zero denominator', color='.3', fontsize=9.8)
c.legend(loc='upper right', frameon=False, fontsize=10.2)
c.set_xlabel(r'$R_{\rm HH}$   (Å)')
c.set_ylabel(r'$E_2-E_2^{\rm FCI}$   (m$E_{\rm h}$)')
if len(sys.argv) == 2:
    fig.savefig(sys.argv[1], dpi=106)
else:
    for ext in ('pdf', 'png'):
        fig.savefig(here/('evidence.'+ext), dpi=600)
