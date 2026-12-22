"""Draw the H3 point-charge comparison from the saved table alone."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter


here = Path(__file__).resolve().parent
with (here/'h3_loop.csv').open() as stream:
    rows = list(csv.DictReader(stream))
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'pdf.fonttype': 42,
                     'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
fig = plt.figure(figsize=(11.8, 4.6))
ax, gap = (fig.add_axes([x/11.8, .77/4.6, w/11.8, 3.24/4.6])
           for x, w in ((.94, 4.24), (6.35, 5.17)))
for panel in [ax, gap]:
    for spine in panel.spines.values():
        spine.set_linewidth(1.5)
    panel.minorticks_on()
    panel.tick_params(which='both', top=True, right=True, direction='in', length=5, width=1)
    panel.tick_params(which='minor', length=2.7, width=.8)
ax.set_title('(a)   Crossing positions', loc='left', pad=12)
gap.set_title('(b)   Energy gap on the same loop', loc='left', pad=12)
ax.set_xlim(-1.74, .52)
ax.set_ylim(-1.19, .537)
ax.set_aspect('equal')
ax.xaxis.set_major_locator(MultipleLocator(.5))
ax.yaxis.set_major_locator(MultipleLocator(.5))
ax.set_xlabel(r'$x-x_{\rm shared}$  ($10^{-3}$ bohr)')
ax.set_ylabel(r'$y-y_{\rm shared}$  ($10^{-3}$ bohr)')
gap.set_xlim(-8., 368.)
gap.set_xticks([0, 90, 180, 270, 360])
gap.set_xlabel(r'Loop angle (degrees)')
gap.set_yscale('log')
gap.set_ylim(30, 920)
gap.yaxis.set_major_locator(FixedLocator([40, 60, 100, 200, 400, 700]))
gap.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
gap.yaxis.set_minor_formatter(NullFormatter())
gap.set_ylabel(r'$E_1-E_0$  ($\mu E_{\rm h}$)')
styles = [('SA-CASSCF', '#be5321', '^', '--', (-1.50, -.57)),
          ('Shared Dyall', '#1262ae', 'o', '-', (-1.21, -.16)),
          ('Full CI', '#087958', 'D', '-.', (-1.05, .265))]
for label, color, marker, line, pos in styles:
    sub = [r for r in rows if r['method'] == label]
    r = sub[0]
    if label == 'Shared Dyall':
        ax.add_artist(plt.Circle((0., 0.), float(r['dx_millibohr']), ls='--',
                                 lw=1.4, edgecolor='#555e6b', facecolor='#f2f6fb', zorder=-1))
        ax.scatter([float(i['dx_millibohr']) for i in sub], [float(i['dy_millibohr']) for i in sub],
                   s=9, color='#555e6b')
    xy = float(r['ci_dx_millibohr']), float(r['ci_dy_millibohr'])
    ax.plot(*xy, marker=marker, color=color, ms=7, mew=1.8, mfc='white')
    ax.annotate(label, xy=xy, xytext=pos, color=color, ha='left', va='center',
                arrowprops=dict(arrowstyle='-', color=color, shrinkB=6., lw=1.1))
    if r['sign0'] != r['sign1']:
        raise ValueError('different phases on the two states')
    phase = '0' if r['sign0'] == '1' else r'$\pi$'
    xs = [float(i['angle_deg']) for i in sub]+[360.]
    ys = [float(i['gap_microhartree']) for i in sub]+[float(r['gap_microhartree'])]
    gap.plot(xs, ys, marker=marker, ls=line, lw=1.9, ms=5, mew=1.4, mfc='white', color=color,
             label=label+'     '+phase)
gap.legend(title='Berry phase per state', loc='center', bbox_to_anchor=(.5, .56),
           fontsize=9.8, title_fontsize=10.5, frameon=False, labelspacing=.32, handlelength=2.7)
for ext in ('pdf', 'png'):
    fig.savefig(here/('h3_loop.'+ext), dpi=600)
