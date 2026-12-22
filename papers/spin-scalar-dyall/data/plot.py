"""Rebuild all manuscript figures from the archived calculations."""
import json
import csv
from prepare import BASE, PAPER, index, state

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import numpy as np

DATA = BASE / 'torsion'
plt.rcParams.update(
    {
        'font.family': 'STIXGeneral',
        'font.size': 10,
        'mathtext.fontset': 'stix',
        'axes.labelsize': 10.5,
        'axes.linewidth': 0.75,
        'axes.titlesize': 11,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'legend.frameon': False,
        'legend.fontsize': 9.6,
        'legend.handlelength': 2,
        'legend.handletextpad': 0.5,
        'legend.labelspacing': 0.3,
        'legend.borderaxespad': 0.35,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'lines.linewidth': 1.35,
        'lines.markeredgewidth': 1.1,
        'lines.markersize': 4.2,
    }
)


CI = DATA / 'ci'
DARK, TEAL, ORANGE, PURPLE = '#212A34', '#006B74', '#BD490F', '#6454A6'
METHODS = [
    ('balanced', 'Second order', PURPLE, 'D', '-.'),
    ('cubic', 'Third order', TEAL, 's', '-'),
    ('xms', 'XMS-CASPT2', ORANGE, '^', '--'),
]


def write(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(PAPER / 'figures' / f'{name}.{ext}', facecolor='white', dpi=600)
    plt.close(fig)


def torsion():
    with (DATA / 'points.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))

    def col(k, cas='22'):
        return np.array([float(r[k]) for r in rows if r['model'] == cas])

    theta = col('angle_deg')
    assert np.array_equal(theta, np.arange(0, 91, 15)) and np.array_equal(
        theta, col('angle_deg', '43')
    )
    assert np.array_equal(col('matched'), [0, 0, 1, 1, 1, 1, 1]) and col('matched', '43').all()
    fig, axs = plt.subplots(2, 2, figsize=(6.42, 4.55), sharex=True)
    fig.subplots_adjust(wspace=0.31, hspace=0.32, left=0.10, right=0.985, bottom=0.11, top=0.93)
    (a, b), (c, d) = axs
    unit = r'm$E_{\mathrm{h}}$'
    for ax, title in zip(
        axs.flat,
        [
            '(a)   FCI singlets',
            '(b)   Two-state coverage',
            '(c)   CAS(2,2) references',
            '(d)   CAS(4,3) references',
        ],
    ):
        ax.set_title(title, loc='left', pad=5)
        ax.set_xticks(theta)
        ax.set_xlim(-3, 93)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    for ax in c, d:
        ax.set_xlabel(r'Twist angle (deg)')
        ax.set_ylabel(r'Gap error (' + unit + ')')
        ax.axhline(0, color='#869097', lw=0.8, zorder=-1)
    e0 = col('fci_S0_Eh')[0]
    for j, color, marker, linestyle in [
        (0, DARK, 'o', '-'),
        (1, TEAL, 's', '--'),
        (2, PURPLE, '^', '-.'),
    ]:
        y = (col(f'fci_S{j}_Eh') - e0) * 1000
        a.plot(theta, y, marker=marker, color=color, mfc='white', ls=linestyle, label=rf'$S_{j}$')
    a.set_ylim(-25, 515)
    a.set_yticks([0, 100, 200, 300, 400, 500])
    a.set_ylabel(r'$E_i(\theta)-E_0(0)$ (' + unit + ')')
    a.legend(loc='center left', ncol=3, columnspacing=0.9, bbox_to_anchor=(0.01, 0.48))
    b.axhline(0.5, lw=0.85, color='#869097', ls=':', zorder=-1)
    for model, label, color, mark, ls in [
        ('22', 'CAS(2,2)', DARK, 'o', '-'),
        ('43', 'CAS(4,3)', PURPLE, 's', '--'),
    ]:
        b.plot(theta, col('w2', model), marker=mark, ls=ls, color=color, mfc='white', label=label)
    b.set_ylim(-0.045, 1.045)
    b.set_yticks([0, 0.25, 0.50, 0.75, 1])
    b.set_ylabel(r'Minimum weight $w_2$')
    b.legend(loc='lower right', bbox_to_anchor=(0.985, 0.04))
    c.axvspan(-3, 22.5, color='#EAEFF2', lw=0, zorder=-2)
    c.set_ylim(-9, 41)
    c.set_yticks([0, 10, 20, 30, 40])
    d.set_ylim(-6.0, 8.0)
    d.set_yticks([-6, -4, -2, 0, 2, 4, 6, 8])
    for ax, model in [(c, '22'), (d, '43')]:
        for key, label, color, mark, ls in METHODS:
            ax.plot(
                theta,
                col(key + '_gap_error_mEh', model),
                marker=mark,
                label=label,
                color=color,
                ls=ls,
                mfc='white',
            )
    c.legend(loc='upper right')
    write(fig, 'torsion')


def molecule(ax):
    xyz = np.loadtxt(CI / 'fci.xyz', skiprows=2, usecols=(1, 2, 3))
    a, b = np.deg2rad([25, 37])
    c, s = np.cos, np.sin
    x, y = xyz @ [c(a), s(a), 0], xyz @ [-s(a) * s(b), c(a) * s(b), c(b)]
    ax.set_aspect('equal')
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]:
        ax.plot(x[[i, j]], y[[i, j]], color='#778997', lw=4.2, zorder=0)
    for i, atom in enumerate('CCHHHH'):
        carbon = atom == 'C'
        ax.scatter(
            x[i],
            y[i],
            s=440 if carbon else 215,
            facecolor='#273F50' if carbon else '#F4F6F8',
            ec='#273F50',
            linewidth=0.85,
        )
        ax.text(
            x[i],
            y[i],
            atom,
            ha='center',
            va='center',
            size=10,
            color='white' if carbon else '#273F50',
        )
    ax.set_xlim(-1.17, 1.36)
    ax.set_ylim(-1.78, 1.12)
    ax.text(-0.16, 0, '1.426 Å', ha='right', va='center', fontsize=10)
    ax.axis('off')


def intersection():
    origin = json.loads((CI / 'crossing.json').read_text())['root']
    with (CI / 'grid.csv').open() as f:
        rows = list(csv.DictReader(f))
    pts = {
        float(r['theta_deg'])
        - origin: [float(r[label + '_mEh']) for label in ['fci', 'balanced43', 'cubic43', 'xms43']]
        for r in rows
    }
    curve = json.loads((CI / 'line43.json').read_text())['points']
    for name in ['controls_rays', 'controls_43']:
        for r in json.loads((CI / (name + '.json')).read_text()).values():
            if r['twist_deg'] != 0:
                continue
            q = r['theta_deg']
            (p,) = [x for x in curve if x['theta_deg'] == q and x['twist_deg'] == 0]
            pts[q - origin] = [
                1000 * v for v in [r['gap_Eh']] + [p['gaps_Eh'][key] for key, *_ in METHODS]
            ]
    shifts = np.array(sorted(pts))
    assert len(shifts) == 12
    fig, (view, scan, near) = plt.subplots(
        1, 3, figsize=(8.3, 2.95), gridspec_kw={'width_ratios': [0.85, 1.4, 0.94]}
    )
    fig.subplots_adjust(left=0.005, right=0.98, wspace=0.37, bottom=0.25, top=0.875)
    molecule(view)
    for ax, name in zip(
        [view, scan, near],
        ['(a)  FCI geometry', '(b)  CAS(4,3) and FCI', '(c)  Near the FCI crossing'],
    ):
        ax.set_title(name, loc='left', pad=7)
    curves = [('fci', 'FCI', DARK, 'o', ':')] + METHODS
    for i, (tag, name, color, mark, style) in enumerate(curves):
        for ax in (scan, near):
            if ax is near and tag not in ('fci', 'cubic'):
                continue
            ax.plot(
                shifts,
                [pts[x][i] for x in shifts],
                marker=mark,
                ls=style,
                color=color,
                mfc='white',
                label=name,
                ms=4,
            )
    for ax in scan, near:
        ax.set_xlabel(r'$\alpha-\alpha_*\ (\mathrm{deg})$')
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_ylabel(r'$S_1-S_0$ (m$E_{\mathrm{h}}$)')
    scan.set(xlim=(-1.6, 1.6), ylim=(-0.40, 11.15), xticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    fig.legend(
        *scan.get_legend_handles_labels(),
        loc='lower center',
        bbox_to_anchor=(0.62, -0.003),
        ncol=4,
        columnspacing=1.5,
    )
    near.set(
        xlim=(-0.115, 0.115), ylim=(-0.02, 0.61), yticks=[0, 0.2, 0.4, 0.6], xticks=[-0.1, 0, 0.1]
    )
    write(fig, 'intersection')


def third():
    data = index('cubic/results/metrics.csv', 'sample', 'method')
    molecules = [
        ('LiH', 'LiH'),
        ('H4', r'H$_4$'),
        ('BeH2', r'BeH$_2$'),
        ('H6', r'H$_6$'),
        ('H2O', r'H$_2$O'),
        ('CH2', r'CH$_2$'),
        ('NH3', r'NH$_3$'),
        ('Li2', r'Li$_2$'),
        ('BH3', r'BH$_3$'),
        ('LiH2plus', r'LiH$_2^+$'),
    ]
    ticks = [label for _, label in molecules]
    fig = plt.figure(figsize=(6.46, 3.70))
    for i, (key, label, step, limit) in enumerate(
        (("state", "State energy", 5, 26.5), ("gap", "Gap", 2, 10.8))
    ):
        ax = fig.add_axes([0.109 + 0.449 * i, 0.14, 0.422, 0.758])
        ax.axhspan(6.5, 9.5, color="#ECF2F6", lw=0)
        ax.axhline(6.5, color="#A1A9B2", lw=0.6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.45, color="#C9CFD4")
        for j, (method, legend, color, marker, _) in enumerate(METHODS):
            points = [data[name, method] for name, _ in molecules]
            vals = [state(r) if key == 'state' else float(r['gap_MAE_mEh']) for r in points]
            ax.plot(
                vals,
                [k + 0.20 * (j - 1) for k in range(10)],
                ls="none",
                marker=marker,
                ms=4.7,
                markerfacecolor="white",
                markeredgecolor=color,
                label=legend,
            )
        ax.set_yticks(range(10), ticks if not i else [""] * 10)
        ax.set_ylim(9.5, -0.5)
        ax.set_xticks(range(0, int(limit) + 1, step))
        ax.set_xlim(0, limit)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis="both", which="both", direction="in", right=True, top=True)
        ax.tick_params(axis="y", length=2, pad=5)
        ax.set_xlabel(label + r" MAE (m$E_{\mathrm{h}}$)")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.53, 1.006),
        ncol=3,
        columnspacing=1.6,
        handlelength=1.0,
    )
    write(fig, 'third')


if __name__ == '__main__':
    third()
    torsion()
    intersection()
