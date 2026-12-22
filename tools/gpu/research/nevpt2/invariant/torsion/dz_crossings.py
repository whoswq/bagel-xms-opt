"""Locate gaps on the same mirror cut and measure their opening in both angular coordinates."""
from pathlib import Path
from ci_report import grid_checks, opening
import numpy as np
from dz_points import Scan, dump, options, c
from seam import geometry, write_xyz


def vertex(s, name, center, step):
    vals = np.array([s.point(center + i * step)['gaps_Eh'][name] ** 2 for i in (-1, 0, 1)])
    curvature = vals[0] + vals[2] - 2 * vals[1]
    c.require(curvature > 0, (name, 'nonpositive curvature', center, step, vals))
    return center + 0.5 * step * (vals[0] - vals[2]) / curvature


def locate(s, name, center):
    history = []
    for step in (4.0, 0.05, 0.002, 0.00015, 0.00003):
        trial = vertex(s, name, center, step)
        c.require(abs(trial - center) < 2.5 * step + 0.25, ('outside local fit', name, trial, center))
        center = round(float(trial), 11)
        gap = s.point(center)['gaps_Eh'][name]
        history.append(dict(theta_deg=center, halfwidth_deg=step, gap_Eh=gap))
        if gap < 1.0e-9:
            return dict(theta_deg=center, gap_Eh=gap, history=history)
    raise ValueError((name, history))


def metric(s, name, q, h):
    stencil = np.array(
        [[s.point(q + i * h, j * h)['gaps_Eh'][name] ** 2 for j in (-1, 0, 1)] for i in (-1, 0, 1)]
    )
    u = (stencil[0, 0] + stencil[2, 2] - stencil[0, 2] - stencil[2, 0]) / 8
    gram = (
        np.array([[np.diff(stencil[:, 1], 2)[0] / 2, u], [u, np.diff(stencil[1, :], 2)[0] / 2]])
        / np.deg2rad(h) ** 2
    )
    c.require(np.linalg.eigvalsh(gram)[0] > 0.0, (name, gram))
    return dict(halfwidth_deg=h, gram=gram, slopes_Eh_per_rad=np.sqrt(np.diag(gram)))


def run(a):
    s = Scan(a)
    out = a.data
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    for key, initial in zip(('xms', 'cubic', 'second'), a.start):
        rec = locate(s, key, initial)
        print('CROSSING', key, rec, flush=True)
        results[key] = rec
        write_xyz(geometry(rec['theta_deg']), out / f'{key}{a.model}.xyz')
    for key in results:
        rec = results[key]
        rec['tests'] = [metric(s, key, rec['theta_deg'], h) for h in (0.02, 0.01)]
        print('RANK', key, opening(list(s.points.values()), key, rec), flush=True)
    # A regular cut independent of root selection, for plotting all methods on common geometries.
    for angle in range(81 if s.model == '43' else 73, 94 if s.model == '43' else 90):
        s.point(float(angle))
    grid = list(s.points.values())
    diagnostics = grid_checks(grid)
    print('diagnostics', diagnostics, flush=True)
    dump(
        out / f'line{a.model}.json',
        dict(model=a.model, methods=results, points=grid, diagnostics=diagnostics),
    )


if __name__ == '__main__':
    p = options()
    p.add_argument('--data', type=lambda s: Path(s).resolve(), required=True)
    p.add_argument('--start', type=float, nargs=3, required=True, metavar=('XMS', 'CUBIC', 'SECOND'))
    run(p.parse_args())
