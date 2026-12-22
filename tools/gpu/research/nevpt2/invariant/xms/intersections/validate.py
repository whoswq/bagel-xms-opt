"""Replay quadratic gap fits and diagnostics from the saved energy cuts without BAGEL."""
import argparse
import json
from pathlib import Path

from locate import fit, c, np


def validate(folder, case, methods):
    def read(name):
        return json.loads((folder/f'{case}_{name}.json').read_text())

    grid = read('grid')
    points = list(grid['points'].values())
    steps = np.array([p['step'] for p in points])
    c.require(len(steps) == 9 and set(map(tuple, steps)) == set(c.STEPS.values()), 'missing grid')
    print(case, 'center gap (mEh)', {k: v*1000 for k, v in points[0]['gaps_Eh'].items()})
    diagnostics = []
    centers = {}
    for method in methods:
        data = read(method)
        c.require(data['case'] == case and data['method'] == method, 'wrong dataset')
        centers[method] = data['offset']
        samples = data['samples']
        c.require(len(samples) == 26 and len(data['fits']) == 3, 'wrong sample count')
        diagnostics.extend(p['diagnostics'] for p in samples)
        q = np.zeros(2)
        gaps = [p['gaps_Eh'][method] for p in points[:9]]
        for i, h in enumerate((.01, .001, .00005)):
            ds = steps*(h/.01)
            if i:
                rows = samples[(i-1)*9:i*9]
                np.testing.assert_allclose([r['offset'] for r in rows], q+ds, rtol=0, atol=1e-12)
                gaps = [r['gap_Eh'] for r in rows]
            dq, axes, info = fit(ds, gaps, h)
            np.testing.assert_allclose(data['fits'][i]['slopes'], info['slopes'])
            q += dq
        np.testing.assert_allclose(data['offset'], q, rtol=0, atol=1e-12)
        row = data['final']
        points.append(row)
        residual = row['gaps_Eh'][method]
        c.require(0 <= residual < 1.e-8, 'minimum gap too large')
        errors = []
        for j, p in enumerate(samples[18:]):
            k = j//4
            dr = np.subtract(p['offset'], q)
            r = .001 if j%4 < 2 else .0005
            ray = data['principal_cuts'][j//2]
            direction = np.asarray(ray['axis'])
            c.require(ray['radius'] == r and p['gap_Eh'] == ray['gaps_Eh'][j%2],
                      'inconsistent cut record')
            np.testing.assert_allclose(dr, (1 if j%2 else -1)*r*direction, rtol=0, atol=1e-12)
            c.require(abs(abs(axes[k]@dr)-r) < 1.e-12 and abs(axes[1-k]@dr) < 1.e-12,
                      'not on principal axis')
            errors.append(abs(p['gap_Eh']/(r*info['slopes'][k])-1))
        c.require(max(errors) < .01, 'inconsistent linear splitting')
        print(method, 'offset', q, 'minimum (Eh)', residual, 'slopes', info['slopes'],
              'max relative error', max(errors))
        print(' gaps (mEh)', {k: v*1000 for k, v in row['gaps_Eh'].items()})
    for a in ('xms', 'full'):
        if a in centers and 'balanced' in centers:
            print('balanced distance to', a, np.linalg.norm(np.subtract(centers[a], centers['balanced'])))
    for p in points:
        for name, energies in p['energies_Eh'].items():
            c.require(min(np.diff(energies)) >= 0 and
                      abs(energies[1]-energies[0]-p['gaps_Eh'][name]) < 1.e-12, 'gap mismatch')
    diagnostics += [p['diagnostics'] for p in points]
    cas_error = max(p['checks']['max_cas_spectrum_error_Eh'] for p in points)
    cas_error = max(cas_error, max(r.get('cas_error_Eh', 0.) for r in diagnostics))
    sv = min(min(p['checks']['casscf_vs_center']['singular_values']) for p in points[1:])
    third = min(min(e[2]-e[1] for e in p['energies_Eh'].values()) if case == 'ethylene'
                else p['checks']['next_singlet_gap_Eh'] for p in points)
    c.require(cas_error < 1.e-9 and sv > .95 and third > .01, 'model-space check failed')
    print('CAS reconstruction error', cas_error, 'min overlap singular value', sv, 'S2-S1 min', third)
    xms = [d['xms'] for d in diagnostics if 'xms' in d]
    residuals = [max(d['rhf_residual'] for d in diagnostics), max(d['orbital_residual'] for d in diagnostics),
                 max(max(d['fci_residuals']) for d in diagnostics), max(max(x['residuals']) for x in xms)]
    c.require(all(0 <= x <= y for x, y in zip(residuals, [1e-11, 1e-10, 1e-11, 1e-10])), 'residuals')
    it = [v for x in xms for v in x['iterations']]
    print(len(diagnostics), 'references, worst RHF / orbital / CI / XMS residuals', residuals,
          'XMS iterations', min(it), max(it))
    print('max |balanced-full| gap difference (Eh)',
          max(abs(p['gaps_Eh']['balanced']-p['gaps_Eh']['full']) for p in points))
    print('max QR difference (Eh)', max(p['checks'].get('balanced_vs_qr_Eh', 0) for p in points))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    for name in c.CASES:
        validate(args.folder, name, ('xms', 'balanced', 'full'))
