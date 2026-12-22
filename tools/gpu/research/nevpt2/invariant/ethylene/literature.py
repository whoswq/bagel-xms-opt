"""Single-point comparisons at the two published twisted-pyramidalized geometries."""
import json

import numpy as np

from twist import BASE, ETA, S, point


# Mori & Martínez, DOI 10.1021/ct300892t, SI Table S1, Angstrom, C C H H H H.
MSPT2_XYZ = np.array([
    [-.7490920, -.2924040,  .5248710],
    [-.0622280, -.1123910, -.7116730],
    [ .8140580,  .5299050, -.8781960],
    [-.1219460, -.3173350, 1.4321310],
    [-.8206470,  .8717080,  .4951540],
    [-.4813230, -.5138570, -1.6386880],
])


def compare(xyz, method, values):
    audit = []
    frames = point(xyz, audit)
    return dict(reference=method, published_Eh=values, published_gap_Eh=values[1]-values[0],
                energies_Eh={key: f.e.tolist() for key, f in frames.items()},
                gaps_Eh={key: f.gap for key, f in frames.items()}, diagnostics=audit[0])


if __name__ == '__main__':
    result = dict(source='10.1021/ct300892t SI', basis='6-31G* (5D)', s=S, eta=ETA,
                  S1=compare(MSPT2_XYZ, 'SA3-CAS(2,2)-MSPT2',
                             [-78.1206033211, -78.1205900625, -77.9229543512]),
                  S6=compare(BASE, 'SA3-CAS(2,2)',
                             [-77.82532455, -77.82531319, -77.61111808]))
    print(json.dumps(result, indent=2, allow_nan=False))
