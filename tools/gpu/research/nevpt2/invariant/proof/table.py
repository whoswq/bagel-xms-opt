"""Extract the three plots from the archived calculations. No chemistry dependencies."""
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent


def records():
    loop = json.loads((here.parent/'ethylene/robust.json').read_text())
    for key in ('s1', 'shared'):
        row = loop['cases'][key]
        for x, y in row['F_Eh']:
            yield ('ethylene', key, 'F1_mEh', x*1000, 'F2_mEh', y*1000)
    seam = json.loads((here.parent/'benzene/results/seam-large.json').read_text())
    for key in ('casscf', 'shared'):
        row = seam['crossings'][key]['loops'][1]
        if row['radius_bohr'] != .005:
            raise ValueError('wrong radius')
        for i, gap in enumerate(row['gap_Eh']):
            yield ('benzene', key, 'angle_deg', 360*i/len(row['gap_Eh']), 'gap_mEh', gap*1000)
    scan = json.loads((here/'h2.json').read_text())
    for key in ('base', 'expanded'):
        for row in scan['scan']:
            yield ('H2', key, 'R_angstrom', row['angstrom'], 'E2_minus_FCI_mEh',
                   row[key]['shared']['errors_Eh'][2]*1000)


if __name__ == '__main__':
    with (here/'evidence.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('molecule', 'series', 'x_quantity', 'x', 'y_quantity', 'y'))
        writer.writerows(records())
