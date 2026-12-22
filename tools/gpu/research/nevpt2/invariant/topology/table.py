"""Export the actual shared-contraction loop and both physical controls."""
import csv
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
report = json.loads((here.parent/'results/h3_charge_shared_gpu.json').read_text())
data = report['data']
origin = np.array(data['dyall']['center_xy_bohr'])
angle = np.arange(report['points_per_loop'])*360./report['points_per_loop']
offset = report['inner_radius_bohr']*np.column_stack((np.cos(np.deg2rad(angle)),
                                                       np.sin(np.deg2rad(angle))))
with (here/'h3_loop.csv').open('w', newline='') as stream:
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(['method', 'angle_deg', 'x_bohr', 'y_bohr', 'dx_millibohr', 'dy_millibohr',
                  'ci_dx_millibohr', 'ci_dy_millibohr', 'gap_microhartree', 'sign0', 'sign1'])
    for key, method in [('casscf', 'SA-CASSCF'), ('dyall', 'Shared Dyall'), ('fci', 'Full CI')]:
        path = data['dyall']['inner' if key == 'dyall' else key+'_control_on_inner']
        ci = np.asarray(data[key]['center_xy_bohr'])-origin
        for theta, dr, gap in zip(angle, offset, path['gap_Eh'], strict=True):
            out.writerow([method, theta, *(origin+dr), *(dr*1000.), *(ci*1000.), gap*1.e6,
                          *path['berry_signs']])
