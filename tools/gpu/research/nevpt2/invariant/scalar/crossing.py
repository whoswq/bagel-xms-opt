"""Repeat both H3 conical-intersection tests using the spatial-column contraction."""
import argparse
import json
from pathlib import Path

import krylov
import dyall
from topology import h3


def run():
    def solver(mc, ci):
        return krylov.solve(**dyall.cas_input(mc, ci), order='balanced',
                            eta=1.e-6, s=100., backend='moments')

    result = {}
    for label, charge, radius in [('isolated', 0., .006), ('charge', .25, .0005)]:
        test = h3.run(solver, radius=radius, charge=charge)
        sample = test['data']['dyall']
        result[label] = dict(points=test['points'], charge_e=charge, radius_bohr=radius,
                             order='balanced', eta=1.e-6, s=100.,
                             rotation_matrix_Eh=float(test['max_rotation_residual_Eh']),
                             rotation_energy_Eh=float(test['max_rotation_energy_delta_Eh']),
                             center_xy_bohr=sample['center_xy_bohr'], center_Eh=sample['center_Eh'],
                             max_radial_nonlinearity=sample['max_radial_nonlinearity'],
                             max_relative_slope_error_vs_fci=sample['max_relative_slope_error_vs_fci'],
                             max_gap_error_vs_fci_Eh=sample['max_gap_error_vs_fci_Eh'],
                             loops={k: sample[k] for k in ('inner', 'outer', 'outside')})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.dumps(run(), allow_nan=False, indent=2)+'\n'
    if args.output:
        args.output.write_text(data)
    else:
        print(data, end='')
