"""A single 90-degree control with one CH2 plane tilted by 60 degrees, without geometry optimization."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torsion.reference import job, c, prepare_archive, extra_jobs, xms_check
from cubic import Cubic


def save(dest, data):
    with dest.open('x') as stream:
        print(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()), file=stream)


def prepare(work, build, probe):
    folder = work / 'refs/090'
    folder.mkdir(parents=True)
    ref = job(90)
    atoms = ref['bagel'][0]['geometry']
    xyz = np.array([a['xyz'] for a in atoms])
    axis = xyz[2] - xyz[3]
    R = Rotation.from_rotvec(np.pi / 3 * axis / np.linalg.norm(axis))
    yz = R.apply(xyz[2:4] - xyz[0])
    for i, v in enumerate(yz):
        atoms[2 + i]['xyz'] = (v + xyz[0]).tolist()
    before = xyz[2:4] - xyz[0]
    c.require(np.linalg.norm(before @ before.T - yz @ yz.T) < 1.0e-12, 'distorted methylene')
    data, cas, tests, diag = prepare_archive(build, probe, folder, ref)
    extra_jobs(build, probe, folder, ref)
    tests.pop('transform_s', None)
    xms = xms_check(folder, tests, diag)
    model = Cubic(data)
    print(diag, cas, xms, model.energies, flush=True)
    save(
        work / 'control.json',
        dict(
            torsion_deg=90,
            tilt_deg=60,
            geometry_A=atoms,
            diagnostics=diag,
            tests=tests,
            energies_Eh=dict(casscf=cas, xms=xms, cubic=model.energies),
        ),
    )


def collect(work, dest):
    d = json.loads((work / 'control.json').read_text())
    d['fci'] = json.loads((work / 'full/090/fci.json').read_text())
    d['valence'] = json.loads(str(np.load(work / 'val/090.npz')['report']))
    roots = d['fci']['roots']
    d['energies_Eh']['fci'] = [r['energy_Eh'] for r in roots]
    d['gaps_Eh'] = {k: v[1] - v[0] for k, v in d['energies_Eh'].items()}
    d['weights'] = np.sum(np.square([r['overlap'] for r in roots]), axis=1).tolist()
    save(dest, d)
    print(d['gaps_Eh'], d['weights'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('--build', type=Path)
    p.add_argument('--probe', type=Path)
    p.add_argument('--collect', type=Path)
    a = p.parse_args()
    if a.collect:
        collect(a.work, a.collect)
    elif a.build and a.probe:
        prepare(a.work, a.build.resolve(), a.probe.resolve())
    else:
        p.error('supply --build and --probe, or --collect')
