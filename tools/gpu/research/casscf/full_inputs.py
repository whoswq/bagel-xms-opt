"""Prepare paired, converged DF-CASSCF inputs for the documented benchmark suite."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

# Coordinates in angstrom from ase.collections.g2, CH3NO2 and CH2OCH2.
NITRO = [
    ('C', -.114282, -1.314565, 0.), ('N', 0., .16648, 0.),
    ('H', .899565, -1.715256, 0.), ('H', -.640921, -1.607212, .904956),
    ('H', -.640921, -1.607212, -.904956),
    ('O', .066748, .728232, -1.103775), ('O', .066748, .728232, 1.103775),
]
OXIRANE = [
    ('C', 0., .73158, -.375674), ('O', 0., 0., .86095), ('C', 0., -.73158, -.375674),
    ('H', .919568, 1.268821, -.594878), ('H', -.919568, 1.268821, -.594878),
    ('H', -.919568, -1.268821, -.594878), ('H', .919568, -1.268821, -.594878),
]


def stilbene():
    """Synthetic trans-stilbene, two regular phenyl rings twisted about the link bonds."""
    atoms = []
    for sign, degrees in [(1, 14), (-1, -11)]:
        theta = math.radians(degrees)
        c = (sign * .67, 0., 0.)
        u = (sign * .5, sign * math.sqrt(.75), 0.)
        v = (-u[1]*math.cos(theta), u[0]*math.cos(theta), math.sin(theta))
        atoms.extend([('C', *c), ('H', sign*1.21, -sign*.94, 0.)])
        for k in range(6):
            angle = math.pi*k/3
            for symbol, radius in [('C', 1.395), ('H', 2.48)]:
                if k == 3 and symbol == 'H':
                    continue
                xyz = [round(x + 2.87*y + radius*(math.cos(angle)*y + math.sin(angle)*z), 10)
                       for x, y, z in zip(c, u, v)]
                atoms.append((symbol, *xyz))
    return atoms


def molecule(atoms, basis):
    return dict(title='molecule', basis=basis, df_basis=basis+'-jkfit', angstrom=True,
                geometry=[dict(atom=s, xyz=xyz) for s, *xyz in atoms])


def cases():
    for name, index in [('fulvene', '01'), ('oxazole', '02')]:
        path = next((ROOT / 'examples/xms_opt').glob(index + '_*.json'))
        mol, job = json.loads(path.read_text())['bagel']
        yield name, mol, job['method'][0], str(path.relative_to(ROOT))

    def method(roots, closed, active, **kwargs):
        return dict(nstate=roots, nclosed=closed, nact=active, nspin=0, charge=0,
                    thresh=1.e-8, maxiter=300, casscf_opt=dict(enabled=True), **kwargs)

    yield 'nitromethane', molecule(NITRO, 'aug-cc-pvdz'), method(4, 11, 7), 'ASE G2 CH3NO2'
    yield 'oxirane', molecule(OXIRANE, 'aug-cc-pvtz'), method(3, 9, 6), 'ASE G2 CH2OCH2'
    yield 'stilbene-dz', molecule(stilbene(), 'cc-pvdz'), method(
        5, 43, 10, ci_basis='csf', csf_table='cas10-10.bgcsf'), 'synthetic trans-stilbene'
    yield 'stilbene-tz', molecule(stilbene(), 'cc-pvtz'), method(2, 45, 6), 'synthetic trans-stilbene'


def inputs(mol, method):
    # CASPT2 passes the method tree to CASSecond, which calls RHF with the same
    # tree if no reference was supplied. Retain all options for that first RHF.
    prepare = [mol, dict(method, title='hf'), dict(title='save_ref', file='start')]
    load = dict(title='load_ref', file='../prepare/start', continue_geom=True)
    cas = dict(method, title='casscf', probe_initial=True,
               casscf_opt=dict(method['casscf_opt'], profile=True))
    gpu = dict(device=0, precision='fast', memory_fraction=.95)
    return dict(prepare=prepare, cpu=[load, cas], gpu=[load, dict(cas, probe_replay_gpu=gpu)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--include-reconstructed', action='store_true')
    args = parser.parse_args()
    for name, mol, method, source in cases():
        if not source.startswith('examples/') and not args.include_reconstructed:
            continue
        for backend, blocks in inputs(mol, method).items():
            folder = args.directory / name / backend
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'input.json').write_text(json.dumps(dict(bagel=blocks), indent=2) + '\n')
            if 'csf_table' in method:
                link = folder / method['csf_table']
                if not link.is_symlink():
                    link.symlink_to(Path('../../tables') / link.name)
