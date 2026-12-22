"""Generate RHF+AVAS inputs only. Deliberately do not start BGCSF01 generation."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'stable'))
from settings import template, write

xyz = (here / 'dpp.xyz').read_text().splitlines()
atoms = [dict(atom=a, xyz=[float(x), float(y), float(z)])
         for a, x, y, z in (line.split() for line in xyz[2:])]
if len(atoms) != int(xyz[0]) or len(atoms) != 28:
    raise ValueError("Expected two 14-atom DPP units")
for device in ('cpu', 'gpu'):
    spec = template('dz', gpu=device == 'gpu')
    spec['bagel'].pop()
    mol, _, guess = spec['bagel']
    mol.update(geometry=atoms)
    guess.update(nelec=16, nact=16, targets=[
        dict(type='pi', element=a, normal=[0, 0, 1]) for a in ('C', 'O')
    ])
    write(Path(device + '.json'), spec)
    if device == 'gpu':
        cas = template('dz')['bagel'][-1]
        cas.update(maxiter=1, csf_table='cas16-16.bgcsf', dpp_export=True)
        # Stop after forming Jop, before any BGCSF01 upload.
        mol['gpu'].update(csf=False, reuse_cas_df=False)
        spec['bagel'].append(cas)
        write(Path('seed.json'), spec)
