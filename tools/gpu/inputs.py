"""Generate portable DF-RHF and CASSCF energy fixtures for one GPU."""
from math import cos, sin, pi, sqrt, dist
from pathlib import Path
import argparse
import json


def monomer():
    for sign in (-1, 1):
        x = sign * 0.67
        yield 'C', (x, 0., 0.)
        for side in (-1, 1):
            u = (sign/2, side*sqrt(3)/2, 0.)
            angle = 50*pi/180
            v = (-u[1]*cos(angle), u[0]*cos(angle), sin(angle))
            for k in range(6):
                theta = k*pi/3
                for atom, radius in [('C', 1.4), ('H', 2.48)]:
                    if atom == 'H' and k == 3:
                        continue
                    yield atom, tuple(o+(2.88+radius*cos(theta))*a+radius*sin(theta)*b
                                      for o,a,b in zip((x, 0., 0.), u, v))


def make(n):
    atoms = []
    for i in range(n):
        t = 0.19*i
        for atom, (x,y,z) in monomer():
            xyz = (x*cos(t)-y*sin(t)+0.45*i, x*sin(t)+y*cos(t), z+6.6*i)
            atoms.append(dict(atom=atom, xyz=[round(r,10) for r in xyz]))
    assert len(atoms) == 46*n
    assert min(dist(a['xyz'],b['xyz']) for i,a in enumerate(atoms) for b in atoms[:i]) > 1.
    return dict(title='molecule', basis='aug-cc-pvdz', df_basis='aug-cc-pvdz-jkfit',
                angstrom=True, geometry=atoms)


def tpe_casscf_cases(molecule, hf, cas):
    """The four atomic-start controls. Keep all fixture choices out of the solver."""
    gpu = dict(molecule['gpu'], reference_metric=False, metric_inverse='spectral',
               reuse_cas_df=True, ozaki2_metric_moduli=20, cumulative_recovery=True,
               adaptive_precision=True)
    for nact, added, table in [(8, [], 'cas8.bgcsf'), (10, [83, 113], 'cas10-10.bgcsf')]:
        active = sorted(cas['active'] + added)
        for states in (2, 3):
            method = dict(cas, nstate=states, nact=nact, nclosed=88-nact//2, active=active,
                          csf_table=table, maxiter=300, maxiter_fci=100)
            blocks = [dict(molecule, gpu=gpu), dict(hf, thresh=1.e-10), method]
            yield f'tpe1-sa{states}-cas{nact}.json', dict(bagel=blocks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    water = dict(title='molecule',basis='aug-cc-pvdz',df_basis='aug-cc-pvdz-jkfit',
                 angstrom=True,geometry=[dict(atom='O',xyz=[0.,0.,0.]),
                    dict(atom='H',xyz=[0.,0.757,0.586]),dict(atom='H',xyz=[0.,-0.757,0.586])])
    (args.directory/'water.json').write_text(json.dumps(dict(bagel=[water,dict(title='hf',thresh=1.e-12)]),indent=2)+'\n')
    # A noncoplanar pair exercises the three-center screening distance and
    # exposes sensitivity of the first occupied Fock build to the metric.
    second = [dict(atom=a['atom'], xyz=[r+t for r, t in zip(a['xyz'], (3.1, 1.6, 1.3))])
              for a in water['geometry']]
    dimer = dict(water, geometry=water['geometry'] + second)
    for name, options in [('water-dimer', {}), ('water-dimer-reference', dict(reference_metric=True))]:
        data = dict(bagel=[dict(dimer, gpu=options), dict(title='hf', thresh=1.e-12)])
        (args.directory/(name+'.json')).write_text(json.dumps(data, indent=2)+'\n')
    for n in (1,2,4):
        for mode in ('cpu','dense','packed','stream','direct','auto','jk','ozaki2','ozaki2-fast','pipeline'):
            if n > 1 and mode not in ('direct','auto'):
                continue
            mol = make(n)
            if mode != 'cpu':
                mol['gpu'] = dict(enabled=True, device=0, profile=True, verify=False, integrals=mode!='jk',
                                  df_storage='auto' if mode in ('jk','ozaki2','ozaki2-fast','pipeline') else mode)
                if mode in ('ozaki2','ozaki2-fast','pipeline'):
                    mol['gpu'].update(ozaki2=True, reference_metric=True)
                    if mode == 'pipeline':
                        mol['gpu']['pipeline'] = True
                    if mode in ('ozaki2-fast','pipeline'):
                        mol['gpu']['ozaki2_exchange_moduli'] = 12
            hf = dict(title='hf', thresh=1.e-12, report_scf=True, maxiter=100)
            if mode == 'pipeline':
                hf['diis_size'] = 5
            (args.directory/f'tpe{n}-{mode}.json').write_text(json.dumps(dict(bagel=[mol,hf]),indent=2)+'\n')
            if mode == 'pipeline':
                resident = dict(mol, gpu=dict(mol['gpu'], resident_scf=True))
                (args.directory/f'tpe{n}-resident.json').write_text(
                    json.dumps(dict(bagel=[resident, hf]), indent=2)+'\n')
            if mode == 'pipeline' and n == 1:
                # Fixed MO indices for this synthetic monomer only (BAGEL starts at 1).
                cas = dict(title='casscf', nstate=2, nact=8, nclosed=84, nspin=0, charge=0,
                           active=[80, 86, 87, 88, 104, 109, 111, 112],
                           ci_basis='csf', csf_table='cas8.bgcsf', thresh=1.e-8, maxiter=100,
                           casscf_opt=dict(enabled=True, profile=True))
                (args.directory/'tpe1-casscf.json').write_text(
                    json.dumps(dict(bagel=[mol, hf, cas]), indent=2)+'\n')
                short = dict(cas, maxiter=3, conv_ignore=True, maxiter_fci=100)
                cached = dict(mol, gpu=dict(mol['gpu'], memory_fraction=.95))
                (args.directory/'tpe1-casscf-iter.json').write_text(
                    json.dumps(dict(bagel=[cached, hf, short]), indent=2)+'\n')
                for name, data in tpe_casscf_cases(cached, hf, cas):
                    (args.directory / name).write_text(json.dumps(data, indent=2)+'\n')
