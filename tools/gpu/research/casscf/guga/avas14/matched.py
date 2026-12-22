"""Use the standard dz14 case and guard its relationship to dz."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CAS = HERE.parents[1]
sys.path.insert(0, str(CAS / 'stable'))
from settings import template, require, write
from run import environment
sys.path.insert(0, str(CAS / 'exploratory/scale'))
import capacity


def spec():
    job = template('dz', gpu=True)
    mol, hf, guess, cas = job['bagel']
    require(guess['nelec'] == guess['nact'] == 10 and cas['nstate'] == 5 and
            cas['ci_basis'] == 'csf' and cas['csf_table'] == 'cas10-10.bgcsf', 'Changed dz benchmark')
    guess.update(nelec=14, nact=14)
    cas.update(nstate=3, csf_table='cas14-14.bgcsf')
    standard = template('dz14', gpu=True)
    require(standard == job, 'Standard dz14 no longer matches the four documented changes to dz')
    return standard


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('exe', type=Path)
    p.add_argument('table', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--lock', required=True, type=Path)
    args = p.parse_args()
    require(args.table.resolve(strict=True).name == spec()['bagel'][-1]['csf_table'], 'Wrong table')
    capacity.HERE = args.output.parent / (args.output.name + '-source')
    (capacity.HERE/'inputs').mkdir(parents=True)
    write(capacity.HERE/'inputs/stilbene14.json', spec())
    capacity.environment = environment
    sys.exit(capacity.execute(args))
