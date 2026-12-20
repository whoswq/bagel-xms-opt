#!/usr/bin/env python3
"""Reproduce the three TPE ten-orbital inputs from the original SA3 seed."""
import argparse
import json
from pathlib import Path


def expand(data, states=3, occupied=83):
    cas = data['bagel'][-1]
    if (cas['nstate'],cas['nact'],cas['nclosed'],cas['active']) != (3,8,84,[80,86,87,88,104,109,111,112]):
        raise ValueError('Expected the original SA3-CAS(8,8) TPE seed')
    cas.update(nstate=states,nact=10,nclosed=83,active=sorted(cas['active']+[occupied,113]),
               csf_table=str(Path(cas['csf_table']).with_name('cas10-10.bgcsf')))
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=Path)
    parser.add_argument('--states',type=int,choices=(2,3),default=3)
    parser.add_argument('--added-occupied',type=int,choices=(81,83),default=83)
    args = parser.parse_args()
    print(json.dumps(expand(json.loads(args.seed.read_text()),args.states,args.added_occupied), indent=2))
