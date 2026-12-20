#!/usr/bin/env python3
"""Start SA3 with one common DF tensor from either the initial or the final SA2 MOs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2]


def generate(abcd, stable, output, initial=False):
    controls = json.loads((STUDY/'abcd/results.json').read_text())['runs']
    l = np.memmap(stable/'L.bin', dtype='<f8', shape=(778,778,2876), mode='r')
    sha = hashlib.sha256(l).hexdigest()
    s = np.fromfile(stable/'S.bin', dtype='<f8').reshape(778,778)
    for key in 'CD':
        meta = controls['cpu-'+key]
        if sha != meta['l_digest']:
            raise ValueError('Not the common compensated CPU spectral tensor')
        folder = output/(('rhf-' if initial else '') + key)
        folder.mkdir()
        source = abcd/'cpu'/key
        if initial:
            path = source/'initial.bin'
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta['reordered_digest']:
                raise ValueError('Changed reordered RHF reference')
            frame = np.fromfile(path,dtype='<f8').reshape((778,778),order='F')
            energy = meta['rhf_energy']
        else:
            # Preserve the original occupied columns and active orbital gauges.
            # Complete only the virtual block with its orthogonal complement.
            coeff = np.fromfile(source/'snapshots'/'final.mo',dtype='<f8').reshape((778,92),order='F')
            with np.load(stable/'full'/('cpu-'+key+'.npz')) as file:
                frame = np.column_stack((coeff,file['coeff'][:,92:]))
            energy = meta['SA_Eh']
        defect = np.linalg.norm(frame.T@s@frame-np.eye(778))/778
        if not defect < 1.e-10:
            raise ValueError('Loss of orthogonality')
        target = folder/'seed.bin'
        frame.T.copy().tofile(target)
        data = json.loads((abcd/'gpu/D/input.json').read_text())
        cas = data['bagel'][-1]
        cas.update(nstate=3,active=list(range(85,93)),abcd_mo=str(target.resolve()),
                   abcd_energy=energy,common_df=str((stable/'L.bin').resolve()))
        cas['casscf_opt']['gpu'].update(ozaki2=True,adaptive_precision=True,cumulative_recovery=True)
        (folder/'input.json').write_text(json.dumps(data,indent=2))
        print(key,sha,defect,hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('abcd','stable','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--initial',action='store_true',help='Use the original reordered RHF orbitals')
    args = p.parse_args()
    generate(args.abcd,args.stable,args.output,args.initial)
