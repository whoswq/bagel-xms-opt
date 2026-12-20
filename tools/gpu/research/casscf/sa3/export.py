#!/usr/bin/env python3
"""Flat bench table for the TPE campaign. Only converged jobs have final energies."""
from pathlib import Path
import argparse
import csv
import json

HERE = Path(__file__).resolve().parent
SEEDS = {'from-C':'SA2 final CPU C','from-D':'SA2 final CPU D',
         'rhf-C':'CPU RHF C','rhf-D':'CPU RHF D','two-C':'CPU RHF C','two-D':'CPU RHF D',
         'cpu-high-3':'CPU RHF D','continued':'alt-10 macro 299'}
PHASES = ['setup','fci_xform','fci_rdm','fock_q','metric','denom','micro','upd','total','semi']


def export(src, output):
    data = json.loads(src.read_text())
    fields = ['run','status','system','basis','df_basis','states','total_electrons',
              'active_electrons','active_orbitals','CSF','seed',
              'includes_RHF','CPU','physical_cores','GPU','precision','macro','micro','wall_s','RHF_s',
              'CASSCF_s',*[f'opt_{p}_s' for p in PHASES],'peak_device_GiB','peak_host_GiB',
              'RHF_Eh','E0_Eh','E1_Eh','E2_Eh','mean_Eh','gap10_Eh','gap21_Eh','orbital_RMS',
              'protected_hvp','fp32_hvp','fp32_vc','fp32_va','input_sha256','run_sha256']
    with output.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for key,r in {**data['runs'],**data['limited']}.items():
            ok = key in data['runs']
            gpu = r.get('backend','GPU')=='GPU'
            n = len(r['active_indices'])
            nr = r.get('states',len(r.get('last_macro_Eh',[])))
            row = dict(run=key,status='converged' if ok else r['reason'],system='TPE (ta)',
                       basis='aug-cc-pVDZ',df_basis='aug-cc-pVDZ-JKFIT',states=nr,
                       total_electrons=176,active_electrons=n,active_orbitals=n,
                       CSF={8:1764,10:19404}[n],seed=SEEDS.get(key,'atomic'),
                       includes_RHF=key not in SEEDS,CPU='Intel Xeon Silver 4310',physical_cores=4 if gpu else 8,
                       GPU='NVIDIA GeForce RTX 3090 (GPU0)' if gpu else '',
                       precision='adaptive Ozaki II / FP64' if gpu else 'FP64 / compensated spectral DF',
                       macro=r['macro'],micro=r['micro'],wall_s=r['wall_s'],
                       peak_host_GiB=round(r['peak_host_kiB']/2**20,4),
                       input_sha256=r['sha256']['input.json'],run_sha256=r['sha256']['run.log'])
            if ok:
                e=r['energy_Eh']
                row.update(RHF_s=r['method_s'].get('HF'),CASSCF_s=r['method_s']['CASSCF'],
                           RHF_Eh=r.get('rhf_Eh',r.get('seed_rhf_Eh')),E0_Eh=e[0],E1_Eh=e[1],
                           E2_Eh=e[2] if nr==3 else None,mean_Eh=r['average_Eh'],
                           gap10_Eh=e[1]-e[0],gap21_Eh=e[2]-e[1] if nr==3 else None,orbital_RMS=r['rms'])
                row.update({f'opt_{k}_s': r['phases_s'][k] for k in PHASES})
                if gpu:
                    row['peak_device_GiB']=round(r['CUDA_CI']['peak_bytes']/2**30,4)
                    row.update({k:r['CUDA_CAS_ADAPTIVE'][k] for k in
                                ('protected_hvp','fp32_hvp','fp32_vc','fp32_va')})
            writer.writerow(row)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path,nargs='?',default=HERE/'results.json')
    p.add_argument('csv',type=Path,nargs='?',default=HERE/'benchmark.csv')
    args = p.parse_args()
    export(args.src,args.csv)
