"""Collect stability diagnostics, checking finite differences and independent paths."""
import argparse
import json
from pathlib import Path
import numpy as np


def load(path):
    return json.loads(path.read_text())


def validate(samples,baseline):
    result={}
    for item in ('fixed','relaxed'):
        co=[x[item+'_curvature'] for x in samples]
        extrapolated=(4*co[-1]-co[-2])/3
        err=abs(extrapolated-baseline[item])
        if err>3.e-6:
            raise ValueError(f'Inconsistent {item} curvature {extrapolated} vs {baseline[item]}')
        result[item]=dict(extrapolated=extrapolated,abs_difference=err)
    return result


def collect(root,study):
    output=dict(cases={},representatives={})
    s=np.fromfile(study/'rhf/overlap.bin').reshape(778,778)
    chol=np.linalg.cholesky(s).T
    for side in ('cpu','gpu'):
        for case in 'ABCD':
            key=side+'-'+case
            path=study/side/case/'snapshots'
            mo=(path/'final.mo').read_bytes()
            ci = np.fromfile(path/'final.ci', dtype='<f8')
            if ci.size != 2*70*70 or not np.isfinite(ci).all():
                raise ValueError('Invalid SA2 CI snapshot '+key)
            orig=chol@np.frombuffer(mo,dtype='<f8').reshape(92,778).T
            if not np.isfinite(orig).all():
                raise ValueError('Invalid MO snapshot '+key)
            reduced=load(root/'all'/(key+'.json'))
            full=load(root/'full'/(key+'.json'))
            check=load(root/'validation'/(key+'.json'))
            if (reduced['dimension']!=1376 or full['dimension']!=63784
                    or len(full['history'])>36 or abs(full['history'][0]['eig']-full['lifted'])>1.e-8):
                raise ValueError('Invalid independent survey '+key)
            audit=check['replay']
            if (abs(check['zero']['relaxed'])>5.e-10
                    or abs(check['gauge']['relaxed']-check['zero']['relaxed'])>1.e-10
                    or min(np.diag(audit['CI_overlap']))<.99999
                    or max(abs(np.array(audit['energy'])-full['replay']['energy']))>1.e-9):
                raise ValueError('Unreliable re-evaluation '+key)
            small=reduced['tests'][0]
            output['cases'][key]=dict(
                                      snapshot_orthogonality=float(abs(orig.T@orig-np.eye(92)).max()),
                                      projected=reduced,full_survey=full,mode_check=check,
                                      fd_projected=validate(small['samples'],small),
                                      fd_full=validate(check['samples'],check))
    for rep in ('cpu-C','cpu-D'):
        data=load(root/'refined'/(rep+'.json'))
        if data['history'][-1]['residual']>data['tol']:
            raise ValueError(f'Unconverged representative: {rep}')
        output['representatives'][rep]=data
    c=output['cases']['cpu-D']
    g=output['cases']['gpu-D']
    out={}
    for name,extract in (('archived',lambda j:j['projected']['archived']),
                         ('projected_replay',lambda j:j['projected']['energies']),
                         ('full_replay',lambda j:j['full_survey']['replay']['energy'])):
        def gap(e):
            return e[1]-e[0]
        dc,dg=gap(extract(c)),gap(extract(g))
        out[name]=dict(cpu=dc,gpu=dg,delta_gpu_minus_cpu=dg-dc)
    out.update(c['mode_check']['towards_gpu_D'])
    output['D_gap']=out
    return output


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('study',type=Path)
    args=ap.parse_args()
    print(json.dumps(collect(args.root,args.study),allow_nan=False,indent=2))
