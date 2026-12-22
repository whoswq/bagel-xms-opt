"""Re-audit each attempted sample. Keep rejected runs separate from timings."""
import argparse
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import capture
from audit import case_report, read_run, trajectory
from settings import CASES, require, write_report

MARKERS = {
    'split': (), 'recycle': ('DAV_RECYCLE',), 'csf': ('CSF_MAP',), 'kernels': ('GUGA_KERNELS',),
    'group5': ('CSF_MAP','DAV_RECYCLE','GUGA_GROUP'),
    'combo': ('CSF_MAP','DAV_RECYCLE','GUGA_KERNELS'), 'median': ('CI_COPY',),
    **{k: ('DF_PANEL','CI_DF_BUDGET') for k in ('plain','joint','balance')},
}


def collect(root, variant, name):
    base, mode = variant.rsplit('-', 1)
    require(base in MARKERS and mode in ('strict','adaptive'), 'Unknown trial label')
    adaptive = mode == 'adaptive'
    with TemporaryDirectory() as tmp:
        wd = Path(tmp)
        for folder in (root/'ref').glob(name+'-cpu*'):
            (wd/folder.name).symlink_to(folder)
        for folder in (root/('runs-'+variant)).glob(name+'-gpu-*'):
            (wd/folder.name).symlink_to(folder)
        report, _ = case_report(wd, name, 1, adaptive_gpu=adaptive, compare_steps=True)
        runs = []
        for tag, run in report['runs'].items():
            if '-gpu-' not in tag:
                continue
            path = wd/tag
            log = (path/'run.log').read_text()
            require('using host CI' not in log and 'CASOPT_ORBITAL_EXTRAPOLATION' not in log,
                    'Unexpected fallback or extrapolation')
            ci = run['ci'] = capture(path, 'split')
            require(ci['solves'] >= run['macros'] and ci['rdm'] >= run['macros'], 'Incomplete GPU coverage')
            limits = re.findall(r'NATIVE_CSF_FCI_DONE .*?threshold=(\S+)',log)
            run['relaxed'] = sum(float(t)>1.e-10 for t in limits)
            run['threshold_max'] = max(map(float,limits))
            for key in ('DAV_RECYCLE','CSF_MAP','GUGA_KERNELS','CI_DF_BUDGET','DF_PANEL','GUGA_GROUP'):
                hit = re.findall(r'^  ' + key + r' (.*)$', log, re.M)
                if hit:
                    require(len(hit)==1,'Duplicate marker')
                    run[key] = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)\b',hit[0])}
            for key in ('CUDA_CAS_DEVICE','CUDA_CI_PLAN','CI_COPY','CUDA_CAS_PROFILE','CUDA_CAS_SCHEDULE'):
                hit = re.findall(r'^  ' + key + r' (.*)$',log,re.M)
                if hit:
                    run[key] = dict(re.findall(r'(\w+)=(\S+)',hit[0]))
            require(all(key in run for key in MARKERS[base]), 'Missing trial marker')
            if 'GUGA_KERNELS' in MARKERS[base]:
                flags = run['GUGA_KERNELS']
                require(flags.get('fused')==1 and not flags.get('shared',0), 'Unexpected Hc variant')
            if base in ('plain','joint','balance'):
                pre, cur=run['DF_PANEL'],run['CI_DF_BUDGET']
                require(pre['claim']==cur['claim'] and (base=='balance' or (cur['claim']>0)==(base=='joint')),
                        'Inconsistent DF and CI reservation')
                require(ci['during_peak']<=cur['cap'], 'Tracked CI peak exceeds configured cap')
            if variant!='split-strict':
                control = root/'runs-split-strict'/tag
                if not control.is_dir():
                    control = root/'runs-split-strict'/(name+'-gpu-1')
                ref, t = read_run(control,name,True)
                _, u = read_run(path,name,True,adaptive_fci=adaptive)
                run['gpu_reference'] = control.name
                run['vs_split'] = diff = trajectory(t,u)
                for field in ('states_Eh','gaps_Eh'):
                    diff[field]=max(abs(a-b) for a,b in zip(ref[field],run[field],strict=True))
                run['same_guess'] = run['guess']['sources']==ref['guess']['sources']
                require(all(run['metadata'][k]==ref['metadata'][k] for k in ('table','cpus','gpu','settings')),
                        'Different GPU profile')
            runs.append(run)
        report['meets_repeats'] = report['performance_ready'] and len(runs)>=CASES[name].repeats
        report['performance_ready'] = report['meets_repeats']
        if not report['meets_repeats'] and report['accuracy_ok']:
            report['status'] = '探索性计时，复测或步数一致性不足'
        if runs:
            report['medians'] = dict(
                casscf_s=median(r['casscf_s'] for r in runs),
                elapsed=median(r['wall_s'] for r in runs),
                ci=median(r['stages_s']['fci_rdm'] for r in runs),
                images=median(r['ci']['davidson_images'] for r in runs),
                mib=median(r['ci']['during_peak'] for r in runs)/2**20)
        return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('groups',nargs='+',help='variant:case,case')
    args=ap.parse_args()
    records={}
    for group in args.groups:
        v,names=group.split(':')
        for name in names.split(','):
            c=collect(args.root.resolve(),v,name)
            records.setdefault(v,{})[name]=c
            print(v,name,c['gpu_complete'],c['accuracy_ok'],c['invalid'],c.get('medians'))
    write_report(args.output,records)
    sys.exit(int(any(not c['accuracy_ok'] for cases in records.values() for c in cases.values())))
