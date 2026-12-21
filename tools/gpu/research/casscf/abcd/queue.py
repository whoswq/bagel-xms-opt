"""Run a restartable TPE SA2-CAS(8,8) precision factorial in the working directory."""
import argparse
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_input import table_path
from stable.settings import file_record

BASE = Path.cwd()
SUITE = Path(__file__).resolve().parents[1]/'diagnostic_inputs.json'
EXE = BASE/'build/cas'
RHF = BASE/'rhf'


def write(path, value):
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def prepare(side, label):
    gpu = side == 'gpu'
    mode = 'fp64' if label in 'AC' else 'high'
    stem = RHF/(side+'-'+mode)
    mol, hf, cas = json.loads(SUITE.read_text())['ta']['input']
    mol.pop('gpu')
    m, h = json.loads(stem.with_suffix('.json').read_text())['bagel'][:2]
    m.pop('gpu', None)
    h.pop('compensated_df', None)
    if m != mol or h != hf:
        raise ValueError('Mismatched molecular or SCF inputs '+str(stem))
    result, = re.findall(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)',
                         stem.with_suffix('.log').read_text())
    energy, residual = map(float, result[:2])
    orbitals = stem.with_suffix('.bin')
    if not math.isfinite(energy) or not 0 <= residual <= hf['thresh'] or orbitals.stat().st_size != 778*778*8:
        raise ValueError('Invalid SCF result '+str(stem))
    mol['abcd_defer'] = True
    table = table_path(cas['csf_table'], BASE.parent)
    cas.update(abcd_spectral=label in 'CD', abcd_mo=str(orbitals), abcd_energy=energy,
               csf_table=str(table))
    if gpu:
        cas['casscf_opt']['gpu'] = dict(enabled=True, device=0, memory_fraction=.95, ozaki2=False,
                                         adaptive_precision=False, trial_fp32=False)
    return {'bagel': [mol, cas]}, dict(rhf_mode=mode, rhf_energy=energy,
                                    rhf_residual=residual, rhf_iterations=int(result[2]),
                                    spectral=cas['abcd_spectral'], table=file_record(table))


def check(folder, side, label, result, threshold):
    log = (folder/'run.log').read_text(errors='replace')
    if result['exit'] or 'ABCD_MO ' not in log:
        raise ValueError('execution or RHF replay failed')
    (rank, method), = re.findall('ABCD_METRIC side='+side+r' rank=(\d+) naux=2876 method=(\S+)', log)
    if int(rank) != 2874 or method.startswith('spectral') != result['spectral']:
        raise ValueError('wrong DF rank or whitening method')
    if (side=='gpu' and 'CUDA_CI unavailable' in log) or 'EXCEPTION' in log:
        raise ValueError('unexpected fallback or BAGEL failure')
    result['rank'], result['method'] = int(rank), method
    if 'ABCD_INPUT n=778 naux=2876' not in log:
        raise ValueError('Invalid AO inputs')
    if (folder/'initial.bin').stat().st_size != 778*778*8:
        raise ValueError('Invalid initial orbitals')
    for prev in ('A', 'B', 'C', 'D'):
        if prev == label:
            continue
        p = folder.parent/prev/'status.json'
        if p.exists():
            other = json.loads(p.read_text())
            if other['status'] == 'done':
                keys = ['table','rank','executable']
                if other['rhf_mode'] == result['rhf_mode']:
                    keys += ['rhf_energy']
                    if (p.parent/'initial.bin').read_bytes() != (folder/'initial.bin').read_bytes():
                        raise ValueError('Initial orbitals changed')
                for key in keys:
                    if result[key] != other[key]:
                        raise ValueError(key+' changed across '+prev+' and '+label)
    (it, grad, e0, e1), = re.findall(r'CAS_FINAL (\d+) (\S+) (\S+) (\S+)', log)
    (macro, micro, s0, s1, gap), = re.findall(
        r'ABCD_FINAL macro=(\d+) micro=(\d+) energy0=(\S+) energy1=(\S+) gap=(\S+)', log)
    if not 0 <= float(grad) < threshold or not all(math.isfinite(float(v)) for v in (e0,e1,s0,s1,gap)):
        raise ValueError('invalid CASSCF result')
    result.update(macro=int(macro), micro=int(micro), orbital_rms=float(grad), converged_at=int(it),
                  e0=float(s0), e1=float(s1), gap=float(gap), before_semi=[float(e0),float(e1)])


def run(side, label):
    folder = BASE/side/label
    data, result = prepare(side, label)
    result.update(side=side, label=label, executable=file_record(EXE), cpus=sorted(os.sched_getaffinity(0)))
    if folder.exists():
        old = folder/'status.json'
        cached = json.loads(old.read_text()) if old.is_file() else {}
        if cached.get('status') == 'done':
            if any(cached.get(key) != value for key,value in result.items()) or json.loads((folder/'input.json').read_text())!=data:
                raise ValueError('Completed data differ, use a new study directory')
            print(stamp(), side, label, 'already complete')
            return True
        folder.rename(folder.with_name(label+'.previous.'+str(time.time_ns())))
    folder.mkdir(parents=True)
    (folder/'snapshots').mkdir()
    write(folder/'input.json', data)
    print(stamp(), side, label, 'start')
    t0 = time.monotonic()
    result.update(started=stamp(), status='running')
    with (folder/'run.log').open('w') as log:
        p = subprocess.Popen([str(EXE),'input.json'],cwd=folder,stdout=log,stderr=subprocess.STDOUT)
        result['pid'] = p.pid
        write(folder/'status.json', result)
        result['exit'] = p.wait()
    result.update(ended=stamp(), wall_s=time.monotonic()-t0)
    try:
        check(folder, side, label, result, data['bagel'][-1]['thresh'])
        result['status'] = 'done'
    except Exception as exc:
        result.update(status='failed', error=repr(exc))
    write(folder/'status.json', result)
    print(stamp(), side, label, result)
    return result['status']=='done'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('side',choices=('cpu','gpu'))
    ap.add_argument('--cores',type=str,required=True,help='A contiguous range such as 0-7')
    ap.add_argument('--order',choices=('ABCD','ACBD'),default='ABCD')
    args = ap.parse_args()
    side = args.side
    lock = (BASE/(side+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    first,last = map(int,args.cores.split('-'))
    threads = last+1-first
    if threads < 1 or (side=='cpu' and threads!=8):
        raise ValueError('CPU study requires 8 physical cores')
    os.sched_setaffinity(0,range(first,last+1))
    if len(os.sched_getaffinity(0))!=threads:
        raise ValueError('requested cpus unavailable')
    os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                      OMP_PLACES='cores', OMP_PROC_BIND='close', OMP_DYNAMIC='FALSE',
                      MKL_DYNAMIC='FALSE', OMP_STACKSIZE='1G', OMP_MAX_ACTIVE_LEVELS='2',
                      OMP_WAIT_POLICY='PASSIVE', KMP_BLOCKTIME='0', I_MPI_FABRICS='shm',
                      CUDA_VISIBLE_DEVICES='0' if side=='gpu' else '')
    print(stamp(),'waiting for',side,'RHF files')
    while not (RHF/(side+'-high.ready')).exists():
        time.sleep(15)
    if side=='gpu':
        root = Path(os.environ.get('BAGEL_WORK', BASE.parent))
        gpu = (root/'.gpu0.lock').open('a')
        print(stamp(),'waiting for GPU0')
        fcntl.flock(gpu,fcntl.LOCK_EX)
    for label in args.order:
        if not run(side,label):
            raise SystemExit(1)
    print(stamp(),side,'all cases complete')


if __name__=='__main__':
    main()
